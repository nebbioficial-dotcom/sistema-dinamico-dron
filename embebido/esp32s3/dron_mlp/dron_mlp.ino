/*
 * MLP del modelo dinámico del F450 (7-64-64-32-3, float32) en ESP32-S3.
 *
 * Placa: ESP32S3 Dev Module (paquete "esp32" de Espressif en el Arduino IDE).
 * Archivos de esta carpeta: dron_mlp.ino, modelo_dron.c, modelo_dron.h, casos_prueba.h.
 *
 * Qué hace:
 *   - Al arrancar, y cada INFORME_CADA_MS si lo activas, ejecuta una batería de
 *     PASADAS x N_CASOS inferencias sobre los casos de prueba. Cada tiempo se mide
 *     con el temporizador interno y se guarda en memoria. Ningún dato viaja por
 *     serial durante la medición, así que el serial no afecta a los tiempos.
 *   - Al terminar imprime un INFORME con las estadísticas de tiempo y de precisión
 *     frente a PyTorch.
 *   - Por el monitor serie también puedes escribir:
 *       "informe"                 repite la batería y muestra el informe
 *       7 números (roll pitch yaw u_FL u_FR u_BL u_BR)   respuesta p, q, r
 *
 * Monitor serie a 115200 baudios. Si usas la USB nativa del S3, selecciona
 * "USB CDC On Boot: Enabled" en Herramientas.
 */

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include "esp_timer.h"
#include "modelo_dron.h"
#include "casos_prueba.h"          // N_CASOS, CASOS_X, CASOS_Y (de exportar_c.py)

// ---- configuración ----
#define PASADAS            5       // veces que se recorren los N_CASOS
#define MUESTRAS           (PASADAS * N_CASOS)
#define INFORME_CADA_MS    0       // 0 = solo al arrancar y con "informe"; p. ej. 60000 = cada minuto
#define TOLERANCIA_RAD_S   1e-3f

static uint32_t tiempos_us[MUESTRAS];

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

// Ejecuta la batería, guarda tiempos y genera el informe.
static void ejecutar_informe() {
    int64_t inicio_informe = esp_timer_get_time();

    float err_max = 0.0f;
    double err_suma = 0.0;
    uint32_t no_finitas = 0;

    for (int pasada = 0; pasada < PASADAS; pasada++) {
        for (int c = 0; c < N_CASOS; c++) {
            const float *x = &CASOS_X[c * 7];
            float y[DRON_N_SALIDAS];

            int64_t t0 = esp_timer_get_time();
            dron_predecir(x, y);
            int64_t t1 = esp_timer_get_time();
            tiempos_us[pasada * N_CASOS + c] = (uint32_t)(t1 - t0);

            if (pasada == 0) {   // la precisión se mide una sola vez por caso
                for (int k = 0; k < DRON_N_SALIDAS; k++) {
                    if (!isfinite(y[k])) { no_finitas++; continue; }
                    float e = fabsf(y[k] - CASOS_Y[c * 3 + k]);
                    if (e > err_max) err_max = e;
                    err_suma += e;
                }
            }
        }
    }
    int64_t fin_informe = esp_timer_get_time();

    // Estadísticas de tiempo.
    uint64_t suma = 0;
    for (int i = 0; i < MUESTRAS; i++) suma += tiempos_us[i];
    double media = (double)suma / MUESTRAS;
    qsort(tiempos_us, MUESTRAS, sizeof(uint32_t), cmp_u32);   // ordena in situ
    uint32_t t_min = tiempos_us[0];
    uint32_t t_max = tiempos_us[MUESTRAS - 1];
    uint32_t t_med = tiempos_us[MUESTRAS / 2];
    uint32_t t_p99 = tiempos_us[(MUESTRAS * 99) / 100];

    double err_medio = err_suma / (N_CASOS * DRON_N_SALIDAS);
    bool ok = (no_finitas == 0) && (err_max < TOLERANCIA_RAD_S);

    Serial.println();
    Serial.println("==================== INFORME MLP F450 / ESP32-S3 ====================");
    Serial.printf("CPU: %u MHz | muestras de tiempo: %d (%d pasadas x %d casos)\n",
                  (unsigned)getCpuFrequencyMhz(), MUESTRAS, PASADAS, N_CASOS);
    Serial.println("--- Tiempo de inferencia (solo dron_predecir, medido en la placa) ---");
    Serial.printf("min %lu us | media %.2f us | mediana %lu us | p99 %lu us | max %lu us\n",
                  (unsigned long)t_min, media, (unsigned long)t_med,
                  (unsigned long)t_p99, (unsigned long)t_max);
    Serial.printf("Inferencias por segundo (con la media): %.0f\n",
                  media > 0.0 ? 1e6 / media : 0.0);
    Serial.println("--- Precisión frente a PyTorch (casos de prueba) ---");
    Serial.printf("Casos: %d | componentes: %d | no finitas: %lu\n",
                  N_CASOS, N_CASOS * DRON_N_SALIDAS, (unsigned long)no_finitas);
    Serial.printf("Error máximo: %.3e rad/s | error medio: %.3e rad/s\n", err_max, err_medio);
    Serial.printf("RESULTADO: %s (tolerancia %.1e rad/s)\n",
                  ok ? "VALIDADO" : "NO VALIDADO", TOLERANCIA_RAD_S);
    Serial.printf("Duración total del informe: %.1f ms\n",
                  (fin_informe - inicio_informe) / 1000.0);
    Serial.println("=====================================================================");
}

// Respuesta manual a una entrada de 7 números.
static void responder_entrada(const String &linea) {
    float x[DRON_N_ENTRADAS];
    int leidos = 0;
    const char *p = linea.c_str();
    char *fin = nullptr;
    while (leidos < DRON_N_ENTRADAS) {
        float v = strtof(p, &fin);
        if (fin == p) break;
        x[leidos++] = v;
        p = fin;
    }
    if (leidos != DRON_N_ENTRADAS) {
        Serial.println("Error: se esperan 7 números, o escribe 'informe'.");
        return;
    }
    float y[DRON_N_SALIDAS];
    int64_t t0 = esp_timer_get_time();
    dron_predecir(x, y);
    int64_t dt = esp_timer_get_time() - t0;
    Serial.printf("p=%.9f q=%.9f r=%.9f rad/s  (%lld us)\n",
                  y[0], y[1], y[2], (long long)dt);
}

void setup() {
    Serial.begin(115200);
    uint32_t inicio = millis();
    while (!Serial && millis() - inicio < 3000) delay(10);
    delay(200);

    Serial.println();
    Serial.println("=== MLP F450 en ESP32-S3 ===");
    ejecutar_informe();
    Serial.println("Escribe 'informe' para repetir, o 7 números para una respuesta manual.");
}

void loop() {
    static uint32_t ultimo_informe = 0;
    if (INFORME_CADA_MS > 0 && millis() - ultimo_informe >= INFORME_CADA_MS) {
        ultimo_informe = millis();
        ejecutar_informe();
    }

    if (!Serial.available()) return;

    String linea = Serial.readStringUntil('\n');
    linea.replace(',', ' ');
    linea.trim();
    if (linea.length() == 0) return;

    if (linea.equalsIgnoreCase("informe")) {
        ejecutar_informe();
    } else {
        responder_entrada(linea);
    }
}
