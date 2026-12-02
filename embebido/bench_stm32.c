/* Medición de tiempo de inferencia en STM32H723 (Cortex-M7) con el contador DWT.
 *
 * Uso en el proyecto de STM32CubeIDE / HAL:
 *   1. Añadir modelo_dron.c, modelo_dron.h y este archivo al proyecto.
 *   2. Incluir la cabecera de la familia (stm32h7xx.h) y llamar a bench_dron_imprimir()
 *      desde main() después de HAL_Init() y SystemClock_Config().
 *   3. Sustituir printf por la salida que uses (UART/SWV). Compilar con -O2 o -Os
 *      y anotar la configuración, porque el tiempo depende de la optimización.
 *
 * Mide N inferencias sobre entradas de prueba y reporta el tiempo medio, mínimo
 * y máximo en microsegundos, usando SystemCoreClock.
 */
#include <stdio.h>
#include "stm32h7xx.h"          /* CMSIS: CoreDebug, DWT, SystemCoreClock */
#include "modelo_dron.h"

#define N_REPETICIONES 10000

static void dwt_iniciar(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

void bench_dron_imprimir(void) {
    /* Entrada representativa: vuelo en régimen de hover (ángulos pequeños, PWM ~0.6). */
    const float x[DRON_N_ENTRADAS] = {0.01f, -0.01f, -2.57f, 0.59f, 0.62f, 0.64f, 0.58f};
    float y[DRON_N_SALIDAS];
    uint32_t t_min = 0xFFFFFFFFu, t_max = 0, t_suma = 0;

    dwt_iniciar();

    /* Calentamiento: caché de instrucciones y datos. */
    for (int i = 0; i < 100; i++) dron_predecir(x, y);

    for (int i = 0; i < N_REPETICIONES; i++) {
        uint32_t c0 = DWT->CYCCNT;
        dron_predecir(x, y);
        uint32_t c = DWT->CYCCNT - c0;
        if (c < t_min) t_min = c;
        if (c > t_max) t_max = c;
        t_suma += c;
    }

    double mhz = (double)SystemCoreClock / 1e6;
    printf("Inferencia MLP 7-64-64-32-3 (float32)\n");
    printf("Reloj: %.0f MHz, repeticiones: %d\n", mhz, N_REPETICIONES);
    printf("Ciclos   min %lu  medio %lu  max %lu\n",
           (unsigned long)t_min, (unsigned long)(t_suma / N_REPETICIONES),
           (unsigned long)t_max);
    printf("Tiempo   medio %.2f us  (máximo %.2f us)\n",
           (double)(t_suma / N_REPETICIONES) / mhz, (double)t_max / mhz);
    printf("Salida de referencia: p=%.4f q=%.4f r=%.4f rad/s\n", y[0], y[1], y[2]);
}
