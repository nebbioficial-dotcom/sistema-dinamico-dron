/* Valida dron_predecir() contra las salidas de PyTorch (casos_prueba.csv).
 * Compilar y ejecutar desde embebido/:
 *   gcc -O2 -o prueba_host prueba_host.c modelo_dron.c -lm && ./prueba_host casos_prueba.csv
 */
#include <stdio.h>
#include <math.h>
#include "modelo_dron.h"

int main(int argc, char **argv) {
    const char *ruta = argc > 1 ? argv[1] : "casos_prueba.csv";
    FILE *f = fopen(ruta, "r");
    if (!f) { perror("casos_prueba.csv"); return 1; }

    char linea[512];
    fgets(linea, sizeof linea, f); /* cabecera */

    double max_err = 0.0, suma_err2 = 0.0;
    int n = 0;
    while (fgets(linea, sizeof linea, f)) {
        float x[DRON_N_ENTRADAS], y[DRON_N_SALIDAS];
        double ref[DRON_N_SALIDAS];
        int leidos = sscanf(linea,
            "%f,%f,%f,%f,%f,%f,%f,%lf,%lf,%lf",
            &x[0], &x[1], &x[2], &x[3], &x[4], &x[5], &x[6],
            &ref[0], &ref[1], &ref[2]);
        if (leidos != 10) continue;

        dron_predecir(x, y);
        for (int k = 0; k < DRON_N_SALIDAS; k++) {
            double e = fabs((double)y[k] - ref[k]);
            if (e > max_err) max_err = e;
            suma_err2 += e * e;
        }
        n++;
    }
    fclose(f);

    printf("Casos: %d\n", n);
    printf("Error absoluto máximo frente a PyTorch: %.3e rad/s\n", max_err);
    printf("RMS del error: %.3e rad/s\n", sqrt(suma_err2 / (3.0 * n)));
    return max_err < 1e-3 ? 0 : 2;
}
