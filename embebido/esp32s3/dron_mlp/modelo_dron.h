/* Generado por embebido/exportar_c.py. No editar a mano.
 * MLP 7-64-64-32-3, tanh, float32. Entrada cruda, salida en rad/s. */
#ifndef MODELO_DRON_H
#define MODELO_DRON_H

#define DRON_N_ENTRADAS 7
#define DRON_N_SALIDAS 3

#ifdef __cplusplus
extern "C" {
#endif

/* x: [roll, pitch, yaw] en rad; [u_FL, u_FR, u_BL, u_BR] = (pwm-1000)/1000.
 * y: [p, q, r] predichas en k+1, rad/s. */
void dron_predecir(const float x[DRON_N_ENTRADAS], float y[DRON_N_SALIDAS]);

#ifdef __cplusplus
}
#endif

#endif
