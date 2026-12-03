"""
Versión 2 del modelo dinámico de actitud del PAE-X450 (MLP vs PINN).

Cambios respecto a dron/ (versión 1, que se conserva sin modificar):
    - Entrada de 11 variables: [phi, theta, sin psi, cos psi, p, q, r, u_FL, u_FR, u_BL, u_BR].
    - Objetivo: incremento delta_omega = omega[k+1] - omega[k]  (omega_pred[k+1] = omega[k] + delta).
    - Física de la PINN calculada a partir del PWM (modelo de motor de primer orden), no con
      los momentos del simulador, y evaluada también en puntos de colocación sin etiqueta.
    - Métricas: RMSE, MAE, R2 de omega[k+1], R2 del incremento y skill score frente a la persistencia.

Módulos:
    datos          pares [x_k, omega_k, u_k] -> delta_omega_k y magnitudes físicas
    fisica         motor de primer orden PWM -> rpm -> momentos y residuo de Newton-Euler
    entrenamiento  Adam, batch 128, early stopping, pérdidas MLP y PINN (con colocación)
    evaluacion     un paso y rollout a 20, 50 y 100 pasos con realimentación de omega
"""
