"""
Física de la PINN, versión 2: todo se calcula a partir del PWM y del estado que ve la red.

1) Motor (metadatos.json, "propulsor"):  Tm dOmega/dt = (Cr * acelerador + wb) - Omega,
   zona muerta del ESC para acelerador < 0.05. Se discretiza con retención de orden cero
   (el PWM del dataset es el promedio aplicado entre t y t + dt):
       Omega[k+1] = a * Omega[k] + (1 - a) * Omega_ss[k],   a = exp(-dt / Tm)
   Contra las rpm del simulador el error RMS es de ~0.6 rad/s (la velocidad típica es ~560 rad/s).
2) Momentos desde las velocidades de los rotores (FRD, PX4 Quad X):
       T_i = Ct Omega_i^2,  Q_i = Cm Omega_i^2
       tau_x = -sum(y_i T_i),  tau_y = sum(x_i T_i),  tau_z = sum(s_i Q_i), s = (+1, +1, -1, -1)
   Con las rpm reales reproduce los momentos del simulador a 1e-6 N m.
3) Residuo de Newton-Euler (con el giroscópico de los rotores, dron.fisica.aceleracion_newton_euler):
       r = delta_pred / dt - f_NE(omega_k + delta_pred / 2, (tau_k + tau_k+1) / 2, (Om_k + Om_k+1) / 2)

En un dron real, (1) y (2) solo necesitan el PWM, que siempre se conoce: la física no depende de
magnitudes que únicamente da el simulador.
"""
import json
import math
import os

import numpy as np
import torch

from dron.fisica import CM, CT, DT, aceleracion_newton_euler

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(_RAIZ, "Datos", "metadatos.json"), encoding="utf-8") as _f:
    _meta = json.load(_f)
_veh = _meta["vehiculo"]

CR = float(_veh["esc_Cr"])
WB = float(_veh["esc_wb"])
TM = float(_veh["Tm_s"])
ZONA_MUERTA = 0.05
ALFA = math.exp(-DT / TM)

# Posiciones (x adelante, y derecha) en orden M1..M4 y sentido del momento de reacción
_POS = np.array([_meta["motores"]["posicion_m"][k] for k in ["M1 FR", "M2 BL", "M3 FL", "M4 BR"]])
POS_X = torch.tensor(_POS[:, 0], dtype=torch.float32)
POS_Y = torch.tensor(_POS[:, 1], dtype=torch.float32)
SIGNO_Q = torch.tensor([1.0, 1.0, -1.0, -1.0])
SIGNO_OM = SIGNO_Q   # Omega_neto = O1 + O2 - O3 - O4 (igual que dron.fisica.omega_neto)


def rotores_desde_pwm(v):
    """Velocidad de cada rotor (N, 4) en rad/s, orden M1..M4, estimada solo con el PWM del vuelo.

    El primer instante se inicializa en el estado estacionario del primer PWM.
    """
    acel = (np.stack([v[f"pwm_{i}"] for i in range(1, 5)], axis=1) - 1000.0) / 1000.0
    om_ss = np.where(acel < ZONA_MUERTA, 0.0, np.maximum(CR * acel + WB, 0.0))
    om = np.empty_like(om_ss)
    om[0] = om_ss[0]
    for k in range(1, len(om)):
        om[k] = ALFA * om[k - 1] + (1.0 - ALFA) * om_ss[k - 1]
    return om


def momentos(om):
    """om (..., 4) rad/s en orden M1..M4 -> tau (..., 3) en N m."""
    T = CT * om ** 2
    Q = CM * om ** 2
    tx = -(POS_Y.to(om.device) * T).sum(-1)
    ty = (POS_X.to(om.device) * T).sum(-1)
    tz = (SIGNO_Q.to(om.device) * Q).sum(-1)
    return torch.stack([tx, ty, tz], dim=-1)


def omega_neto(om):
    return (SIGNO_OM.to(om.device) * om).sum(-1)


def residuo_fisico(w0, delta_pred, om0, om1):
    """Residuo de Newton-Euler en rad/s^2 (sin normalizar).

    w0: omega_k (..., 3); delta_pred: incremento predicho (..., 3); om0, om1: rotores en k y k+1 (..., 4).
    """
    tau = 0.5 * (momentos(om0) + momentos(om1))
    omn = 0.5 * (omega_neto(om0) + omega_neto(om1))
    fis = aceleracion_newton_euler(w0 + 0.5 * delta_pred, tau, omn)
    return delta_pred / DT - fis
