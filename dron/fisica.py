"""
Física de rotación del PAE-X450 (sección 3 de la explicación).

- aceleracion_newton_euler: ecuación de Euler con el término giroscópico de los
  rotores (forma que coincide con los datos, sección 3.8).
- derivada_angulos: cinemática de los ángulos de Euler ZYX (sección 3.1).
- omega_neto: Omega_neto = Omega1 + Omega2 - Omega3 - Omega4 en rad/s.

Todas las funciones aceptan tensores de torch con la última dimensión = 3
(o = 4 para las rpm) y funcionan con lotes.
"""
import json
import math
import os

import torch

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_META = os.path.join(_RAIZ, "Datos", "metadatos.json")

with open(_META, encoding="utf-8") as _f:
    _veh = json.load(_f)["vehiculo"]

JXX, JYY, JZZ = (float(v) for v in _veh["J_kgm2"])
JM = float(_veh["Jm"])           # inercia de cada rotor, kg m^2
CT = float(_veh["Ct"])
CM = float(_veh["Cm"])
DT = 0.01                        # 100 Hz
RPM_A_RAD_S = 2.0 * math.pi / 60.0


def omega_neto(rpm):
    """rpm (..., 4) en orden M1..M4 -> Omega_neto (...,) en rad/s.

    M1 y M2 giran antihorario, M3 y M4 horario (numeración PX4 Quad X).
    """
    w = rpm * RPM_A_RAD_S
    return w[..., 0] + w[..., 1] - w[..., 2] - w[..., 3]


def aceleracion_newton_euler(omega, tau, om_neto):
    """Aceleración angular [dp, dq, dr] (rad/s^2).

    omega: (..., 3) velocidades angulares p, q, r (rad/s)
    tau:   (..., 3) momentos tau_x, tau_y, tau_z (N m)
    om_neto: (...,) Omega_neto de los rotores (rad/s)
    """
    p, q, r = omega[..., 0], omega[..., 1], omega[..., 2]
    h = JM * om_neto
    dp = ((JYY - JZZ) * q * r + tau[..., 0] + h * q) / JXX
    dq = ((JZZ - JXX) * p * r + tau[..., 1] - h * p) / JYY
    dr = ((JXX - JYY) * p * q + tau[..., 2]) / JZZ
    return torch.stack([dp, dq, dr], dim=-1)


def derivada_angulos(angulos, omega):
    """Cinemática de Euler ZYX: [dphi, dtheta, dpsi] a partir de [phi, theta, psi] y [p, q, r]."""
    phi, theta = angulos[..., 0], angulos[..., 1]
    p, q, r = omega[..., 0], omega[..., 1], omega[..., 2]
    s, c = torch.sin(phi), torch.cos(phi)
    dphi = p + (q * s + r * c) * torch.tan(theta)
    dtheta = q * c - r * s
    dpsi = (q * s + r * c) / torch.cos(theta)
    return torch.stack([dphi, dtheta, dpsi], dim=-1)


def residuo_fisico(omega_k, omega_k1_pred, tau_k, tau_k1, om_k, om_k1):
    """Residuo de la PINN en rad/s^2 (sin normalizar), sección 5.3.

    Compara la diferencia finita (omega_pred[k+1] - omega[k]) / dt con la física
    promediada sobre el intervalo [k, k+1].
    """
    dif = (omega_k1_pred - omega_k) / DT
    fis = aceleracion_newton_euler(0.5 * (omega_k + omega_k1_pred),
                                   0.5 * (tau_k + tau_k1),
                                   0.5 * (om_k + om_k1))
    return dif - fis
