"""
Pares de un paso para la versión 2:  X_k (11) -> delta_omega_k = omega_{k+1} - omega_k.

X_k = [phi, theta, sin psi, cos psi, p, q, r, u_FL, u_FR, u_BL, u_BR]

- Misma partición por vuelos completos (68 / 16 / 16) y mismo descarte de pares en el suelo
  que la versión 1 (se reutiliza dron.datos.leer_vuelos).
- El yaw se codifica con sin/cos para evitar el salto en +-pi (Bansal et al., 2016; Gu et al., 2024).
- Las velocidades de los rotores que usa la física se ESTIMAN a partir del PWM con el modelo de
  motor de primer orden (fisica.rotores_desde_pwm); no se usan las rpm ni los momentos del simulador.
"""
import numpy as np
import torch

from dron.datos import ANGULOS, OMEGA, PWM_ORDEN, leer_vuelos  # noqa: F401  (se reexporta leer_vuelos)
from .fisica import rotores_desde_pwm

N_ENTRADAS = 11
NOMBRES_ENTRADA = ["phi", "theta", "sin_psi", "cos_psi", "p", "q", "r", "u_FL", "u_FR", "u_BL", "u_BR"]
I_OMEGA = slice(4, 7)     # posición de p, q, r dentro de X
I_PWM = slice(7, 11)      # posición del PWM dentro de X


def pwm_normalizado(v):
    """(N, 4) acelerador en [0, 1] en orden FL, FR, BL, BR."""
    return (np.stack([v[c] for c in PWM_ORDEN], axis=1) - 1000.0) / 1000.0


def omega(v):
    return np.stack([v[c] for c in OMEGA], axis=1)


def armar_entrada(ang, w, u):
    """ang (..., 3) [phi, theta, psi], w (..., 3), u (..., 4) -> X (..., 11). Funciona con numpy y torch."""
    if isinstance(ang, torch.Tensor):
        return torch.cat([ang[..., :2], torch.sin(ang[..., 2:3]), torch.cos(ang[..., 2:3]), w, u], dim=-1)
    return np.concatenate([ang[..., :2], np.sin(ang[..., 2:3]), np.cos(ang[..., 2:3]), w, u], axis=-1)


def pares_un_paso(vuelos):
    """Devuelve un dict de tensores float32:
        X    (n, 11)  entrada de la red
        Y    (n, 3)   delta_omega = omega_{k+1} - omega_k   (objetivo)
        w0   (n, 3)   omega_k
        w1   (n, 3)   omega_{k+1}
        om0, om1 (n, 4)  velocidad de cada rotor estimada desde el PWM en k y k+1 (rad/s, orden M1..M4)
        tau_sim0, tau_sim1 (n, 3)  momentos del simulador (solo para diagnóstico, no se usan en la PINN)
    """
    claves = ["X", "Y", "w0", "w1", "om0", "om1", "tau_sim0", "tau_sim1"]
    partes = {k: [] for k in claves}
    for v in vuelos:
        suelo = v["en_suelo"] > 0.5
        k = np.nonzero(~(suelo[:-1] | suelo[1:]))[0]
        ang = np.stack([v[c] for c in ANGULOS], axis=1)
        W = omega(v)
        U = pwm_normalizado(v)
        X = armar_entrada(ang, W, U)
        Om = rotores_desde_pwm(v)                       # (N, 4) rad/s, estimado desde el PWM
        T = np.stack([v["tau_x"], v["tau_y"], v["tau_z"]], axis=1)
        partes["X"].append(X[k])
        partes["Y"].append(W[k + 1] - W[k])
        partes["w0"].append(W[k])
        partes["w1"].append(W[k + 1])
        partes["om0"].append(Om[k])
        partes["om1"].append(Om[k + 1])
        partes["tau_sim0"].append(T[k])
        partes["tau_sim1"].append(T[k + 1])
    return {c: torch.from_numpy(np.concatenate(p, axis=0)).float() for c, p in partes.items()}


def submuestrear_vuelos(vuelos, fraccion, semilla=0):
    """Fracción de vuelos estratificada por tipo (para la prueba de eficiencia de datos)."""
    if fraccion >= 1.0:
        return vuelos
    rng = np.random.default_rng(semilla)
    por_tipo = {}
    for v in vuelos:
        por_tipo.setdefault(v["tipo"], []).append(v)
    sel = []
    for lista in por_tipo.values():
        n = max(1, int(round(fraccion * len(lista))))
        idx = rng.choice(len(lista), n, replace=False)
        sel.extend(lista[i] for i in sorted(idx))
    return sel
