"""
Carga del dataset PAE-X450 y armado de pares un paso: [angulos_k, u_k] -> omega_{k+1}.

- Particiones por vuelo completo (68 / 16 / 16) según Datos/vuelos.csv.
- Motores: u_FL = pwm_3, u_FR = pwm_1, u_BL = pwm_2, u_BR = pwm_4,
  normalizados (pwm - 1000) / 1000 (mapeo de metadatos.json).
- Se descartan los pares en los que k o k+1 están en el suelo (en_suelo = 1).
"""
import csv
import os

import numpy as np
import torch

from .fisica import omega_neto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_DATOS = os.path.join(ROOT, "Datos")

ANGULOS = ["roll", "pitch", "yaw"]
PWM_ORDEN = ["pwm_3", "pwm_1", "pwm_2", "pwm_4"]   # FL, FR, BL, BR
OMEGA = ["p", "q", "r"]
TAU = ["tau_x", "tau_y", "tau_z"]
RPM = ["rpm_1", "rpm_2", "rpm_3", "rpm_4"]


def _indice_vuelos():
    with open(os.path.join(CARPETA_DATOS, "vuelos.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        cabecera = f.readline().strip().split(",")
    datos = np.loadtxt(ruta, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return {nombre: datos[:, i] for i, nombre in enumerate(cabecera)}


def leer_vuelos(particion):
    """Lista de vuelos de una partición ('entrenamiento', 'validacion' o 'prueba').

    Cada vuelo es un dict con los arrays de sus columnas y 'id', 'tipo', 'archivo'.
    """
    vuelos = []
    for fila in _indice_vuelos():
        if fila["particion"] != particion:
            continue
        v = _leer_csv(os.path.join(CARPETA_DATOS, fila["archivo"]))
        v["id"] = int(fila["id"])
        v["tipo"] = fila["tipo"]
        v["archivo"] = fila["archivo"]
        vuelos.append(v)
    return vuelos


def entradas(v):
    """Matriz (N, 7) [roll, pitch, yaw, u_FL, u_FR, u_BL, u_BR] de un vuelo."""
    ang = np.stack([v[c] for c in ANGULOS], axis=1)
    u = (np.stack([v[c] for c in PWM_ORDEN], axis=1) - 1000.0) / 1000.0
    return np.concatenate([ang, u], axis=1)


def pares_un_paso(vuelos):
    """Pares (x_k, u_k) -> omega_{k+1} y las magnitudes que usa la física de la PINN.

    Devuelve un dict de tensores float32:
        X   (n, 7)  entrada de la red
        Y   (n, 3)  omega_{k+1}
        w0  (n, 3)  omega_k
        tau0, tau1 (n, 3)  momentos en k y k+1
        om0, om1   (n,)    Omega_neto en k y k+1 (rad/s)
    """
    partes = {k: [] for k in ["X", "Y", "w0", "tau0", "tau1", "om0", "om1"]}
    for v in vuelos:
        n = len(v["t"])
        suelo = v["en_suelo"] > 0.5
        ok = ~(suelo[:-1] | suelo[1:])
        k = np.nonzero(ok)[0]
        X = entradas(v)
        W = np.stack([v[c] for c in OMEGA], axis=1)
        T = np.stack([v[c] for c in TAU], axis=1)
        Om = omega_neto(torch.from_numpy(np.stack([v[c] for c in RPM], axis=1))).numpy()
        partes["X"].append(X[k])
        partes["Y"].append(W[k + 1])
        partes["w0"].append(W[k])
        partes["tau0"].append(T[k])
        partes["tau1"].append(T[k + 1])
        partes["om0"].append(Om[k])
        partes["om1"].append(Om[k + 1])
        assert n >= 2
    return {k: torch.from_numpy(np.concatenate(v, axis=0)).float() for k, v in partes.items()}
