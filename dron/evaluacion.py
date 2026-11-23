"""
Evaluación en el conjunto de prueba (sección 6.1 de la explicación).

- un_paso: RMSE de omega_pred[k+1] frente a omega[k+1], la persistencia
  (omega[k+1] = omega[k]) y el RMSE del residuo de Newton-Euler en rad/s^2.
- rollout: inicios cada 2 s en los vuelos de prueba, sin contacto con el suelo
  en todo el horizonte. Se encadena la predicción: la red recibe la actitud
  predicha y el PWM real; los ángulos se integran con la cinemática de Euler
  (paso de Euler, dt = 0.01 s). El RMSE se mide en el último paso de cada
  horizonte (20, 50 y 100 pasos = 0.2, 0.5 y 1.0 s).
"""
import numpy as np
import torch

from .datos import OMEGA, entradas
from .fisica import DT, derivada_angulos, residuo_fisico

PASO_INICIOS = 200   # 2 s a 100 Hz


def _rmse(e):
    return torch.sqrt((e ** 2).mean(0)).tolist()


def _predecir(modelo, norm, X):
    with torch.no_grad():
        z = (X - norm["mu_X"]) / norm["sd_X"]
        return modelo(z) * norm["sd_Y"] + norm["mu_Y"]


def un_paso(modelo, norm, pares):
    modelo = modelo.cpu().eval()
    w_pred = _predecir(modelo, norm, pares["X"])
    res = residuo_fisico(pares["w0"], w_pred, pares["tau0"], pares["tau1"],
                         pares["om0"], pares["om1"])
    return {
        "rmse_red": _rmse(w_pred - pares["Y"]),
        "rmse_persistencia": _rmse(pares["w0"] - pares["Y"]),
        "rmse_residuo_fisico": _rmse(res),
    }


def _inicios(vuelos, h_max):
    """(vuelo, k) cada 2 s sin suelo en [k, k + h_max]."""
    lista = []
    for iv, v in enumerate(vuelos):
        suelo = v["en_suelo"] > 0.5
        for k in range(0, len(suelo) - h_max, PASO_INICIOS):
            if not suelo[k:k + h_max + 1].any():
                lista.append((iv, k))
    return lista


def rollout(modelo, norm, vuelos, horizontes=(20, 50, 100)):
    modelo = modelo.cpu().eval()
    h_max = max(horizontes)
    inicios = _inicios(vuelos, h_max)

    X_v = [torch.from_numpy(entradas(v)).float() for v in vuelos]
    W_v = [torch.from_numpy(np.stack([v[c] for c in OMEGA], 1)).float() for v in vuelos]

    # Tensores (S, h_max + 1, ...) con los datos reales de cada ventana
    Xs = torch.stack([X_v[iv][k:k + h_max + 1] for iv, k in inicios])
    Ws = torch.stack([W_v[iv][k:k + h_max + 1] for iv, k in inicios])

    ang = Xs[:, 0, :3].clone()
    pred = {}
    with torch.no_grad():
        for j in range(h_max):
            x = torch.cat([ang, Xs[:, j, 3:]], dim=1)          # actitud predicha + PWM real
            w = _predecir(modelo, norm, x)                       # omega_{k+j+1}
            ang = ang + DT * derivada_angulos(ang, w)
            ang[:, 2] = torch.atan2(torch.sin(ang[:, 2]), torch.cos(ang[:, 2]))  # yaw en (-pi, pi]
            if (j + 1) in horizontes:
                pred[j + 1] = w

    out = {"inicios": len(inicios)}
    for h in horizontes:
        real = Ws[:, h]
        out[h] = {
            "rmse_red": _rmse(pred[h] - real),
            "rmse_persistencia": _rmse(Ws[:, 0] - real),
        }
    return out
