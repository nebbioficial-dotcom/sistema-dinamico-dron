"""
Evaluación en el conjunto de prueba, versión 2.

Un paso (omega_pred[k+1] = omega_k + delta_pred), por eje p, q, r:
    - RMSE y MAE en rad/s, de la red y de la persistencia (omega[k+1] = omega[k]).
    - R2 de omega[k+1]: comparable con el "fit" de los trabajos NARX, pero inflado por omega_k
      (la persistencia sola ya ronda 0.98).
    - R2 del incremento delta_omega: cuánto del CAMBIO explica la red.
    - Skill score frente a la persistencia: SS = 1 - MSE_red / MSE_persistencia
      (Busetto et al., 2025: un modelo que no supera al predictor ingenuo es ineficaz).
      Como la persistencia predice delta = 0, SS = 1 - MSE / E[delta^2], casi igual al R2 del incremento.
    - RMSE del residuo de Newton-Euler (rad/s^2), con la física calculada desde el PWM.

Rollout (lazo abierto sobre el modelo, PWM real del vuelo): desde cada inicio (cada 2 s, sin
suelo en el horizonte) la red recibe la actitud y la omega PREDICHAS, omega se actualiza con el
incremento y los ángulos con la cinemática de Euler. RMSE y skill score a 20, 50 y 100 pasos.
"""
import numpy as np
import torch

from dron.datos import ANGULOS
from dron.fisica import DT, derivada_angulos

from .datos import armar_entrada, omega, pwm_normalizado
from .fisica import residuo_fisico

PASO_INICIOS = 200   # 2 s a 100 Hz


def _rmse(e):
    return torch.sqrt((e ** 2).mean(0))


def _r2(real, pred):
    return 1.0 - ((real - pred) ** 2).sum(0) / ((real - real.mean(0)) ** 2).sum(0)


def predecir_delta(modelo, norm, X, lote=65536):
    salidas = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            z = (X[i:i + lote] - norm["mu_X"]) / norm["sd_X"]
            salidas.append(modelo(z) * norm["sd_Y"] + norm["mu_Y"])
    return torch.cat(salidas, 0)


def un_paso(modelo, norm, pares):
    modelo = modelo.cpu().eval()
    d_pred = predecir_delta(modelo, norm, pares["X"])
    w_pred = pares["w0"] + d_pred
    real = pares["w1"]
    e_red = w_pred - real
    e_per = pares["w0"] - real
    res = residuo_fisico(pares["w0"], d_pred, pares["om0"], pares["om1"])
    res_real = residuo_fisico(pares["w0"], pares["Y"], pares["om0"], pares["om1"])
    return {
        "rmse_red": _rmse(e_red).tolist(),
        "rmse_persistencia": _rmse(e_per).tolist(),
        "mae_red": e_red.abs().mean(0).tolist(),
        "mae_persistencia": e_per.abs().mean(0).tolist(),
        "r2_omega_red": _r2(real, w_pred).tolist(),
        "r2_omega_persistencia": _r2(real, pares["w0"]).tolist(),
        "r2_delta_red": _r2(pares["Y"], d_pred).tolist(),
        "skill_vs_persistencia": (1.0 - (e_red ** 2).mean(0) / (e_per ** 2).mean(0)).tolist(),
        "rmse_residuo_fisico_red": _rmse(res).tolist(),
        "rmse_residuo_fisico_datos_reales": _rmse(res_real).tolist(),
    }


def _inicios(vuelos, h_max):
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

    A_v = [torch.from_numpy(np.stack([v[c] for c in ANGULOS], 1)).float() for v in vuelos]
    W_v = [torch.from_numpy(omega(v)).float() for v in vuelos]
    U_v = [torch.from_numpy(pwm_normalizado(v)).float() for v in vuelos]

    As = torch.stack([A_v[iv][k:k + h_max + 1] for iv, k in inicios])
    Ws = torch.stack([W_v[iv][k:k + h_max + 1] for iv, k in inicios])
    Us = torch.stack([U_v[iv][k:k + h_max + 1] for iv, k in inicios])

    ang = As[:, 0].clone()
    w = Ws[:, 0].clone()
    pred = {}
    with torch.no_grad():
        for j in range(h_max):
            x = armar_entrada(ang, w, Us[:, j])                 # estado predicho + PWM real
            w = w + predecir_delta(modelo, norm, x)             # omega_{k+j+1}
            ang = ang + DT * derivada_angulos(ang, w)
            ang[:, 2] = torch.atan2(torch.sin(ang[:, 2]), torch.cos(ang[:, 2]))
            if (j + 1) in horizontes:
                pred[j + 1] = w.clone()

    out = {"inicios": len(inicios)}
    for h in horizontes:
        real = Ws[:, h]
        e_red = pred[h] - real
        e_per = Ws[:, 0] - real
        out[h] = {
            "rmse_red": _rmse(e_red).tolist(),
            "rmse_persistencia": _rmse(e_per).tolist(),
            "skill_vs_persistencia": (1.0 - (e_red ** 2).mean(0) / (e_per ** 2).mean(0)).tolist(),
        }
    return out
