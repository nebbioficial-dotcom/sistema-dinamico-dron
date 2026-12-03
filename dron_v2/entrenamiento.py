"""
Entrenamiento de la MLP y la PINN, versión 2.

- Normalización con media y desviación del conjunto de ENTRENAMIENTO (X y delta_omega).
- Adam (lr 1e-3), lotes de 128, máximo 200 épocas, early stopping de 15 épocas sobre el MSE
  de validación del incremento; se recuperan los pesos de la mejor época.
- Mismo dropout en las dos redes (por defecto 0) para que la única diferencia sea la física.
- L_MLP  = L_data + lambda * L_reg
- L_PINN = L_data + gamma * (L_fis_datos + L_fis_coloc) / 2 + lambda * L_reg
    L_fis_datos: residuo de Newton-Euler en los pares de entrenamiento.
    L_fis_coloc: el mismo residuo en PUNTOS DE COLOCACIÓN sin etiqueta: copias del lote con
                 omega_k y la actitud perturbados (el PWM y el estado de los rotores no cambian).
                 Aquí la física aporta algo que el MSE no tiene: cómo debe responder el
                 incremento cuando cambia omega_k (términos de Euler y giroscópico).
  Los residuos se dividen por sigma_dw (desviación de delta_omega / dt en entrenamiento).
"""
import copy
import time

import torch
import torch.nn.functional as F

from dron.fisica import DT
from dron.modelos import RedDinamica

from .datos import I_OMEGA, N_ENTRADAS
from .fisica import residuo_fisico

LR = 1e-3
BATCH = 128
LAMBDA = 1e-5
PACIENCIA = 15
SEMILLA = 0
SIGMA_COLOC_OMEGA = 0.5    # perturbación de omega_k en desviaciones estándar de omega
SIGMA_COLOC_ANG = 0.05     # perturbación de phi y theta en rad (~3 grados)


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalizacion(pares):
    """Estadísticas del conjunto de entrenamiento (nunca de validación ni prueba)."""
    sd_X = pares["X"].std(0)
    sd_X[sd_X < 1e-8] = 1.0
    return {
        "mu_X": pares["X"].mean(0), "sd_X": sd_X,
        "mu_Y": pares["Y"].mean(0), "sd_Y": pares["Y"].std(0),
        "sd_dw": (pares["Y"] / DT).std(0),
        "sd_w": pares["w0"].std(0),
    }


def _a(norm, dev):
    return {k: v.to(dev) for k, v in norm.items()}


def _mse_validacion(modelo, Xn, Yn, lote=65536):
    modelo.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(Xn), lote):
            pred = modelo(Xn[i:i + lote])
            total += F.mse_loss(pred, Yn[i:i + lote], reduction="sum").item()
            n += pred.numel()
    return total / n


def _puntos_colocacion(X, w0, nm):
    """Copias del lote con omega_k y (phi, theta) perturbados; devuelve X_c y omega_k de colocación."""
    w_c = w0 + SIGMA_COLOC_OMEGA * nm["sd_w"] * torch.randn_like(w0)
    X_c = X.clone()
    X_c[:, I_OMEGA] = w_c
    X_c[:, 0:2] = X_c[:, 0:2] + SIGMA_COLOC_ANG * torch.randn_like(X_c[:, 0:2])
    return X_c, w_c


def entrenar(nombre, pares_tr, pares_va, norm, gamma=0.0, dropout=0.0, max_epochs=200,
             lr=LR, batch=BATCH, lam=LAMBDA, paciencia=PACIENCIA, semilla=SEMILLA,
             colocacion=True):
    """Entrena una RedDinamica 11-64-64-32-3. Devuelve (modelo en CPU y modo eval, historia por época)."""
    dev = dispositivo()
    torch.manual_seed(semilla)
    nm = _a(norm, dev)

    tr = {k: v.to(dev) for k, v in pares_tr.items()}
    Xn = (tr["X"] - nm["mu_X"]) / nm["sd_X"]
    Yn = (tr["Y"] - nm["mu_Y"]) / nm["sd_Y"]
    Xva = (pares_va["X"].to(dev) - nm["mu_X"]) / nm["sd_X"]
    Yva = (pares_va["Y"].to(dev) - nm["mu_Y"]) / nm["sd_Y"]

    modelo = RedDinamica(dropout=dropout, entradas=N_ENTRADAS, salidas=3).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)

    n = len(Xn)
    mejor_val, mejor_estado, sin_mejora, mejor_epoca = float("inf"), None, 0, 0
    historia = []
    print(f"[{nombre}] dispositivo: {dev}, pares: {n}, gamma={gamma}, dropout={dropout}, "
          f"colocación={'sí' if (gamma > 0 and colocacion) else 'no'}, max_epochs={max_epochs}")

    for epoca in range(1, max_epochs + 1):
        t0 = time.time()
        modelo.train()
        perm = torch.randperm(n, device=dev)
        s_tot = s_dat = s_fis = 0.0
        cuenta = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = modelo(Xn[idx])
            l_dat = F.mse_loss(pred, Yn[idx])
            perdida = l_dat + lam * sum((w ** 2).sum() for w in modelo.pesos())
            l_fis = torch.zeros((), device=dev)
            if gamma > 0:
                d_pred = pred * nm["sd_Y"] + nm["mu_Y"]
                r = residuo_fisico(tr["w0"][idx], d_pred, tr["om0"][idx], tr["om1"][idx]) / nm["sd_dw"]
                l_fis = (r ** 2).mean()
                if colocacion:
                    X_c, w_c = _puntos_colocacion(tr["X"][idx], tr["w0"][idx], nm)
                    d_c = modelo((X_c - nm["mu_X"]) / nm["sd_X"]) * nm["sd_Y"] + nm["mu_Y"]
                    r_c = residuo_fisico(w_c, d_c, tr["om0"][idx], tr["om1"][idx]) / nm["sd_dw"]
                    l_fis = 0.5 * (l_fis + (r_c ** 2).mean())
                perdida = perdida + gamma * l_fis
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            opt.step()
            m = len(idx)
            s_tot += perdida.item() * m
            s_dat += l_dat.item() * m
            s_fis += l_fis.item() * m
            cuenta += m

        val = _mse_validacion(modelo, Xva, Yva)
        historia.append({"epoca": epoca, "loss_train": s_tot / cuenta, "loss_datos": s_dat / cuenta,
                         "loss_fisica": s_fis / cuenta, "val_mse_norm": val})
        marca = ""
        if val < mejor_val:
            mejor_val, sin_mejora, mejor_epoca, marca = val, 0, epoca, " *"
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
        print(f"[{nombre}] época {epoca:3d}  loss {s_tot / cuenta:.5f}  datos {s_dat / cuenta:.5f}  "
              f"física {s_fis / cuenta:.5f}  val_mse_norm {val:.5f}  ({time.time() - t0:.1f} s){marca}",
              flush=True)
        if sin_mejora >= paciencia:
            print(f"[{nombre}] early stopping en la época {epoca}; mejor época {mejor_epoca}, "
                  f"val_mse_norm {mejor_val:.5f}")
            break

    modelo.load_state_dict(mejor_estado)
    return modelo.cpu().eval(), historia
