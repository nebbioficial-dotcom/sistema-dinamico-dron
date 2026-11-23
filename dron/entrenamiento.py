"""
Entrenamiento de la MLP y la PINN (secciones 4.4-4.6 y 5.2-5.3 de la explicación).

- Normalización con media y desviación del conjunto de entrenamiento.
- Adam (lr 1e-3), lotes de 128 en orden aleatorio, máximo 200 épocas.
- Early stopping: 15 épocas sin mejorar el MSE de validación; se recuperan
  los pesos de la mejor época.
- L_MLP  = L_data + lambda * L_reg
- L_PINN = L_data + gamma * L_physics + lambda * L_reg
  con L_reg = suma de ||W||_F^2 (sin sesgos), lambda = 1e-5, gamma = 0.1,
  y L_physics = mean(r^2), r = residuo de Newton-Euler / sigma_dw.
"""
import copy
import time

import torch
import torch.nn.functional as F

from .fisica import DT, residuo_fisico
from .modelos import RedDinamica

LR = 1e-3
BATCH = 128
LAMBDA = 1e-5
PACIENCIA = 15
SEMILLA = 0


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalizacion(pares):
    """Estadísticas del conjunto de entrenamiento (nunca de validación ni prueba)."""
    dw = (pares["Y"] - pares["w0"]) / DT
    return {
        "mu_X": pares["X"].mean(0), "sd_X": pares["X"].std(0),
        "mu_Y": pares["Y"].mean(0), "sd_Y": pares["Y"].std(0),
        "sd_dw": dw.std(0),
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


def entrenar(nombre, pares_tr, pares_va, norm, gamma=0.0, dropout=0.0, max_epochs=200,
             lr=LR, batch=BATCH, lam=LAMBDA, paciencia=PACIENCIA, semilla=SEMILLA):
    """Entrena una RedDinamica. Devuelve (modelo en CPU y modo eval, historia por época)."""
    dev = dispositivo()
    torch.manual_seed(semilla)
    nm = _a(norm, dev)

    tr = {k: v.to(dev) for k, v in pares_tr.items()}
    Xn = (tr["X"] - nm["mu_X"]) / nm["sd_X"]
    Yn = (tr["Y"] - nm["mu_Y"]) / nm["sd_Y"]
    Xva = (pares_va["X"].to(dev) - nm["mu_X"]) / nm["sd_X"]
    Yva = (pares_va["Y"].to(dev) - nm["mu_Y"]) / nm["sd_Y"]

    modelo = RedDinamica(dropout=dropout).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)

    n = len(Xn)
    mejor_val, mejor_estado, sin_mejora = float("inf"), None, 0
    historia = []
    print(f"[{nombre}] dispositivo: {dev}, pares: {n}, gamma={gamma}, dropout={dropout}, "
          f"max_epochs={max_epochs}")

    for epoca in range(1, max_epochs + 1):
        t0 = time.time()
        modelo.train()
        perm = torch.randperm(n, device=dev)
        suma, cuenta = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = modelo(Xn[idx])
            perdida = F.mse_loss(pred, Yn[idx])
            perdida = perdida + lam * sum((w ** 2).sum() for w in modelo.pesos())
            if gamma > 0:
                w_pred = pred * nm["sd_Y"] + nm["mu_Y"]
                r = residuo_fisico(tr["w0"][idx], w_pred, tr["tau0"][idx], tr["tau1"][idx],
                                   tr["om0"][idx], tr["om1"][idx]) / nm["sd_dw"]
                perdida = perdida + gamma * (r ** 2).mean()
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            opt.step()
            suma += perdida.item() * len(idx)
            cuenta += len(idx)

        loss_train = suma / cuenta
        val = _mse_validacion(modelo, Xva, Yva)
        historia.append({"epoca": epoca, "loss_train": loss_train, "val_mse_norm": val})

        marca = ""
        if val < mejor_val:
            mejor_val, sin_mejora, marca = val, 0, " *"
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
        print(f"[{nombre}] época {epoca:3d}  loss_train {loss_train:.5f}  "
              f"val_mse_norm {val:.5f}  ({time.time() - t0:.1f} s){marca}", flush=True)
        if sin_mejora >= paciencia:
            print(f"[{nombre}] early stopping: {paciencia} épocas sin mejorar; "
                  f"mejor val_mse_norm {mejor_val:.5f}")
            break

    modelo.load_state_dict(mejor_estado)
    modelo = modelo.cpu().eval()
    return modelo, historia
