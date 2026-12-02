"""
Figuras y métricas adicionales: curvas de aprendizaje, predicción frente a valor real,
distribución del error, un ejemplo de rollout y la tabla MAE / RMSE / R2.

Usa los modelos guardados (resultados/mlp.pt y pinn.pt, semilla 0) y el conjunto de prueba.
Salida: articulo/figuras/*.pdf y articulo/metricas_extra.json

Uso (desde la raíz del repositorio):  python articulo/generar_figuras_extra.py
"""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "articulo"))

from dron.datos import entradas, leer_vuelos, pares_un_paso, OMEGA        # noqa: E402
from dron.entrenamiento import normalizacion                              # noqa: E402
from dron.evaluacion import _predecir                                     # noqa: E402
from dron.fisica import DT, derivada_angulos                              # noqa: E402
from dron.modelos import RedDinamica                                      # noqa: E402
import generar_figuras as gf                                              # noqa: E402  (estilo)

SALIDA = gf.SALIDA
C_MLP, C_PINN, C_PERS, TINTA_2 = gf.C_MLP, gf.C_PINN, gf.C_PERS, gf.TINTA_2
COL, COL2 = gf.COL, gf.COL2
EJES = gf.EJES


def cargar_modelo(nombre):
    m = RedDinamica()
    m.load_state_dict(torch.load(os.path.join(RAIZ, "resultados", nombre), weights_only=True))
    return m.eval()


def metricas(pred, real):
    e = pred - real
    mae = e.abs().mean(0)
    rmse = torch.sqrt((e ** 2).mean(0))
    r2 = 1 - (e ** 2).sum(0) / ((real - real.mean(0)) ** 2).sum(0)
    return mae.tolist(), rmse.tolist(), r2.tolist()


# ------------------------------------------------------------------ figuras
def fig_curvas():
    d = defaultdict(lambda: {"e": [], "tr": [], "va": []})
    with open(os.path.join(RAIZ, "resultados", "historia_entrenamiento.csv"), encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            m = d[fila["modelo"]]
            m["e"].append(int(fila["epoca"]))
            m["tr"].append(float(fila["loss_train"]))
            m["va"].append(float(fila["val_mse_norm"]))
    fig, axs = plt.subplots(1, 2, figsize=(gf.COL2, 2.1))
    for modelo, color, marca in [("MLP", C_MLP, "o"), ("PINN", C_PINN, "s")]:
        m = d[modelo]
        paso = max(1, len(m["e"]) // 8)
        axs[0].plot(m["e"], m["tr"], color=color, marker=marca, markevery=paso, markersize=3, label=modelo)
        axs[1].plot(m["e"], m["va"], color=color, marker=marca, markevery=paso, markersize=3, label=modelo)
    axs[0].set_title("Pérdida de entrenamiento", loc="left", fontsize=8)
    axs[1].set_title("MSE de validación (normalizado)", loc="left", fontsize=8)
    for ax in axs:
        ax.set_xlabel("Época")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("Valor (escala log.)")
    axs[0].legend(loc="upper right")
    fig.tight_layout(w_pad=1.0)
    gf.guardar(fig, "fig_curvas")


def fig_dispersion(real, preds):
    fig, axs = plt.subplots(2, 3, figsize=(gf.COL2, 4.0), sharex="col", sharey="col")
    for i, (nombre, color) in enumerate([("MLP", C_MLP), ("PINN", C_PINN)]):
        for k in range(3):
            ax = axs[i, k]
            x, y = real[:, k].numpy(), preds[nombre][:, k].numpy()
            lim = np.percentile(np.abs(np.concatenate([x, y])), 99.5) * 1.05
            ax.hexbin(x, y, gridsize=45, extent=(-lim, lim, -lim, lim), bins="log",
                      cmap="Blues" if nombre == "MLP" else "Oranges", mincnt=1, linewidths=0)
            ax.plot([-lim, lim], [-lim, lim], color=TINTA_2, lw=0.7, ls="--")
            r2 = 1 - ((y - x) ** 2).sum() / ((x - x.mean()) ** 2).sum()
            ax.text(0.04, 0.93, f"{nombre}  $R^2$={r2:.3f}", transform=ax.transAxes, fontsize=7, va="top")
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            if i == 1:
                ax.set_xlabel(f"{EJES[k]} real (rad/s)")
            if k == 0:
                ax.set_ylabel("Predicha (rad/s)")
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    gf.guardar(fig, "fig_dispersion")


def fig_error(real, preds, pers):
    fig, axs = plt.subplots(1, 3, figsize=(gf.COL2, 2.0), sharey=True)
    for k in range(3):
        ax = axs[k]
        lim = 2.0
        bins = np.linspace(-lim, lim, 80)
        for nombre, color, datos in [("MLP", C_MLP, preds["MLP"]), ("PINN", C_PINN, preds["PINN"])]:
            ax.hist((datos[:, k] - real[:, k]).numpy(), bins=bins, histtype="step", color=color,
                    lw=1.1, density=True, label=nombre)
        ax.hist((pers[:, k] - real[:, k]).numpy(), bins=bins, histtype="step", color=C_PERS,
                lw=1.0, ls="--", density=True, label="Persistencia")
        ax.set_xlabel(f"Error en {EJES[k]} (rad/s)")
        ax.set_title(EJES[k], loc="left", fontsize=8)
    axs[0].set_ylabel("Densidad")
    axs[0].legend(loc="upper right", handlelength=1.8)
    fig.tight_layout(w_pad=0.6)
    gf.guardar(fig, "fig_error")


def fig_ejemplo_rollout(modelos, norm, vuelos):
    h = 100
    # primer inicio sin suelo con buena excitación: el de mayor variación de p+q
    mejor = None
    for iv, v in enumerate(vuelos):
        suelo = v["en_suelo"] > 0.5
        for k in range(0, len(suelo) - h, 100):
            if suelo[k:k + h + 1].any():
                continue
            W = np.stack([v[c] for c in OMEGA], 1)[k:k + h + 1]
            amp = W[:, :2].std()
            if mejor is None or amp > mejor[0]:
                mejor = (amp, iv, k)
    _, iv, k = mejor
    v = vuelos[iv]
    X = torch.from_numpy(entradas(v)).float()[k:k + h + 1]
    W = torch.from_numpy(np.stack([v[c] for c in OMEGA], 1)).float()[k:k + h + 1]
    trayectorias = {}
    for nombre, m in modelos.items():
        ang = X[0:1, :3].clone()
        sal = []
        with torch.no_grad():
            for j in range(h):
                x = torch.cat([ang, X[j:j + 1, 3:]], dim=1)
                w = _predecir(m, norm, x)
                ang = ang + DT * derivada_angulos(ang, w)
                ang[:, 2] = torch.atan2(torch.sin(ang[:, 2]), torch.cos(ang[:, 2]))
                sal.append(w[0])
        trayectorias[nombre] = torch.stack(sal).numpy()
    t = np.arange(1, h + 1) * DT
    fig, axs = plt.subplots(3, 1, figsize=(gf.COL, 3.9), sharex=True)
    for kk, ax in enumerate(axs):
        ax.plot(t, W[1:, kk].numpy(), color="#191919", lw=1.0, label="Real")
        ax.plot(t, trayectorias["MLP"][:, kk], color=C_MLP, lw=1.1, label="MLP")
        ax.plot(t, trayectorias["PINN"][:, kk], color=C_PINN, lw=1.1, ls="--", label="PINN")
        ax.set_ylabel(f"{EJES[kk]} (rad/s)")
    axs[-1].set_xlabel("Tiempo desde el inicio (s)")
    axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), handlelength=1.8)
    fig.tight_layout(h_pad=0.4)
    gf.guardar(fig, "fig_ejemplo_rollout")


def main():
    te_v = leer_vuelos("prueba")
    pares_te = pares_un_paso(te_v)
    pares_tr = pares_un_paso(leer_vuelos("entrenamiento"))
    norm = normalizacion(pares_tr)
    modelos = {"MLP": cargar_modelo("mlp.pt"), "PINN": cargar_modelo("pinn.pt")}

    real = pares_te["Y"]
    preds = {n: _predecir(m, norm, pares_te["X"]) for n, m in modelos.items()}
    pers = pares_te["w0"]

    tabla = {}
    for nombre, p in [("MLP", preds["MLP"]), ("PINN", preds["PINN"]), ("Persistencia", pers)]:
        mae, rmse, r2 = metricas(p, real)
        tabla[nombre] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    with open(os.path.join(RAIZ, "articulo", "metricas_extra.json"), "w", encoding="utf-8") as f:
        json.dump(tabla, f, indent=2)
    print("Métricas a un paso (prueba):")
    for n, t in tabla.items():
        print(f"  {n:13s} MAE {np.round(t['MAE'], 4)}  RMSE {np.round(t['RMSE'], 4)}  R2 {np.round(t['R2'], 3)}")

    print("Figuras:")
    fig_curvas()
    fig_dispersion(real, preds)
    fig_error(real, preds, pers)
    fig_ejemplo_rollout(modelos, norm, te_v)


if __name__ == "__main__":
    main()
