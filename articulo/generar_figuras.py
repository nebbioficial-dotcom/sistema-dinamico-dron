"""
Genera las figuras del artículo a partir de los resultados del repositorio.

Entradas:  resultados/experimentos/*.json  (34 entrenamientos)
           resultados/historia_entrenamiento.csv
Salida:    articulo/figuras/*.pdf  (vectoriales, listas para IEEEtran)

Los tiempos del ESP32-S3 (fig_tiempos) son las estadísticas del informe impreso por la
placa; se declaran como constantes abajo porque el sketch no guarda las muestras brutas.

Uso (desde la raíz del repositorio):  python articulo/generar_figuras.py
"""
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "articulo", "figuras")
os.makedirs(SALIDA, exist_ok=True)

# ---- estilo (columna simple IEEE = 3.5 in, doble = 7.16 in) ----
C_MLP, C_PINN, C_PERS = "#257de0", "#f47230", "#7a7a7a"
TINTA, TINTA_2 = "#191919", "#555555"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": TINTA_2, "axes.linewidth": 0.6, "axes.labelcolor": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2, "text.color": TINTA,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.4, "axes.axisbelow": True,
    "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL, COL2 = 3.5, 7.16
EJES = ["$p$", "$q$", "$r$"]
HORIZONTES = ["20", "50", "100"]


# ------------------------------------------------------------------ carga
def cargar():
    corridas = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "resultados", "experimentos", "*.json"))):
        with open(ruta, encoding="utf-8") as f:
            d = json.load(f)
        c = d["config"]
        corridas.append({"modelo": c["modelo"], "gamma": c["gamma"], "frac": c["fraccion"],
                         "semilla": c["semilla"], "grupo": c["nombre"].split("_")[0],
                         "prueba": d["prueba"], "epocas": d["epocas"]})
    return corridas


def seleccionar(corridas, modelo, gamma=None, frac=None):
    sel = [r for r in corridas if r["modelo"] == modelo
           and (gamma is None or abs(r["gamma"] - gamma) < 1e-9)
           and (frac is None or abs(r["frac"] - frac) < 1e-9)]
    return sel


def media_std(valores):
    a = np.asarray(valores, dtype=float)
    return a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else np.zeros_like(a.mean(0)))


def guardar(fig, nombre):
    ruta = os.path.join(SALIDA, nombre + ".pdf")
    fig.savefig(ruta)
    plt.close(fig)
    print("  ", os.path.relpath(ruta, RAIZ))


def etiquetar_panel(ax, letra):
    ax.text(-0.02, 1.04, f"({letra})", transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="right")


# ------------------------------------------------------------------ figuras
def fig_un_paso(corridas):
    mlp = seleccionar(corridas, "MLP", gamma=0.0, frac=1.0)
    pinn = seleccionar(corridas, "PINN", gamma=0.1, frac=1.0)
    m, ms = media_std([r["prueba"]["un_paso"]["rmse_red"] for r in mlp])
    p, ps = media_std([r["prueba"]["un_paso"]["rmse_red"] for r in pinn])
    per = np.array(mlp[0]["prueba"]["un_paso"]["rmse_persistencia"])

    fig, ax = plt.subplots(figsize=(COL, 2.1))
    x = np.arange(3)
    w = 0.26
    ax.bar(x - w, m, w, yerr=ms, color=C_MLP, label="MLP", capsize=1.5, error_kw={"lw": 0.6})
    ax.bar(x, p, w, yerr=ps, color=C_PINN, hatch="////", edgecolor="white", linewidth=0,
           label="PINN", capsize=1.5, error_kw={"lw": 0.6})
    ax.bar(x + w, per, w, color=C_PERS, label="Persistencia")
    ax.set_xticks(x, EJES)
    ax.set_ylabel("RMSE un paso (rad/s)")
    ax.set_ylim(0, 0.5)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.2,
              columnspacing=1.0)
    guardar(fig, "fig_un_paso")


def fig_rollout(corridas):
    mlp = seleccionar(corridas, "MLP", gamma=0.0, frac=1.0)
    pinn = seleccionar(corridas, "PINN", gamma=0.1, frac=1.0)
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.0), sharey=True)
    hx = [int(h) / 100 for h in HORIZONTES]
    for k, ax in enumerate(axs):
        for lista, color, marca, nombre in [(mlp, C_MLP, "o", "MLP"), (pinn, C_PINN, "s", "PINN")]:
            vals = [[r["prueba"]["rollout"][h]["rmse_red"][k] for h in HORIZONTES] for r in lista]
            mu, sd = media_std(vals)
            ax.errorbar(hx, mu, yerr=sd, color=color, marker=marca, capsize=2, label=nombre,
                        elinewidth=0.7)
        per = [mlp[0]["prueba"]["rollout"][h]["rmse_persistencia"][k] for h in HORIZONTES]
        ax.plot(hx, per, color=C_PERS, ls="--", marker="^", label="Persistencia")
        ax.set_xticks(hx)
        ax.set_xlabel("Horizonte (s)")
        ax.set_title(EJES[k], loc="left", fontsize=8)
        ax.set_ylim(0, 0.95)
    axs[0].set_ylabel("RMSE rollout (rad/s)")
    axs[0].legend(loc="lower right", handlelength=1.8)
    fig.tight_layout(w_pad=0.6)
    guardar(fig, "fig_rollout")


def fig_gamma(corridas):
    pasos = [0.01, 0.1, 1.0]
    mu, sd = [], []
    for g in pasos:
        r = seleccionar(corridas, "PINN", gamma=g, frac=1.0)
        a, b = media_std([np.mean(x["prueba"]["un_paso"]["rmse_red"]) for x in r])
        mu.append(float(a)); sd.append(float(b))
    mlp = seleccionar(corridas, "MLP", gamma=0.0, frac=1.0)
    mm, _ = media_std([np.mean(x["prueba"]["un_paso"]["rmse_red"]) for x in mlp])

    fig, ax = plt.subplots(figsize=(COL, 2.0))
    ax.errorbar(pasos, mu, yerr=sd, color=C_PINN, marker="s", capsize=2, elinewidth=0.7)
    ax.axhline(float(mm), color=C_MLP, ls="--", lw=1.0)
    ax.text(1.0, float(mm) - 0.0016, "MLP", color=TINTA_2, ha="right", va="top", fontsize=7)
    ax.text(0.01, mu[0] + 0.0012, "PINN", color=TINTA_2, ha="left", va="bottom", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(pasos, ["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_xlabel(r"Peso de la física $\gamma$")
    ax.set_ylabel("RMSE un paso, media (rad/s)")
    ax.set_xlim(0.006, 1.7)
    ax.set_ylim(float(mm) - 0.004, max(mu) + 0.004)
    guardar(fig, "fig_gamma")


def fig_datos(corridas):
    fracs = [0.1, 0.25, 0.5, 1.0]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for modelo, gamma, color, marca in [("MLP", 0.0, C_MLP, "o"), ("PINN", 0.1, C_PINN, "s")]:
        mu, sd = [], []
        for f in fracs:
            r = seleccionar(corridas, modelo, gamma=gamma, frac=f)
            a, b = media_std([np.mean(x["prueba"]["un_paso"]["rmse_red"]) for x in r])
            mu.append(float(a)); sd.append(float(b))
        ax.errorbar([f * 100 for f in fracs], mu, yerr=sd, color=color, marker=marca, capsize=2,
                    elinewidth=0.7, label=modelo)
    ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    ax.set_xlabel("Vuelos de entrenamiento (%)")
    ax.set_ylabel("RMSE un paso, media (rad/s)")
    ax.legend(loc="upper right")
    guardar(fig, "fig_datos")


def fig_robustez(corridas):
    mlp = seleccionar(corridas, "MLP", gamma=0.0, frac=1.0)
    pinn = seleccionar(corridas, "PINN", gamma=0.1, frac=1.0)

    def prom(lista, f):
        return media_std([np.mean(f(r["prueba"])) for r in lista])

    cond_viento = [("Sin viento", lambda p: p["sin_viento"]["un_paso"]["rmse_red"]),
                   ("Con viento", lambda p: p["con_viento"]["un_paso"]["rmse_red"])]
    cond_ruido = [("0°", lambda p: p["un_paso"]["rmse_red"]),
                  ("0.5°", lambda p: p["ruido_0.5deg"]["rmse_red"]),
                  ("2°", lambda p: p["ruido_2.0deg"]["rmse_red"])]

    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.0), gridspec_kw={"width_ratios": [2, 3]},
                            sharey=True)
    for ax, conds, titulo, letra in [(axs[0], cond_viento, "Viento", "a"),
                                     (axs[1], cond_ruido, "Ruido en ángulos", "b")]:
        x = np.arange(len(conds))
        w = 0.36
        for desplaz, lista, color, hatch, nombre in [(-w / 2, mlp, C_MLP, None, "MLP"),
                                                     (w / 2, pinn, C_PINN, "////", "PINN")]:
            mu = [float(prom(lista, f)[0]) for _, f in conds]
            sd = [float(prom(lista, f)[1]) for _, f in conds]
            ax.bar(x + desplaz, mu, w, yerr=sd, color=color, hatch=hatch, edgecolor="white",
                   linewidth=0, capsize=1.5, error_kw={"lw": 0.6}, label=nombre)
        ax.set_xticks(x, [n for n, _ in conds])
        ax.set_title(titulo, loc="left", fontsize=8)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("RMSE un paso, media (rad/s)")
    axs[0].set_ylim(0, 0.6)
    axs[0].legend(loc="upper left", handlelength=1.2)
    fig.tight_layout(w_pad=0.8)
    guardar(fig, "fig_robustez")


def fig_entrenamiento():
    datos = defaultdict(lambda: ([], []))
    with open(os.path.join(RAIZ, "resultados", "historia_entrenamiento.csv"), encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            e, v = datos[fila["modelo"]]
            e.append(int(fila["epoca"])); v.append(float(fila["val_mse_norm"]))
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for modelo, color, marca in [("MLP", C_MLP, "o"), ("PINN", C_PINN, "s")]:
        e, v = datos[modelo]
        ax.plot(e, v, color=color, marker=marca, markevery=max(1, len(e) // 8), markersize=3,
                label=modelo)
        ax.text(e[-1], v[-1] + 0.012, f"parada: época {e[-1]}", color=TINTA_2, fontsize=6.5,
                ha="right" if modelo == "MLP" else "left")
    ax.set_xlabel("Época")
    ax.set_ylabel("MSE de validación normalizado")
    ax.legend(loc="upper right")
    guardar(fig, "fig_entrenamiento")


def fig_tiempos():
    # Informe impreso por la placa (ESP32-S3, 240 MHz, 1000 muestras), docs/INFORME_ESP32S3.md
    est = [("Mínimo", 393), ("Mediana", 401), ("Media", 402.15), ("p99", 413), ("Máximo", 1330)]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    y = np.arange(len(est))[::-1]
    ax.barh(y, [v for _, v in est], height=0.55, color=C_MLP)
    for yi, (_, v) in zip(y, est):
        ax.text(v + 25, yi, f"{v:.0f}" if v == int(v) else f"{v:.1f}", va="center", fontsize=7)
    ax.axvline(1000, color=C_PINN, lw=1.0, ls="--")
    ax.axvline(2000, color=C_PERS, lw=1.0, ls="--")
    ax.text(1000 - 25, 4.62, "1 kHz", color=TINTA_2, fontsize=7, ha="right", va="center")
    ax.text(2000 - 25, 4.62, "500 Hz", color=TINTA_2, fontsize=7, ha="right", va="center")
    ax.set_yticks(y, [n for n, _ in est])
    ax.set_xlim(0, 2150)
    ax.set_ylim(-0.6, 4.95)
    ax.set_xlabel("Tiempo de inferencia (µs)")
    ax.grid(axis="y", visible=False)
    guardar(fig, "fig_tiempos")


if __name__ == "__main__":
    corridas = cargar()
    print(f"{len(corridas)} entrenamientos cargados. Figuras:")
    fig_un_paso(corridas)
    fig_rollout(corridas)
    fig_gamma(corridas)
    fig_datos(corridas)
    fig_robustez(corridas)
    fig_entrenamiento()
    fig_tiempos()
