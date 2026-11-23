"""
Resume resultados/experimentos/*.json en docs/EXPERIMENTOS.md (media ± desviación entre semillas).

Uso: python resumen_experimentos.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from dron.datos import ROOT

CARPETA = os.path.join(ROOT, "resultados", "experimentos")
SALIDA = os.path.join(ROOT, "docs", "EXPERIMENTOS.md")
EJES = ("p", "q", "r")


def cargar():
    res = []
    for f in sorted(glob.glob(os.path.join(CARPETA, "*.json"))):
        if f.endswith("_prueba.json"):
            continue
        with open(f, encoding="utf-8") as fh:
            res.append(json.load(fh))
    return res


def ms(vals, dec=4):
    a = np.asarray(vals, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.{dec}f}"
    return f"{a.mean():.{dec}f} ± {a.std(ddof=1):.{dec}f}"


def grupo(res, **filtro):
    return [r for r in res if all(r["config"][k] == v for k, v in filtro.items())]


def fila_metricas(rs, extraer, dec=4):
    return [ms([extraer(r)[i] for r in rs], dec) for i in range(3)]


def tabla(encabezado, filas):
    lineas = ["| " + " | ".join(encabezado) + " |", "|" + "---|" * len(encabezado)]
    lineas += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(lineas)


def main():
    res = cargar()
    if not res:
        print("No hay resultados en", CARPETA)
        return
    out = ["# Experimentos del objetivo 4", "",
           f"Generado por `resumen_experimentos.py` a partir de {len(res)} entrenamientos en "
           "`resultados/experimentos/`. Valores: media ± desviación estándar entre semillas; "
           "RMSE en rad/s sobre los 16 vuelos de prueba (residuo físico en rad/s²).", ""]

    base = {"MLP": grupo(res, modelo="MLP", fraccion=1.0, gamma=0.0),
            "PINN": grupo(res, modelo="PINN", fraccion=1.0, gamma=0.1)}
    pers = res[0]["prueba"]

    # 1) Precisión con varias semillas
    out += ["## 1. Precisión: MLP frente a PINN (100 % de los datos)", ""]
    filas = []
    for m, rs in base.items():
        if rs:
            filas.append([f"{m} ({len(rs)} semillas)", *fila_metricas(rs, lambda r: r["prueba"]["un_paso"]["rmse_red"]),
                          ms([r["epocas"] for r in rs], 1)])
    filas.append(["Persistencia", *[f"{x:.4f}" for x in pers["un_paso"]["rmse_persistencia"]], "—"])
    out += ["**One-step (RMSE)**", "", tabla(["Modelo", *EJES, "Épocas"], filas), ""]

    for h in ("20", "50", "100"):
        filas = [[f"{m}", *fila_metricas(rs, lambda r, h=h: r["prueba"]["rollout"][h]["rmse_red"])]
                 for m, rs in base.items() if rs]
        filas.append(["Persistencia", *[f"{x:.4f}" for x in pers["rollout"][h]["rmse_persistencia"]]])
        out += [f"**Rollout {h} pasos ({int(h) / 100:.1f} s)**", "", tabla(["Modelo", *EJES], filas), ""]

    filas = [[m, *fila_metricas(rs, lambda r: r["prueba"]["un_paso"]["rmse_residuo_fisico"], 2)]
             for m, rs in base.items() if rs]
    out += ["**Residuo físico (one-step, rad/s²)**", "", tabla(["Modelo", *EJES], filas), ""]

    # 2) Barrido de gamma
    out += ["## 2. Peso de la física γ (PINN, 100 % de los datos)", ""]
    filas = []
    for g in sorted({r["config"]["gamma"] for r in res if r["config"]["modelo"] == "PINN"}):
        rs = grupo(res, modelo="PINN", fraccion=1.0, gamma=g)
        if rs:
            filas.append([f"γ = {g} ({len(rs)})",
                          *fila_metricas(rs, lambda r: r["prueba"]["un_paso"]["rmse_red"]),
                          ms([np.mean(r["prueba"]["rollout"]["100"]["rmse_red"]) for r in rs]),
                          ms([np.mean(r["prueba"]["un_paso"]["rmse_residuo_fisico"]) for r in rs], 2),
                          ms([r["epocas"] for r in rs], 1)])
    if base["MLP"]:
        rs = base["MLP"]
        filas.append([f"MLP ({len(rs)})", *fila_metricas(rs, lambda r: r["prueba"]["un_paso"]["rmse_red"]),
                      ms([np.mean(r["prueba"]["rollout"]["100"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["un_paso"]["rmse_residuo_fisico"]) for r in rs], 2),
                      ms([r["epocas"] for r in rs], 1)])
    out += [tabla(["Configuración", "one-step p", "one-step q", "one-step r",
                   "rollout 100 (media p,q,r)", "residuo (media)", "Épocas"], filas), ""]

    # 3) Eficiencia de datos
    out += ["## 3. Eficiencia de datos", "",
            "Entrenamiento con una fracción de los 68 vuelos (estratificada por tipo de vuelo); "
            "validación y prueba completas. Métrica: media de p, q, r.", ""]
    filas = []
    for f in sorted({r["config"]["fraccion"] for r in res}):
        fila = [f"{int(f * 100)} %"]
        for m, g in (("MLP", 0.0), ("PINN", 0.1)):
            rs = grupo(res, modelo=m, fraccion=f, gamma=g)
            fila += [ms([np.mean(r["prueba"]["un_paso"]["rmse_red"]) for r in rs]) if rs else "—",
                     ms([np.mean(r["prueba"]["rollout"]["100"]["rmse_red"]) for r in rs]) if rs else "—"]
        vuelos = grupo(res, fraccion=f)
        fila.insert(1, vuelos[0]["vuelos_entrenamiento"] if vuelos else "—")
        filas.append(fila)
    out += [tabla(["Datos", "Vuelos", "MLP one-step", "MLP rollout 100", "PINN one-step", "PINN rollout 100"], filas), ""]

    # 4) Robustez
    out += ["## 4. Robustez", "",
            "Viento: los 16 vuelos de prueba separados en 4 con viento y 12 sin viento. "
            "Ruido: ruido gaussiano añadido a los ángulos de entrada en la prueba one-step. "
            "La prueba no tiene vuelos con carga útil, así que la carga no se puede evaluar aquí. "
            "Métrica: media de p, q, r.", ""]
    filas = []
    for m, rs in base.items():
        if not rs:
            continue
        filas.append([m,
                      ms([np.mean(r["prueba"]["sin_viento"]["un_paso"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["con_viento"]["un_paso"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["sin_viento"]["rollout_100"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["con_viento"]["rollout_100"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["un_paso"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["ruido_0.5deg"]["rmse_red"]) for r in rs]),
                      ms([np.mean(r["prueba"]["ruido_2.0deg"]["rmse_red"]) for r in rs])])
    out += [tabla(["Modelo", "one-step sin viento", "one-step con viento", "rollout 100 sin viento",
                   "rollout 100 con viento", "one-step sin ruido", "ruido 0.5°", "ruido 2°"], filas), ""]

    t = sum(r["tiempo_entrenamiento_s"] for r in res)
    out += [f"Tiempo total de entrenamiento sumado: {t / 60:.0f} min (4 procesos en paralelo en la RTX 2060 SUPER).", ""]

    lectura = os.path.join(ROOT, "docs", "EXPERIMENTOS_lectura.md")
    if os.path.exists(lectura):
        with open(lectura, encoding="utf-8") as f:
            out += [f.read()]

    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("escrito:", SALIDA, f"({len(res)} entrenamientos)")


if __name__ == "__main__":
    main()
