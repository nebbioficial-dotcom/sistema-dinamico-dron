"""
Batería de experimentos del objetivo 4 (pregunta de investigación: precisión,
eficiencia de datos y robustez de la PINN frente a la MLP).

Grupos de trabajos:
    semillas  MLP (γ=0, dropout 0.1) y PINN (γ=0.1) con semillas 0-4, 100 % de los datos
    gamma     PINN con γ = 0.01 y γ = 1.0, semillas 0-2
    datos     MLP y PINN con 10 %, 25 % y 50 % de los vuelos de entrenamiento
              (estratificado por tipo de vuelo), semillas 0-2

Cada trabajo guarda resultados/experimentos/<nombre>.json con métricas one-step,
rollout (20/50/100), vuelos con y sin viento, y one-step con ruido en los ángulos.
Si el archivo ya existe, el trabajo se salta (se puede reanudar).

Uso:
    python experimentos.py --listar
    python experimentos.py --worker 0 --workers 4      (reparte los trabajos entre 4 procesos)
    python experimentos.py --solo semillas_MLP_s0 --epocas 2   (prueba rápida)
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from dron.datos import ROOT, leer_vuelos, pares_un_paso
from dron.entrenamiento import entrenar, normalizacion
from dron.evaluacion import rollout, un_paso

CARPETA = os.path.join(ROOT, "resultados", "experimentos")
RUIDO_GRADOS = (0.5, 2.0)


def trabajos():
    lista = []
    for s in range(5):
        lista.append(dict(nombre=f"semillas_MLP_s{s}", modelo="MLP", gamma=0.0, dropout=0.1, fraccion=1.0, semilla=s))
        lista.append(dict(nombre=f"semillas_PINN_s{s}", modelo="PINN", gamma=0.1, dropout=0.0, fraccion=1.0, semilla=s))
    for g in (0.01, 1.0):
        for s in range(3):
            lista.append(dict(nombre=f"gamma_PINN_g{g}_s{s}", modelo="PINN", gamma=g, dropout=0.0, fraccion=1.0, semilla=s))
    for f in (0.1, 0.25, 0.5):
        for s in range(3):
            lista.append(dict(nombre=f"datos_MLP_f{f}_s{s}", modelo="MLP", gamma=0.0, dropout=0.1, fraccion=f, semilla=s))
            lista.append(dict(nombre=f"datos_PINN_f{f}_s{s}", modelo="PINN", gamma=0.1, dropout=0.0, fraccion=f, semilla=s))
    return lista


def submuestra(vuelos, fraccion, semilla):
    """Subconjunto de vuelos estratificado por tipo (al menos uno por tipo)."""
    if fraccion >= 1.0:
        return vuelos
    rng = random.Random(1000 + semilla)
    por_tipo = {}
    for v in vuelos:
        por_tipo.setdefault(v["tipo"], []).append(v)
    elegidos = []
    for tipo in sorted(por_tipo):
        grupo = por_tipo[tipo]
        n = max(1, round(fraccion * len(grupo)))
        elegidos += rng.sample(grupo, n)
    return elegidos


def con_viento(v):
    w = np.stack([v["viento_n"], v["viento_e"], v["viento_d"]], 1)
    return float(np.abs(w).max()) > 1e-6


def evaluar(modelo, norm, te_v, semilla):
    out = {}
    pares = pares_un_paso(te_v)
    out["un_paso"] = un_paso(modelo, norm, pares)
    out["rollout"] = {str(k): v for k, v in rollout(modelo, norm, te_v).items()}

    for etiqueta, sub in (("con_viento", [v for v in te_v if con_viento(v)]),
                          ("sin_viento", [v for v in te_v if not con_viento(v)])):
        p = pares_un_paso(sub)
        r = rollout(modelo, norm, sub, horizontes=(100,))
        out[etiqueta] = {"vuelos": len(sub), "un_paso": un_paso(modelo, norm, p),
                         "rollout_100": r[100], "inicios": r["inicios"]}

    g = torch.Generator().manual_seed(semilla)
    for grados in RUIDO_GRADOS:
        ruidosos = dict(pares)
        X = pares["X"].clone()
        X[:, :3] += torch.randn(X.shape[0], 3, generator=g) * math.radians(grados)
        ruidosos["X"] = X
        out[f"ruido_{grados}deg"] = un_paso(modelo, norm, ruidosos)
    return out


def correr(job, datos, max_epochs):
    tr_v = submuestra(datos["tr"], job["fraccion"], job["semilla"])
    pares_tr = pares_un_paso(tr_v)
    norm = normalizacion(pares_tr)
    t0 = time.time()
    modelo, hist = entrenar(job["nombre"], pares_tr, datos["pares_va"], norm,
                            gamma=job["gamma"], dropout=job["dropout"],
                            max_epochs=max_epochs, semilla=job["semilla"])
    t_ent = time.time() - t0
    mejor = min(hist, key=lambda h: h["val_mse_norm"])
    res = {
        "config": job,
        "vuelos_entrenamiento": len(tr_v),
        "pares_entrenamiento": len(pares_tr["X"]),
        "epocas": len(hist),
        "mejor_epoca": mejor["epoca"],
        "mejor_val_mse_norm": mejor["val_mse_norm"],
        "tiempo_entrenamiento_s": t_ent,
        "historia": hist,
        "prueba": evaluar(modelo, norm, datos["te"], job["semilla"]),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--solo", default=None, help="ejecuta solo este trabajo")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--listar", action="store_true")
    args = ap.parse_args()

    lista = trabajos()
    if args.listar:
        for i, j in enumerate(lista):
            print(i % args.workers, j["nombre"])
        print(len(lista), "trabajos")
        return
    if args.solo:
        lista = [j for j in lista if j["nombre"] == args.solo]
    else:
        lista = [j for i, j in enumerate(lista) if i % args.workers == args.worker]

    os.makedirs(CARPETA, exist_ok=True)
    datos = {"tr": leer_vuelos("entrenamiento"), "te": leer_vuelos("prueba")}
    datos["pares_va"] = pares_un_paso(leer_vuelos("validacion"))

    for job in lista:
        destino = os.path.join(CARPETA, job["nombre"] + ".json")
        if os.path.exists(destino) and not args.solo:
            print(f"[saltado] {job['nombre']} ya existe")
            continue
        print(f"=== {job['nombre']} ===", flush=True)
        res = correr(job, datos, args.epocas)
        if args.solo and args.epocas < 200:
            destino = destino.replace(".json", "_prueba.json")
        with open(destino, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"[ok] {job['nombre']}: {res['epocas']} épocas, "
              f"val {res['mejor_val_mse_norm']:.4f}, {res['tiempo_entrenamiento_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
