"""
Versión 2: MLP vs PINN con entrada de 11 variables (incluye omega_k) y objetivo delta_omega.
La versión 1 (main.py y dron/) no se modifica. Guía completa: docs/GUIA_V2.md

Uso (desde la carpeta del proyecto, con el entorno conda activado):
    python main_v2.py --verificar          revisa entorno, GPU y datos; NO entrena
    python main_v2.py --rapido             prueba de humo: 2 épocas y pocos vuelos (minutos)
    python main_v2.py                      MLP y PINN, semilla 0, hasta 200 épocas
    python main_v2.py --semillas 0 1 2 3 4 cinco semillas de cada modelo

Opciones:
    --modelos MLP PINN    modelos a entrenar (por defecto ambos)
    --gamma 0.1           peso de la física en la PINN
    --sin-colocacion      PINN sin puntos de colocación (solo residuo en los datos)
    --dropout 0.0         dropout común a las dos redes
    --fraccion 1.0        fracción de vuelos de entrenamiento (eficiencia de datos)
    --epocas 200          máximo de épocas
    --salida NOMBRE       subcarpeta dentro de resultados_v2/ (por defecto, se arma con las opciones)
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import torch

from dron.datos import CARPETA_DATOS, ROOT
from dron.modelos import RedDinamica
from dron_v2.datos import N_ENTRADAS, leer_vuelos, pares_un_paso, submuestrear_vuelos
from dron_v2.entrenamiento import dispositivo, entrenar, normalizacion
from dron_v2.evaluacion import rollout, un_paso

EJES = ["p", "q", "r"]


def parsear_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verificar", action="store_true")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--modelos", nargs="+", default=["MLP", "PINN"], choices=["MLP", "PINN"])
    ap.add_argument("--semillas", nargs="+", type=int, default=[0])
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--sin-colocacion", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--fraccion", type=float, default=1.0)
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--salida", default=None)
    return ap.parse_args()


def verificar():
    print("=== Verificación del entorno (no se entrena nada) ===")
    print(f"Python {sys.version.split()[0]} en {platform.system()} {platform.release()}")
    print(f"PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB  -> se entrenará en CUDA")
    else:
        print("GPU: no disponible -> se entrenará en CPU (más lento; ver docs/GUIA_V2.md)")
    print(f"Dataset: {CARPETA_DATOS}")
    t0 = time.time()
    tr = pares_un_paso(leer_vuelos("entrenamiento"))
    va = pares_un_paso(leer_vuelos("validacion"))
    te_v = leer_vuelos("prueba")
    te = pares_un_paso(te_v)
    print(f"Pares: entrenamiento {len(tr['X'])}, validación {len(va['X'])}, prueba {len(te['X'])} "
          f"({time.time() - t0:.0f} s de carga)")
    assert tr["X"].shape[1] == N_ENTRADAS and torch.isfinite(tr["X"]).all() and torch.isfinite(tr["Y"]).all()
    from dron_v2.fisica import residuo_fisico
    r = residuo_fisico(te["w0"], te["Y"], te["om0"], te["om1"])
    print("Residuo de Newton-Euler con los datos reales y la física desde el PWM (rad/s^2): "
          + ", ".join(f"{e} {v:.3f}" for e, v in zip(EJES, torch.sqrt((r ** 2).mean(0)).tolist())))
    print("Escala del incremento / dt (rad/s^2): "
          + ", ".join(f"{e} {v:.3f}" for e, v in zip(EJES, (te["Y"] / 0.01).std(0).tolist())))
    n_par = sum(p.numel() for p in RedDinamica(entradas=N_ENTRADAS).parameters())
    print(f"Red {N_ENTRADAS}-64-64-32-3: {n_par} parámetros ({n_par * 4 / 1024:.1f} KB en float32)")
    print("Todo listo. Para entrenar: python main_v2.py")


def imprimir_tabla(titulo, resultados, clave, con_persistencia=None, fmt="{:10.4f}", fila_extra="persistencia"):
    print(titulo)
    print(f"  {'modelo':14s}" + "".join(f"{e:>10s}" for e in EJES))
    for nombre, res in resultados.items():
        print(f"  {nombre:14s}" + "".join(fmt.format(x) for x in res["un_paso"][clave]))
    if con_persistencia:
        v = next(iter(resultados.values()))["un_paso"][con_persistencia]
        print(f"  {fila_extra:14s}" + "".join(fmt.format(x) for x in v))


def main():
    args = parsear_args()
    if args.verificar:
        verificar()
        return
    if args.rapido:
        args.epocas = 2

    etiqueta = args.salida or (
        ("rapido_" if args.rapido else "")
        + f"g{args.gamma}_d{args.dropout}_f{args.fraccion}" + ("_sincoloc" if args.sin_colocacion else ""))
    carpeta = os.path.join(ROOT, "resultados_v2", etiqueta)
    os.makedirs(carpeta, exist_ok=True)

    print("=== Versión 2: entrada de 11 variables (con omega_k), objetivo delta_omega ===")
    print(f"Dispositivo: {dispositivo()}  |  resultados en: {carpeta}\n")

    tr_v, va_v, te_v = (leer_vuelos(p) for p in ("entrenamiento", "validacion", "prueba"))
    tr_v = submuestrear_vuelos(tr_v, args.fraccion)
    if args.rapido:   # prueba de humo: pocos vuelos
        tr_v, va_v, te_v = tr_v[::10], va_v[::4], te_v[::4]
    pares_tr, pares_va, pares_te = (pares_un_paso(v) for v in (tr_v, va_v, te_v))
    print(f"Vuelos: {len(tr_v)} / {len(va_v)} / {len(te_v)}  ->  pares: {len(pares_tr['X'])} / "
          f"{len(pares_va['X'])} / {len(pares_te['X'])}\n")
    norm = normalizacion(pares_tr)

    todos, historias = {}, []
    t_total = time.time()
    for semilla in args.semillas:
        for nombre in args.modelos:
            gamma = args.gamma if nombre == "PINN" else 0.0
            clave = f"{nombre}_s{semilla}"
            t0 = time.time()
            modelo, hist = entrenar(clave, pares_tr, pares_va, norm, gamma=gamma, dropout=args.dropout,
                                    max_epochs=args.epocas, semilla=semilla,
                                    colocacion=not args.sin_colocacion)
            t_ent = time.time() - t0
            todos[clave] = {"un_paso": un_paso(modelo, norm, pares_te),
                            "rollout": rollout(modelo, norm, te_v),
                            "epocas": len(hist), "segundos": t_ent}
            historias += [{"modelo": clave, **h} for h in hist]
            torch.save(modelo.state_dict(), os.path.join(carpeta, f"{clave.lower()}.pt"))
            print(f"[{clave}] {len(hist)} épocas en {t_ent:.0f} s\n")
    print(f"Tiempo total: {time.time() - t_total:.0f} s\n")

    imprimir_tabla("UN PASO (prueba): RMSE en rad/s", todos, "rmse_red", "rmse_persistencia")
    imprimir_tabla("\nUN PASO: MAE en rad/s", todos, "mae_red", "mae_persistencia")
    imprimir_tabla("\nUN PASO: R2 de omega[k+1]", todos, "r2_omega_red", "r2_omega_persistencia", "{:10.3f}")
    imprimir_tabla("\nUN PASO: R2 del incremento delta_omega", todos, "r2_delta_red", fmt="{:10.3f}")
    imprimir_tabla("\nUN PASO: skill score frente a la persistencia (1 = perfecto, 0 = igual, <0 = peor)",
                   todos, "skill_vs_persistencia", fmt="{:10.3f}")
    imprimir_tabla("\nRESIDUO DE NEWTON-EULER (rad/s^2)", todos, "rmse_residuo_fisico_red",
                   "rmse_residuo_fisico_datos_reales", fila_extra="datos reales")
    print("  (\"datos reales\" es el residuo de las etiquetas verdaderas: el piso alcanzable con esta física)")

    print("\nROLLOUT (prueba): RMSE en rad/s  [skill score frente a la persistencia]")
    for h in (20, 50, 100):
        print(f"  {h} pasos ({h / 100:.1f} s)")
        for nombre, res in todos.items():
            r = res["rollout"][h]
            print(f"    {nombre:12s}" + "".join(f"{x:9.4f}" for x in r["rmse_red"])
                  + "   [" + " ".join(f"{s:6.3f}" for s in r["skill_vs_persistencia"]) + "]")
        r = next(iter(todos.values()))["rollout"][h]
        print(f"    {'persistencia':12s}" + "".join(f"{x:9.4f}" for x in r["rmse_persistencia"]))

    with open(os.path.join(carpeta, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "dispositivo": str(dispositivo()), "resultados": todos},
                  f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(carpeta, "historia_entrenamiento.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(historias[0].keys()))
        w.writeheader()
        w.writerows(historias)
    torch.save({k: v for k, v in norm.items()}, os.path.join(carpeta, "normalizacion.pt"))
    print(f"\nResultados guardados en: {carpeta}")


if __name__ == "__main__":
    main()
