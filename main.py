"""
Modelado dinámico de la actitud del cuadricóptero PAE-X450 (F450 en X)
con una MLP de caja negra y una PINN híbrida (propuesta de investigación).

Ejecutar desde Visual Studio (F5) o con:  python main.py
Opciones:  --epocas N   máximo de épocas (por defecto 200)
           --rapido     2 épocas, para comprobar que todo corre
"""
import argparse
import csv
import json
import os
import time

import torch

from dron.datos import CARPETA_DATOS, ROOT, leer_vuelos, pares_un_paso
from dron.entrenamiento import entrenar, normalizacion
from dron.evaluacion import rollout, un_paso
from dron.modelos import RedDinamica


def parsear_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--rapido", action="store_true")
    return ap.parse_args()


def main():
    args = parsear_args()
    if args.rapido:
        args.epocas = 2
    carpeta_res = os.path.join(ROOT, "resultados")
    os.makedirs(carpeta_res, exist_ok=True)

    print("=== Modelado dinámico PAE-X450: MLP (caja negra) vs PINN (híbrida) ===")
    print(f"Dataset: {CARPETA_DATOS}\n")

    # 1) Particiones por vuelo completo (68 / 16 / 16), como en vuelos.csv
    tr_v = leer_vuelos("entrenamiento")
    va_v = leer_vuelos("validacion")
    te_v = leer_vuelos("prueba")
    print(f"Vuelos -> entrenamiento: {len(tr_v)}, validación: {len(va_v)}, prueba: {len(te_v)}")

    pares_tr = pares_un_paso(tr_v)
    pares_va = pares_un_paso(va_v)
    pares_te = pares_un_paso(te_v)
    print(f"Pares un paso -> entrenamiento: {len(pares_tr['X'])}, "
          f"validación: {len(pares_va['X'])}, prueba: {len(pares_te['X'])}\n")

    # 2) Normalización con estadísticas de entrenamiento
    norm = normalizacion(pares_tr)

    # 3) Mismas condiciones para ambos modelos; solo cambia la física y el dropout
    t0 = time.time()
    mlp, hist_mlp = entrenar("MLP", pares_tr, pares_va, norm,
                             gamma=0.0, dropout=0.1, max_epochs=args.epocas)
    print()
    pinn, hist_pinn = entrenar("PINN", pares_tr, pares_va, norm,
                               gamma=0.1, dropout=0.0, max_epochs=args.epocas)
    print(f"\nTiempo total de entrenamiento: {time.time() - t0:.0f} s\n")

    # 4) Evaluación en prueba
    resultados = {}
    for nombre, modelo in [("MLP", mlp), ("PINN", pinn)]:
        paso = un_paso(modelo, norm, pares_te)
        roll = rollout(modelo, norm, te_v, horizontes=(20, 50, 100))
        resultados[nombre] = {"un_paso": paso, "rollout": roll}

    ejes = ["p", "q", "r"]
    print("ONE-STEP AHEAD (prueba), RMSE en rad/s")
    print(f"  {'modelo':12s}" + "".join(f"{e:>10s}" for e in ejes))
    for nombre in ["MLP", "PINN"]:
        v = resultados[nombre]["un_paso"]["rmse_red"]
        print(f"  {nombre:12s}" + "".join(f"{x:10.4f}" for x in v))
    v = resultados["MLP"]["un_paso"]["rmse_persistencia"]
    print(f"  {'persistencia':12s}" + "".join(f"{x:10.4f}" for x in v))

    print("\nRESIDUO FÍSICO (un paso, prueba), RMSE en rad/s^2  [menor = más consistente con Newton-Euler]")
    for nombre in ["MLP", "PINN"]:
        v = resultados[nombre]["un_paso"]["rmse_residuo_fisico"]
        print(f"  {nombre:12s}" + "".join(f"{x:10.4f}" for x in v))

    print("\nMULTI-STEP ROLLOUT (prueba), RMSE en rad/s")
    print(f"  inicios evaluados: {resultados['MLP']['rollout']['inicios']} (cada 2 s, sin contacto con el suelo)")
    for hz in (20, 50, 100):
        print(f"  horizonte {hz:3d} pasos ({hz / 100:.1f} s)")
        for nombre in ["MLP", "PINN"]:
            v = resultados[nombre]["rollout"][hz]["rmse_red"]
            print(f"    {nombre:12s}" + "".join(f"{x:10.4f}" for x in v))
        v = resultados["MLP"]["rollout"][hz]["rmse_persistencia"]
        print(f"    {'persistencia':12s}" + "".join(f"{x:10.4f}" for x in v))

    # 5) Viabilidad embebida (sección 4 de la propuesta): tamaño del modelo
    n_par = sum(p.numel() for p in RedDinamica().parameters())
    print(f"\nModelo: {n_par} parámetros -> {n_par * 4 / 1024:.1f} KB en float32, "
          f"~{2 * (7 * 64 + 64 * 64 + 64 * 32 + 32 * 3):,} FLOPs por pasada")

    # 6) Guardar resultados y pesos
    with open(os.path.join(carpeta_res, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(carpeta_res, "historia_entrenamiento.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "epoca", "loss_train", "val_mse_norm"])
        for nombre, h in [("MLP", hist_mlp), ("PINN", hist_pinn)]:
            for fila in h:
                w.writerow([nombre, fila["epoca"], fila["loss_train"], fila["val_mse_norm"]])
    torch.save(mlp.state_dict(), os.path.join(carpeta_res, "mlp.pt"))
    torch.save(pinn.state_dict(), os.path.join(carpeta_res, "pinn.pt"))
    print(f"\nResultados guardados en: {carpeta_res}")


if __name__ == "__main__":
    main()
