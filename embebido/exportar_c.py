"""
Exporta la MLP entrenada (resultados/mlp.pt) a C puro para microcontroladores.

Qué genera (en esta misma carpeta):
    modelo_dron.h, modelo_dron.c   inferencia float32, sin dependencias ni malloc
    casos_prueba.csv               entradas crudas del conjunto de prueba y la salida
                                   de PyTorch, para validar la versión en C

Normalización plegada: las estadísticas de entrenamiento (mu_X, sd_X, mu_Y, sd_Y)
se absorben en los pesos de la primera y la última capa. Así el firmware recibe
los ángulos (rad) y los PWM normalizados (pwm-1000)/1000 tal como salen del sensor,
y devuelve p, q, r en rad/s, sin pasos extra.

Uso (desde la raíz del repositorio):
    python embebido/exportar_c.py
"""
import os
import sys

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from dron.datos import leer_vuelos, pares_un_paso          # noqa: E402
from dron.entrenamiento import normalizacion                # noqa: E402
from dron.modelos import RedDinamica                        # noqa: E402

CARPETA = os.path.dirname(os.path.abspath(__file__))
N_CASOS = 200


def plegar(sd, norm):
    """Devuelve pesos y sesgos de las 4 capas con la normalización absorbida (float64)."""
    W = [sd[f"red.{i}.weight"].double().numpy() for i in (0, 3, 6, 8)]
    b = [sd[f"red.{i}.bias"].double().numpy() for i in (0, 3, 6, 8)]
    mu_X = norm["mu_X"].double().numpy()
    sd_X = norm["sd_X"].double().numpy()
    mu_Y = norm["mu_Y"].double().numpy()
    sd_Y = norm["sd_Y"].double().numpy()

    # z = (x - mu_X)/sd_X  ->  W1' = W1 / sd_X,  b1' = b1 - W1 @ (mu_X / sd_X)
    W[0] = W[0] / sd_X[None, :]
    b[0] = b[0] - W[0] @ mu_X
    # y = out * sd_Y + mu_Y  ->  W4' = sd_Y[:,None] * W4,  b4' = sd_Y*b4 + mu_Y
    W[3] = sd_Y[:, None] * W[3]
    b[3] = sd_Y * b[3] + mu_Y
    return W, b


def formato_c(valores, nombre, tipo="float"):
    flat = np.asarray(valores, dtype=np.float32).ravel()
    lineas = []
    for i in range(0, len(flat), 6):
        trozo = ", ".join(f"{v:+.9e}f" for v in flat[i:i + 6])
        lineas.append("    " + trozo + ",")
    return f"static const {tipo} {nombre}[{len(flat)}] = {{\n" + "\n".join(lineas) + "\n};\n"


def main():
    sd = torch.load(os.path.join(RAIZ, "resultados", "mlp.pt"), weights_only=True)
    pares_tr = pares_un_paso(leer_vuelos("entrenamiento"))
    norm = normalizacion(pares_tr)
    W, b = plegar(sd, norm)

    modelo = RedDinamica()
    modelo.load_state_dict(sd)
    modelo.eval()

    # ---- cabecera ----
    with open(os.path.join(CARPETA, "modelo_dron.h"), "w", encoding="utf-8") as f:
        f.write(
            "/* Generado por embebido/exportar_c.py. No editar a mano.\n"
            " * MLP 7-64-64-32-3, tanh, float32. Entrada cruda, salida en rad/s. */\n"
            "#ifndef MODELO_DRON_H\n#define MODELO_DRON_H\n\n"
            "#define DRON_N_ENTRADAS 7\n#define DRON_N_SALIDAS 3\n\n"
            "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
            "/* x: [roll, pitch, yaw] en rad; [u_FL, u_FR, u_BL, u_BR] = (pwm-1000)/1000.\n"
            " * y: [p, q, r] predichas en k+1, rad/s. */\n"
            "void dron_predecir(const float x[DRON_N_ENTRADAS], float y[DRON_N_SALIDAS]);\n\n"
            "#ifdef __cplusplus\n}\n#endif\n\n"
            "#endif\n"
        )

    # ---- implementación ----
    with open(os.path.join(CARPETA, "modelo_dron.c"), "w", encoding="utf-8") as f:
        f.write('/* Generado por embebido/exportar_c.py. No editar a mano. */\n')
        f.write('#include "modelo_dron.h"\n\n/* tanhf de la libm (newlib en STM32, -lm en el host). */\n'
                'float tanhf(float x);\n\n')
        f.write(formato_c(W[0], "W1"))
        f.write(formato_c(b[0], "B1"))
        f.write(formato_c(W[1], "W2"))
        f.write(formato_c(b[1], "B2"))
        f.write(formato_c(W[2], "W3"))
        f.write(formato_c(b[2], "B3"))
        f.write(formato_c(W[3], "W4"))
        f.write(formato_c(b[3], "B4"))
        f.write(
            "\n/* y = W4*tanh(W3*tanh(W2*tanh(W1*x+B1)+B2)+B3)+B4 (W de cada capa, fila-mayor). */\n"
            "static void capa(const float *W, const float *B, int n_in, int n_out,\n"
            "                 const float *in, float *out, int con_tanh) {\n"
            "    for (int i = 0; i < n_out; i++) {\n"
            "        float s = B[i];\n"
            "        for (int j = 0; j < n_in; j++) s += W[i * n_in + j] * in[j];\n"
            "        out[i] = con_tanh ? tanhf(s) : s;\n"
            "    }\n}\n\n"
            "void dron_predecir(const float x[DRON_N_ENTRADAS], float y[DRON_N_SALIDAS]) {\n"
            "    float h1[64], h2[64], h3[32];\n"
            "    capa(W1, B1, 7, 64, x, h1, 1);\n"
            "    capa(W2, B2, 64, 64, h1, h2, 1);\n"
            "    capa(W3, B3, 64, 32, h2, h3, 1);\n"
            "    capa(W4, B4, 32, 3, h3, y, 0);\n"
            "}\n"
        )

    # ---- casos de prueba (prueba real, entradas crudas) ----
    pares_te = pares_un_paso(leer_vuelos("prueba"))
    n = min(N_CASOS, len(pares_te["X"]))
    idx = np.linspace(0, len(pares_te["X"]) - 1, n).astype(int)
    X = pares_te["X"][idx].double()
    with torch.no_grad():
        z = (X - norm["mu_X"].double()) / norm["sd_X"].double()
        Y_torch = modelo.double()(z) * norm["sd_Y"].double() + norm["mu_Y"].double()
    with open(os.path.join(CARPETA, "casos_prueba.csv"), "w", encoding="utf-8") as f:
        f.write("roll,pitch,yaw,u_FL,u_FR,u_BL,u_BR,p_torch,q_torch,r_torch\n")
        for x, y in zip(X.numpy(), Y_torch.numpy()):
            f.write(",".join(f"{v:.9e}" for v in list(x) + list(y)) + "\n")

    # ---- casos de prueba embebidos en el sketch del ESP32-S3 ----
    carpeta_esp = os.path.join(CARPETA, "esp32s3", "dron_mlp")
    os.makedirs(carpeta_esp, exist_ok=True)
    with open(os.path.join(carpeta_esp, "casos_prueba.h"), "w", encoding="utf-8") as f:
        f.write("/* Generado por embebido/exportar_c.py. No editar a mano.\n"
                " * Casos de prueba del conjunto de prueba y salida de PyTorch. */\n"
                "#ifndef CASOS_PRUEBA_H\n#define CASOS_PRUEBA_H\n\n"
                f"#define N_CASOS {n}\n\n")
        f.write(formato_c(X.numpy().ravel(), "CASOS_X", "float").replace(
            f"[{n * 7}]", f"[N_CASOS * 7]"))
        f.write(formato_c(Y_torch.numpy().ravel(), "CASOS_Y", "float").replace(
            f"[{n * 3}]", f"[N_CASOS * 3]"))
        f.write("\n#endif\n")

    print(f"Exportado a {CARPETA}: {sum(w.size for w in W) + sum(v.size for v in b)} "
          f"parámetros plegados, {n} casos de prueba.")


if __name__ == "__main__":
    main()
