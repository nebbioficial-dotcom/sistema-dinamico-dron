"""
Validación en placa del ESP32-S3: envía los casos de prueba por el puerto serie al
sketch dron_mlp.ino y compara cada respuesta (p, q, r) con la salida de PyTorch.

Requiere: pip install pyserial
Uso (desde la raíz del repositorio, con la placa conectada y el sketch cargado):
    python embebido/esp32s3/validar_serial.py --puerto COM5          # Windows
    python embebido/esp32s3/validar_serial.py --puerto /dev/ttyACM0  # Linux

Opciones:
    --casos RUTA     CSV de casos (por defecto embebido/casos_prueba.csv)
    --tolerancia T   error máximo aceptado en rad/s (por defecto 1e-3)
    --limite N       usar solo los primeros N casos (para una prueba rápida)
"""
import argparse
import csv
import os
import re
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASOS_POR_DEFECTO = os.path.join(RAIZ, "embebido", "casos_prueba.csv")

PATRON_RESPUESTA = re.compile(
    r"p=(?P<p>[-+0-9.eE]+) q=(?P<q>[-+0-9.eE]+) r=(?P<r>[-+0-9.eE]+) rad/s\s+\((?P<us>\d+) us\)"
)


def leer_casos(ruta, limite=None):
    """Devuelve lista de (entradas[7], salidas_torch[3]) del CSV generado por exportar_c.py."""
    casos = []
    with open(ruta, encoding="utf-8") as f:
        lector = csv.DictReader(f)
        for fila in lector:
            x = [float(fila[c]) for c in ("roll", "pitch", "yaw", "u_FL", "u_FR", "u_BL", "u_BR")]
            y = [float(fila[c]) for c in ("p_torch", "q_torch", "r_torch")]
            casos.append((x, y))
            if limite and len(casos) >= limite:
                break
    return casos


def esperar_arranque(puerto, tiempo_max=6.0):
    """Lee lo que envía la placa durante unos segundos.

    Si la placa se reinicia al abrir el puerto, aparece el mensaje de formato y el
    script continúa. Si no se reinicia (lo normal con la placa ya en marcha), igual
    se puede validar: el sketch responde a cada línea que se le envía.
    """
    inicio = time.time()
    visto = False
    while time.time() - inicio < tiempo_max:
        linea = puerto.readline().decode("utf-8", errors="replace").strip()
        if linea:
            print("  placa:", linea)
        if linea.startswith("Formato:"):
            visto = True
            break
    if not visto:
        print("  (no llegó el mensaje de arranque; la placa ya estaba en marcha, se continúa)")
    # Vaciar lo que quede en el buffer antes de empezar.
    puerto.reset_input_buffer()
    return True


def main():
    import serial  # pyserial

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", required=True, help="puerto serie de la placa (COM5, /dev/ttyACM0, ...)")
    ap.add_argument("--baudios", type=int, default=115200)
    ap.add_argument("--casos", default=CASOS_POR_DEFECTO)
    ap.add_argument("--tolerancia", type=float, default=1e-3)
    ap.add_argument("--limite", type=int, default=None)
    args = ap.parse_args()

    casos = leer_casos(args.casos, args.limite)
    print(f"Casos a validar: {len(casos)}  (tolerancia {args.tolerancia:.1e} rad/s)")

    with serial.Serial(args.puerto, args.baudios, timeout=2) as puerto:
        # Al abrir el puerto el ESP32 suele reiniciarse; esperamos a que arranque.
        if not esperar_arranque(puerto):
            print("No se recibió el mensaje de arranque. Revisa el sketch y el puerto.")
            return 1

        errores = []
        tiempos = []
        fallos = 0
        for i, (x, y_ref) in enumerate(casos, start=1):
            linea = " ".join(f"{v:.9e}" for v in x) + "\n"
            puerto.write(linea.encode("ascii"))
            respuesta = puerto.readline().decode("utf-8", errors="replace").strip()
            m = PATRON_RESPUESTA.search(respuesta)
            if not m:
                fallos += 1
                print(f"  caso {i}: respuesta no válida: {respuesta!r}")
                continue
            y_placa = [float(m["p"]), float(m["q"]), float(m["r"])]
            tiempos.append(int(m["us"]))
            errores.append(max(abs(a - b) for a, b in zip(y_placa, y_ref)))

        if not errores:
            print("Ninguna respuesta válida.")
            return 1

        maximo = max(errores)
        media = sum(errores) / len(errores)
        t_medio = sum(tiempos) / len(tiempos)
        print()
        print(f"Casos respondidos:       {len(errores)} de {len(casos)} (respuestas inválidas: {fallos})")
        print(f"Error máximo vs PyTorch: {maximo:.3e} rad/s")
        print(f"Error medio vs PyTorch:  {media:.3e} rad/s")
        print(f"Tiempo por inferencia (medido en placa, incluye la llamada): "
              f"media {t_medio:.0f} us, máx {max(tiempos)} us")
        ok = fallos == 0 and maximo < args.tolerancia
        print("RESULTADO:", "VALIDADO" if ok else "NO VALIDADO")
        return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
