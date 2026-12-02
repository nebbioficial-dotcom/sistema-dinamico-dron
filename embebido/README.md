# Despliegue embebido de la MLP (objetivo 5)

Exporta la MLP entrenada (`resultados/mlp.pt`) a C puro y mide lo que se puede medir sin placa.

## Archivos

| Archivo | Qué es |
|---|---|
| `exportar_c.py` | Genera el código C y los casos de prueba desde `resultados/mlp.pt` |
| `modelo_dron.h`, `modelo_dron.c` | Inferencia float32. `dron_predecir(x, y)` recibe `[roll, pitch, yaw, u_FL, u_FR, u_BL, u_BR]` y devuelve `[p, q, r]` en rad/s |
| `casos_prueba.csv` | 200 entradas del conjunto de prueba con la salida de PyTorch |
| `prueba_host.c` | Compara la versión en C con PyTorch |
| `bench_stm32.c` | Mide el tiempo de inferencia en el STM32H723 con el contador DWT (hay que ejecutarlo en la placa) |

## Reproducir

Desde la raíz del repositorio:

```bash
python embebido/exportar_c.py
cd embebido && gcc -O2 -o /tmp/prueba_host prueba_host.c modelo_dron.c -lm && /tmp/prueba_host casos_prueba.csv
```

Para compilar en ARM Cortex-M7 con FPU de precisión simple (STM32H7):

```bash
arm-none-eabi-gcc -mcpu=cortex-m7 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os -c modelo_dron.c
```

## Resultados ya obtenidos

- Error frente a PyTorch: 9.5e-7 rad/s máximo (200 casos de prueba).
- Pesos en Flash: 27.4 KB. Código: 344 B. Activaciones en pila: 640 B.
- Único símbolo externo: `tanhf`.

## Pendiente

- Tiempo de inferencia en la placa: ejecutar `bench_stm32.c` en el STM32H723 y anotar reloj y optimización.
- ESP32-S3: sketch de Arduino listo en `esp32s3/dron_mlp/` (ver su README). Falta cargarlo en la placa y anotar el tiempo de inferencia que muestra el monitor serie.
- Versión int8.
