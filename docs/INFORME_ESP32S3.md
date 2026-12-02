# Informe de validación en ESP32-S3: MLP del modelo dinámico del F450

Fecha de las mediciones: 2026-12-02. Objetivo 5 de la propuesta (viabilidad en hardware embebido).

## 1. Configuración

| Elemento | Valor |
|---|---|
| Placa | ESP32-S3 (Arduino IDE, paquete esp32 de Espressif, *ESP32S3 Dev Module*) |
| CPU | 240 MHz |
| Modelo | MLP 7-64-64-32-3, tanh, float32, normalización plegada en los pesos |
| Código | `embebido/modelo_dron.c` generado por `exportar_c.py`, sin dependencias salvo `tanhf` |
| Sketch | `embebido/esp32s3/dron_mlp/dron_mlp.ino` (informe interno, sin serial durante la medición) |
| Casos de prueba | 200 del conjunto de prueba, con la salida de PyTorch (`casos_prueba.h`) |
| Muestras de tiempo | 1000 = 5 pasadas × 200 casos |
| Temporizador | `esp_timer_get_time()` (resolución de 1 µs) |

## 2. Tiempo de inferencia (solo `dron_predecir`, medido en la placa)

| Estadístico | Valor |
|---|---|
| Mínimo | 393 µs |
| Media | 402.15 µs |
| Mediana | 401 µs |
| p99 | 413 µs |
| Máximo | 1330 µs |
| Inferencias por segundo (con la media) | ≈ 2 487 |

Lectura frente a los objetivos de frecuencia de la propuesta (500–1000 Hz):

- A **500 Hz** el ciclo dura 2000 µs. La media ocupa el 20 % del ciclo y el peor caso medido, el 67 %.
- A **1000 Hz** el ciclo dura 1000 µs. La media ocupa el 40 % y el p99 el 41 %. **El máximo medido (1330 µs) supera el ciclo**; apareció una vez en 1000 muestras.

El tiempo de la propuesta (100–200 µs) era una estimación. La medición real es de unos 400 µs, del orden de dos a cuatro veces mayor.

## 3. Precisión frente a PyTorch (200 casos, 600 componentes)

| Métrica | Valor |
|---|---|
| Error máximo | 5.364e-07 rad/s |
| Error medio | 6.855e-08 rad/s |
| Componentes no finitas | 0 |
| Tolerancia de validación | 1e-3 rad/s |
| Resultado | **VALIDADO** |

La versión en C reproduce la salida de PyTorch dentro del redondeo de punto flotante.

## 4. Memoria

Medido en la compilación para Cortex-M7 (STM32H723). La misma fuente se usa en el ESP32-S3:

- Pesos en memoria de programa: 27.4 KB (6851 parámetros en float32).
- Código de la inferencia: 344 B.
- Activaciones en pila: 640 B.
- Tablas del informe en RAM: 4 KB (1000 muestras × 4 B).

## 5. Observaciones y pendientes

1. **Picos de tiempo.** El máximo de 1330 µs es el único valor por encima de 1000 µs. Causa no identificada. Posibles orígenes: tareas del sistema operativo de la placa (FreeRTOS, pila WiFi) o un fallo de caché en la primera pasada. Pendiente: correr varios informes con `INFORME_CADA_MS` y registrar la frecuencia de los picos.
2. **Aislar la inferencia.** Si los picos se repiten, ejecutar la inferencia en un núcleo dedicado con FreeRTOS, sin tareas de WiFi.
3. **Medición en el STM32H723.** Pendiente: correr `embebido/bench_stm32.c` en la placa del dron para comparar con el ESP32-S3.
4. **Versión int8.** No cuantizada ni medida.
5. **Limitación de la prueba.** Mide que la placa calcula lo mismo que PyTorch, no la precisión de la red frente a datos reales; esa está en `resultados/metricas.json`.

## 6. Reproducción

```
python embebido/exportar_c.py                  # regenera modelo_dron.c y casos_prueba.h
# Cargar embebido/esp32s3/dron_mlp/dron_mlp.ino en el ESP32-S3 y abrir el monitor serie a 115200
python embebido/esp32s3/validar_serial.py --puerto COM18   # validación de 200 casos desde el PC (incluye tiempo de USB)
```
