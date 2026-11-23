# Avance del proyecto frente a la propuesta

Seguimiento de la propuesta **«Identificación del Modelo Dinámico de Actitud de un Cuadricóptero
F450 Mediante Redes Neuronales MLP y PINN Híbridas para la Mejora del Control PID en Cascada»**
(Darío Francisco Restrepo Gutiérrez, Inteligencia Artificial 2026-2S, segunda entrega), en formato
IEEE: `Propuesta_Proyecto_F450_Segunda_Entrega_IEEE.docx`.

Última actualización: 2026-11-23. Detalle de cada paso en [BITACORA.md](BITACORA.md).

Leyenda: ✅ hecho y verificado · 🟡 hecho con diferencias o parcial · ⬜ pendiente

## Resumen por objetivo específico

| # | Objetivo específico | Estado |
|---|---|---|
| 1 | Caracterizar y estructurar el conjunto de datos (410 622 registros, 100 vuelos, 100 Hz) | ✅ |
| 2 | Diseñar e implementar el Modelo 1 (MLP de caja negra) | ✅ |
| 3 | Diseñar e implementar el Modelo 2 (PINN híbrida con residuo de Newton-Euler) | ✅ (con término giroscópico, ver diferencias) |
| 4 | Evaluar y comparar con one-step y rollout a 20, 50 y 100 pasos (RMSE) | ✅ 34 entrenamientos: semillas, γ, eficiencia de datos y robustez ([EXPERIMENTOS.md](EXPERIMENTOS.md)) |
| 5 | Viabilidad en STM32H723VGT6 y ESP32-S3 a 500–1000 Hz | ⬜ solo el cálculo de tamaño y operaciones |

---

## Objetivo 1 — Conjunto de datos (Sec. III-A)

| | Punto | Estado y evidencia |
|---|---|---|
| ✅ | 410 622 registros en 100 vuelos simulados | Conteo de `Datos/vuelos.csv`: 410 622 |
| ✅ | Frecuencia de muestreo ≈ 100 Hz (la propuesta pide confirmarla con la estampa temporal) | **Confirmada**: el paso de `t` es exactamente 0.01 s; `metadatos.json` dice `tasa_hz = 100` |
| ✅ | ~56 variables | 57 columnas: `t` más 56 variables |
| ✅ | PWM de los 4 motores normalizados a [0, 1] | `u = (pwm − 1000)/1000`, con `FL=pwm_3, FR=pwm_1, BL=pwm_2, BR=pwm_4` |
| 🟡 | p, q, r «medidas por el giroscopio de la IMU» | Se usan las **velocidades verdaderas** del simulador (`p, q, r`). El giroscopio con ruido está en `gyro_x/y/z`, pero no se usa todavía |
| 🟡 | Ángulos «derivados del filtro de Madgwick» | Se usan los **ángulos verdaderos** (`roll, pitch, yaw`). El dataset no trae ángulos de Madgwick |

## Objetivos 2 y 3 — Arquitecturas (Sec. III-B, Tabla I)

| | Punto | Estado y evidencia |
|---|---|---|
| ✅ | Entrada X_k de 7 valores, ec. (1); salida Y_k = [p, q, r], ec. (2) | `dron/datos.py`; la salida es ω en k+1 |
| ✅ | Estructura 7 → 64 → 64 → 32 → 3, tanh y salida lineal | `dron/modelos.py`; 6851 parámetros |
| ✅ | MLP con pérdida MSE, ec. (3), dropout y weight decay | Dropout 0.1, λ = 1e-5 |
| ✅ | PINN con L_PINN = L_data + γ L_physics + λ L_reg, ec. (4) | γ = 0.1, λ = 1e-5, sin dropout |
| 🟡 | Física de las ec. (5)–(7) | Implementada **con el término giroscópico de los rotores**, que la propuesta no incluye. Con los datos, sin ese término el error es 1.65 / 1.79 rad/s² y con él, 0.22 / 0.23 rad/s² |
| ✅ | Restricción explícita de I_xx, I_yy, I_zz (Tabla I) | Inercias nominales de `metadatos.json` en `dron/fisica.py` |

## Objetivo 4 — Entrenamiento y evaluación (Sec. III-C)

| | Punto | Estado y evidencia |
|---|---|---|
| ✅ | División por vuelos completos 68 / 16 / 16 | Pares: 270 573 / 68 655 / 64 897 (la propuesta estima ~279 200 / ~65 700 / ~65 700 registros) |
| ✅ | Mismas condiciones: Adam, lote 128, parada temprana | MLP paró en la época 74 y PINN en la 25 |
| ✅ | (1) Evaluación one-step ahead | `resultados/metricas.json` |
| ✅ | (2) Rollout a 20 / 50 / 100 pasos (0.2 / 0.5 / 1.0 s) | 324 inicios en los 16 vuelos de prueba |
| ✅ | RMSE por velocidad angular, ec. (8) | Por componente p, q, r |
| ✅ | **Pregunta de investigación**, parte de **precisión** (5 semillas) | **No**: la MLP es mejor por ~0.01 rad/s en one-step (≈ 8 desviaciones estándar) y empata o gana en rollout. Ninguna supera a la persistencia a un paso |
| ✅ | Peso de la física γ (0.01, 0.1, 1) | Cuanto menor γ, mejor; γ = 0.01 casi iguala a la MLP |
| ✅ | Parte de **eficiencia de datos** (10, 25, 50, 100 % de los vuelos) | **No**: la PINN es peor en todas las fracciones; la hipótesis de la Tabla I no se confirma con esta entrada |
| 🟡 | Parte de **robustez** | Viento: ambas se degradan igual (rollout 100: 0.28 → 0.60). Ruido en ángulos: ninguna se ve afectada. **Carga útil: no evaluable** (no hay vuelos de prueba con carga) |
| ✅ | Causa identificada | Sin ω_k en la entrada, la física de Newton-Euler no es alcanzable por la red; el término físico solo estorba. Ver [EXPERIMENTOS.md](EXPERIMENTOS.md), sección 5 |

## Objetivo 5 — Hardware embebido (Sec. IV, Tabla II)

| | Punto | Estado y evidencia |
|---|---|---|
| 🟡 | Tamaño del modelo en Flash, float32 e int8 | float32: 6851 × 4 B = **26.8 KB** (< 40 KB de la propuesta). int8: ~6.7 KB estimado, sin probar |
| 🟡 | Operaciones por pasada | 6 688 multiplicaciones-suma ≈ **13 376 FLOPs** si se cuentan 2 por multiplicación-suma (la propuesta dice ~7000, que corresponde a contar 1) |
| ⬜ | RAM de activaciones | Estimado: 64 + 64 + 32 + 3 valores ≈ 0.7 KB en float32. Sin medir |
| ⬜ | Tiempo de inferencia en STM32H723 (15–30 μs) y ESP32-S3 (100–200 μs) | Sin medir: faltan exportación del modelo y firmware de prueba |
| ⬜ | Elegir la arquitectura final (MLP o PINN) | Depende del objetivo 4 con varias semillas y del objetivo 5 |

---

## Diferencias entre la propuesta y la implementación

Son puntos que conviene **ajustar en el texto de la propuesta** o justificar en el informe:

1. **Física, ec. (5)–(7):** falta el término giroscópico `± J_m Ω_neto (q o p) / I`. La implementación
   lo incluye porque, con los datos, reduce el error de 1.65 a 0.22 rad/s² en p.
2. **Residuo:** la implementación compara la diferencia finita con la física **promediada** en
   [k, k+1], y no con la física instantánea. Si no, queda un error mínimo de ~1.2 rad/s² incluso con
   datos perfectos.
3. **Sensores:** la propuesta toma el filtro de Madgwick como «fuente primaria de verdad» para los
   ángulos y habla de p, q, r medidos por la IMU, pero se usan los valores verdaderos del simulador.
   El dataset no trae ángulos de Madgwick.
4. **Datos reales vs. simulados:** la pregunta de investigación y el objetivo general hablan de
   «datos reales / experimentales de vuelo», pero los 100 vuelos son simulados (QuadSIM-PRIMBIO).
5. **FLOPs:** «~7000 FLOPs» equivale a ~6 690 multiplicaciones-suma (≈ 13 376 FLOPs contando 2).
6. **Salida:** la propuesta escribe Y_k = [p_k, q_k, r_k]; la red predice ω en **k+1**.
7. ~~Referencias [21]–[24] sin citar en el texto~~ → **resuelto**: ahora se citan y la lista se
   renumeró por orden de aparición (estilo IEEE).

## Siguientes pasos

| | Tarea | Para qué objetivo |
|---|---|---|
| ✅ | Repetir MLP y PINN con varias semillas | Hecho: 5 semillas |
| ✅ | Barrer γ (0.01, 0.1, 1) | Hecho |
| ✅ | Eficiencia de datos (10, 25, 50 y 100 %) | Hecho |
| 🟡 | Robustez (viento, ruido; carga no evaluable en prueba) | Hecho salvo carga |
| ⬜ | **Variante con p, q, r en k a la entrada** (10 variables), o prediciendo el incremento | Siguiente paso con más impacto: hace alcanzable la física de la PINN |
| ⬜ | Variante con `gyro_x/y/z` (con ruido) en lugar de la verdad | 1 y 4: acercarse a lo que dice la propuesta |
| ⬜ | Revisar el hallazgo de Ω estimada desde el PWM con el motor de primer orden (error 0.195 / 0.193 rad/s²) | 3 y 5: permitiría la física a bordo sin sensor de rpm |
| ⬜ | Exportar a C (STM32Cube.AI / ESP-DL / TFLite Micro) y medir tiempo y memoria | 5 |
| ⬜ | Ajustar el texto de la propuesta según las diferencias anteriores | Documento |
| ⬜ | Añadir resultados al documento cuando la comparación esté completa | Documento |
