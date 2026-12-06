# Bitácora del proyecto

Registro de lo que se hizo en el proyecto, en orden. Cada entrada dice qué se hizo, cómo se
comprobó y qué queda pendiente.

---

## 2026-11-23 — Puesta en marcha y reconstrucción de `dron/`

### Situación inicial

- El proyecto llegó como `DARIO.zip` con `main.py`, `Datos/` (100 vuelos), `environment.yml`,
  `SistemaDinamicoDron.pyproj`, documentos (PDF, PPTX, figuras) y `resultados/`.
- **Faltaba la carpeta `dron/`** (los 6 archivos que lista el `.pyproj`). `main.py` fallaba con
  `ModuleNotFoundError: No module named 'dron'`.
- Los `resultados/` que venían en el zip son de una corrida corta (`--rapido`, 2 épocas).

### Reconstrucción de `dron/`

Se escribieron los módulos siguiendo la documentación del propio proyecto:

| Módulo | Fuente | Contenido |
|---|---|---|
| `datos.py` | README, `Datos/LEEME.md` | Particiones por vuelo (68/16/16), entrada `[roll, pitch, yaw, u_FL, u_FR, u_BL, u_BR]` con `u = (pwm − 1000)/1000` y `FL=pwm_3, FR=pwm_1, BL=pwm_2, BR=pwm_4`; salida `[p, q, r]` en k+1; se descartan pares con `en_suelo = 1` en k o k+1 |
| `fisica.py` | PDF, secciones 3.1–3.5 y 5.3 | Euler con giroscópico (`+Jm·Ω_neto·q/Jxx`, `−Jm·Ω_neto·p/Jyy`), `Ω_neto = Ω1 + Ω2 − Ω3 − Ω4`, cinemática ZYX, residuo con física promediada en [k, k+1] |
| `modelos.py` | PDF, sección 4.3; `resultados/*.pt` | 7→64→64→32→3, tanh, dropout tras las dos primeras tanh. Los índices de capas (`red.0/3/6/8`) coinciden con los pesos guardados |
| `entrenamiento.py` | PDF, secciones 4.4–4.6 y 5.2 | Adam lr 1e-3, lote 128, λ = 1e-5 (solo pesos), γ = 0.1, residuo normalizado por σ(dω/dt) de entrenamiento, early stopping con paciencia 15, máximo 200 épocas |
| `evaluacion.py` | PDF, sección 6.1 | One-step, persistencia, residuo físico (rad/s²); rollout con inicios cada 2 s sin suelo, RMSE en el último paso de cada horizonte (20/50/100) |

### Verificación

1. **Física contra el dataset** (valores del PDF, sección 3.8):

   | Comprobación | Esperado | Obtenido |
   |---|---|---|
   | Euler con giroscópico (100 vuelos) | 0.219 / 0.231 / 0.054 | 0.2185 / 0.2309 / 0.0537 |
   | Euler sin giroscópico | 1.65 / 1.79 / 0.054 | 1.6452 / 1.7917 / 0.0537 |
   | Diferencia finita vs. física promediada (prueba) | 0.24 / 0.25 / 0.045 | 0.2359 / 0.2458 / 0.0449 |

2. **Datos y evaluación contra `metricas.json` original**: persistencia one-step
   0.0734 / 0.0711 / 0.0134 y 324 inicios de rollout, idénticos.
3. **Pesos originales evaluados con el código nuevo**: `mlp.pt` y `pinn.pt` dan las mismas
   métricas one-step, de residuo y de rollout que el `metricas.json` original (hasta el cuarto
   decimal). Esto confirma que datos, normalización, física y evaluación son equivalentes a los
   originales.
4. El entrenamiento no se puede verificar número a número (depende de la semilla aleatoria),
   pero sigue los hiperparámetros documentados.

Los resultados originales se guardaron en `resultados_originales/` antes de volver a entrenar.

### Entorno

- GPU del equipo: **NVIDIA GeForce RTX 2060 SUPER**, 8 GB, driver 566.24.
- El entorno `single_cell` del equipo tiene PyTorch 2.1.1 con CUDA, pero está dañado (mezcla
  archivos de dos versiones y Adam falla al importar `torch._dynamo`). No se usó.
- El disco C: estaba lleno, así que el proyecto se movió a `F:\DARIO` y el entorno se creó en
  `F:\conda\envs\sistema-dinamico-dron` (Python 3.11, numpy, PyTorch con CUDA 12.6), solo con
  el canal `conda-forge`.

---

## 2026-11-23 — Primer entrenamiento completo en GPU

Ejecución de `python main.py` (máximo 200 épocas, early stopping con paciencia 15) en la
RTX 2060 SUPER con el entorno `sistema-dinamico-dron` (PyTorch 2.14.1+cu126). Salida completa
en `F:\DARIO\entrenamiento_log.txt`; métricas, historia y pesos en `resultados/`.

| Modelo | Épocas | Mejor `val_mse_norm` | Tiempo por época |
|---|---|---|---|
| MLP (γ = 0, dropout 0.1) | 74 (parada temprana) | 0.6079 | ~5.5 s |
| PINN (γ = 0.1, sin dropout) | 25 (parada temprana) | 0.6407 | ~9.5 s |

Tiempo total de entrenamiento: 671 s.

### Resultados en el conjunto de prueba (16 vuelos)

**One-step (RMSE, rad/s)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 0.4096 | 0.4249 | 0.2693 |
| PINN | 0.4188 | 0.4329 | 0.2742 |
| Persistencia | 0.0734 | 0.0711 | 0.0134 |

**Residuo físico (RMSE, rad/s²; menor = más consistente con Newton-Euler)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 40.99 | 42.65 | 26.97 |
| PINN | 41.91 | 43.45 | 27.45 |

**Rollout (RMSE en el último paso del horizonte, rad/s; 324 inicios)**

| Horizonte | Modelo | p | q | r |
|---|---|---|---|---|
| 20 pasos (0.2 s) | MLP | 0.3972 | 0.4468 | 0.3195 |
| | PINN | 0.4076 | 0.4345 | 0.3335 |
| | Persistencia | 0.7262 | 0.7191 | 0.2443 |
| 50 pasos (0.5 s) | MLP | 0.3567 | 0.4607 | 0.3049 |
| | PINN | 0.3691 | 0.4534 | 0.3143 |
| | Persistencia | 0.6839 | 0.7132 | 0.4410 |
| 100 pasos (1.0 s) | MLP | 0.4222 | 0.5183 | 0.2182 |
| | PINN | 0.4002 | 0.5390 | 0.2320 |
| | Persistencia | 0.7787 | 0.8000 | 0.3928 |

Modelo: 6851 parámetros (26.8 KB en float32), ~13 376 FLOPs por pasada.

### Lectura de los resultados

- **One-step:** ninguna red supera a la persistencia (error ~5–20 veces mayor). Es la
  limitación que ya anticipaba el README: la entrada no incluye la velocidad angular actual,
  y `omega_{k+1}` se parece mucho a `omega_k`.
- **Rollout:** en p y q ambas redes tienen menos error que la persistencia (~0.40 frente a
  ~0.72 rad/s), porque no se quedan congeladas en el valor inicial. En r la persistencia es
  mejor a 20 pasos.
- **MLP vs PINN:** quedan muy parecidas. La MLP es algo mejor en one-step y en la mayoría
  de los horizontes; la PINN gana en q a 20 y 50 pasos y en p a 100 pasos. Con γ = 0.1 la
  física no mejora el residuo físico (la PINN da incluso un residuo algo mayor), y la PINN
  paró antes (25 épocas), con peor validación.
- El residuo físico de ambas (~40 rad/s²) es muy superior al de los datos verdaderos
  (~0.24 rad/s²): un error de ~0.4 rad/s en `omega_{k+1}`, dividido por dt = 0.01 s, ya da
  ~40 rad/s². Mientras el error one-step no baje, el término físico no puede hacerse pequeño.

### Cambios de organización

- La carpeta del proyecto se renombró de `REDES NEURONALES SISTEMA DISNAMICO DRON` a
  `REDES NEURONALES SISTEMA DINAMICO DRON` (corrección ortográfica).
- Se creó [AVANCE.md](AVANCE.md) para seguir el documento IEEE punto por punto.

### Verificaciones adicionales del documento IEEE

- Tabla II, diferencia finita instantánea: 1.266 / 1.245 / 0.149, idéntica al documento.
- Ec. (8): los momentos calculados desde las rpm reproducen `tau_x/y/z` del dataset con error 0.
- Ec. (9)–(10): Ω_hover = 557.4 rad/s y u_hover = 0.609.
- Total de registros: 410 622, como dice el documento.
- Tabla II, Ω desde el PWM: con el régimen del ESC da 0.907 / 0.991 / 0.043 (el documento dice
  0.950 / 1.062 / 0.043; no se pudo reproducir exactamente). **Con el modelo de primer orden del
  motor (ec. 10) el error baja a 0.195 / 0.193 / 0.043**, al nivel de la Ω medida. Queda como
  hallazgo a revisar.

### Propuesta oficial

- La propuesta oficial es la **segunda entrega** de Darío Francisco Restrepo Gutiérrez:
  «Identificación del Modelo Dinámico de Actitud de un Cuadricóptero F450 Mediante Redes
  Neuronales MLP y PINN Híbridas para la Mejora del Control PID en Cascada» (Inteligencia
  Artificial 2026-2S).
- Se pasó a formato de artículo IEEE (dos columnas, resumen, términos índice, ecuaciones y tablas
  numeradas, 24 referencias) en `Propuesta_Proyecto_F450_Segunda_Entrega_IEEE.docx`, sin cambiar su
  contenido técnico. El resumen y los términos índice son nuevos (el original no los tenía). Se
  corrigieron detalles de forma: viñetas duplicadas, «calculated» → «calculado», símbolos φ, θ, ψ y
  subíndices.
- Se citaron en el texto las cuatro referencias que estaban en la lista sin cita (Ullah *et al.*,
  Mechali *et al.*, Wang *et al.* — vuelo acrobático — y Saviolo *et al.*) y la lista se renumeró
  por orden de primera aparición, como pide IEEE. Equivalencia (número anterior → nuevo):
  1→1, 2→2, 3→3, 23→4, 4→5, 5→6, 22→7, 6→8, 7→9, 8→10, 9→11, 10→12, 11→13, 12→14, 13→15,
  24→16, 14→17, 21→18, 15→19, 16→20, 17→21, 18→22, 19→23, 20→24.
- Se eliminaron `Modelado_Dinamico_PAE-X450_IEEE.pdf` (otra versión de la propuesta) y una primera
  conversión hecha por error a partir de otro documento. Ambos siguen en el historial de git.
- [AVANCE.md](AVANCE.md) ahora sigue los 5 objetivos específicos de la propuesta oficial e
  incluye las diferencias entre propuesta e implementación.

---

## 2026-11-23 — Batería de experimentos del objetivo 4 (34 entrenamientos)

- Scripts nuevos: `experimentos.py` (define y ejecuta los trabajos; se puede repartir en varios
  procesos con `--worker/--workers` y se reanuda si se corta) y `resumen_experimentos.py` (genera
  [EXPERIMENTOS.md](EXPERIMENTOS.md)). Resultados por trabajo en `resultados/experimentos/*.json`.
- Grupos: 10 de semillas (MLP y PINN × 5), 6 de γ (0.01 y 1.0 × 3 semillas) y 18 de eficiencia de
  datos (10, 25 y 50 % de los vuelos × MLP/PINN × 3 semillas). Robustez evaluada en todos: vuelos
  con/sin viento y ruido de 0.5° y 2° en los ángulos.
- Ejecución: 4 procesos en paralelo en la RTX 2060 SUPER, 16:13–17:05 aprox. (137 min de
  entrenamiento sumados).
- **Resultado:** con la entrada de la propuesta (ángulos + PWM), la PINN no supera a la MLP en
  precisión, eficiencia de datos ni robustez. La MLP es mejor por ~0.01 rad/s en one-step y la
  diferencia es consistente entre semillas. γ más pequeño es mejor.
- **Causa:** la red no recibe ω_k, así que no puede cumplir la ecuación de Newton-Euler
  (ω_{k+1} ≈ ω_k + Δt·f); el término físico pide algo inalcanzable. Detalle en EXPERIMENTOS.md,
  sección 5.

### Ideas para la siguiente iteración (no aplicadas)

- Añadir `p, q, r` en k a la entrada, o predecir el incremento `omega_{k+1} − omega_k`, como
  recomienda `Datos/LEEME.md`. Es el cambio con más impacto esperado.
- Barrer γ (por ejemplo 0.01, 0.1, 1) y la paciencia de la PINN.
- Repetir con varias semillas para saber qué diferencias MLP/PINN son significativas.

## 2026-12-02 — Auditoría del repositorio y documento de uso de IA

- Se revisó el repositorio: sin credenciales ni claves, sintaxis de todo el código Python válida, y la
  prueba en PC del código C exportado da 9.5e-7 rad/s de error máximo frente a PyTorch.
- Hallazgos: el README estaba desactualizado (no mencionaba `embebido/`, `articulo/`, la batería de
  experimentos ni los informes nuevos); `Datos/LEEME.md` cita archivos que no están en esta copia;
  el repositorio es privado y sin licencia; faltaba subir `embebido/`, `articulo/` y
  `docs/INFORME_ESP32S3.md`.
- Se añadió [USO_RESPONSABLE_IA.md](USO_RESPONSABLE_IA.md) y se actualizó el README.
- Pendiente sin cambios: medir en STM32H723, int8, pico de 1330 µs, revisar las 24 referencias de la
  propuesta.


## 2026-12-06 — Plataforma de vuelo: mantener posición (firmware 0.11)

Trabajo en el controlador de vuelo propio ([darestrepog/TDG](https://github.com/darestrepog/TDG)),
donde se desplegará la red. No cambia el modelo MLP/PINN ni los resultados de los objetivos 1 a 4.

- **Aplicación del PC:** gráficas en vivo en ventanas separadas (actitud, velocidad angular, altura
  y plano XY) y corrección de la escala de las unidades en las gráficas (ángulos en centésimas de
  grado y velocidades en décimas de grado por segundo).
- **Análisis de un vuelo de prueba:** el control de altura rebota al arrancar los motores. La causa
  es una perturbación del barómetro al subir las revoluciones; las correcciones previstas son
  rechazar saltos del barómetro, ignorarlo un instante al arrancar y proteger el sensor, y luego
  ajustar el PID de altura.
- **Mantener posición:** con alabeo, cabeceo y guiñada en neutro, el dron debe quedarse en el mismo
  punto aunque haya viento. Se implementó: GPS ATGM336H configurado a 10 Hz y 115200 baudios,
  estimador horizontal (filtro complementario con GPS y acelerómetro, compensa el retardo del GPS),
  lazo posición → velocidad → inclinación girado al cuerpo con la guiñada, modo en el enlace y
  casilla en la aplicación.
- **Simulación en PC** (`Tools/pruebas/test_posicion.c`, con el controlador real): a 7 m, sin viento
  y con GPS de poco ruido, se aleja como máximo 0.8 m; con viento de 5 m/s, 1.6 m; con una racha de
  4 m/s, 2.1 m. Con el error real del GPS (σ 1.5 m) quedan ~3 m sin viento y ~5 m con 3 m/s.
- **Límites:** el GPS solo da unos metros de precisión; el modo no actúa sin magnetómetro calibrado;
  las ganancias salen de la simulación y no de vuelo.
- **Pendiente:** compilar y grabar el firmware 0.11, verificar el GPS a 10 Hz en banco sin hélices,
  calibrar el magnetómetro, vuelo atado a baja altura, corregir el estimador de altura.
