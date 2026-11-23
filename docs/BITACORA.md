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

### Pendiente

- Entrenamiento completo (200 épocas máx.) en GPU y registro de métricas.
