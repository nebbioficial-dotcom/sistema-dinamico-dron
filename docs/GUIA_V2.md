# Guía de la versión 2: entrada con ω_k y objetivo Δω

Rama: `v2-entrada-omega-delta` · Fecha: 3 de diciembre de 2026 · **Estado: lista para entrenar, todavía sin entrenar.**

La versión 1 (`main.py`, `dron/`, `resultados/`, el artículo) **no se modifica**. La versión 2 vive en archivos nuevos y guarda todo en `resultados_v2/`, así que las dos se pueden comparar.

## 1. Por qué se hace

Con la entrada de la propuesta (ángulos + PWM → ω_{k+1}), los R² a un paso son bajos (MLP 0,285 / 0,189 / 0,108) y ninguna red supera a la persistencia. La causa es que la red no ve ω_k, que es el estado que debe predecir. Toda la bibliografía revisada da a la red la velocidad angular actual o su historial y aprende el cambio de estado (Bansal et al., 2016; Bauersfeld et al., 2021; Saviolo et al., 2022; Rao et al., 2024; Busetto et al., 2025). El análisis completo está en los documentos de revisión del proyecto (`revision_R2.md` y `estado_del_arte_entradas_metricas.md`).

## 2. Qué cambia

| Aspecto | Versión 1 | Versión 2 |
|---|---|---|
| Entrada | 7: φ, θ, ψ, 4 PWM | **11: φ, θ, sin ψ, cos ψ, p, q, r, 4 PWM** |
| Salida de la red | ω_{k+1} | **Δω = ω_{k+1} − ω_k** (se reconstruye ω̂_{k+1} = ω_k + Δω̂) |
| Arquitectura | 7-64-64-32-3, tanh | 11-64-64-32-3, tanh (7 107 parámetros, 27,8 KB) |
| Física de la PINN | Momentos y rpm **del simulador** | Momentos y rpm **estimados desde el PWM** (modelo de motor de primer orden) |
| Dónde se aplica la física | Solo en los pares con etiqueta | En los pares **y en puntos de colocación sin etiqueta** (ω_k y actitud perturbados) |
| Dropout | MLP 0,1 y PINN 0 | 0 en las dos (para que solo cambie la física) |
| Métricas | RMSE, persistencia | RMSE, MAE, R² de ω_{k+1}, **R² de Δω**, **skill score frente a la persistencia**, residuo físico |
| Rollout | Realimenta solo la actitud | Realimenta **actitud y ω** predichas |

### 2.1 La física, ahora desde el PWM

`dron_v2/fisica.py` implementa tres pasos:

1. **Motor de primer orden** (parámetros de `Datos/metadatos.json`): T_m dΩ/dt = (C_R·acelerador + ω_b) − Ω, con zona muerta del ESC por debajo de 0,05. Frente a las rpm del simulador, el error RMS es de unos 0,6 rad/s, para velocidades típicas de unos 560 rad/s.
2. **Momentos**: T_i = C_T Ω_i², Q_i = C_M Ω_i², con la geometría PX4 Quad X. Con las rpm reales reproduce los momentos del simulador con un error de 10⁻⁶ N·m.
3. **Residuo de Newton-Euler** con el término giroscópico: r = Δω̂/Δt − f_NE(ω_k + Δω̂/2, τ̄, Ω̄).

Con las etiquetas reales, este residuo es de 0,37 / 0,36 / 0,06 rad/s², frente a una escala de Δω/Δt de 7,3 / 7,1 / 1,3 rad/s². La física explica más del 95 % de la señal, así que sirve como restricción. El resto es amortiguamiento aerodinámico, que no se modela.

**Por qué esto corrige el problema de la versión 1:** antes, la física usaba magnitudes que la red no veía, y el término resultaba igual al MSE dividido por Δt (correlación 0,9999). Ahora la red ve ω_k, y en los puntos de colocación la física le dice cómo debe cambiar Δω cuando cambia ω_k (acoplamientos de Euler y giroscópicos). Esa información no la contiene el MSE. Además, en un dron real todo se calcula con el PWM, que siempre se conoce.

### 2.2 Métricas nuevas

- **R² de ω_{k+1}**: comparable con el *fit* de los trabajos NARX. Está inflado por ω_k, porque la persistencia sola ya da unos 0,98.
- **R² de Δω** y **skill score** SS = 1 − MSE_red/MSE_persistencia: dicen cuánto del *cambio* explica la red. Valen casi lo mismo, porque la persistencia predice Δω = 0. SS > 0 significa que la red supera a la persistencia (criterio de Busetto et al., 2025). **Esta es la métrica para comparar MLP y PINN.**

## 3. Archivos nuevos

```
main_v2.py                   punto de entrada de la versión 2
dron_v2/datos.py             pares de 11 entradas -> Δω, rotores estimados desde el PWM
dron_v2/fisica.py            motor de primer orden, momentos y residuo de Newton-Euler
dron_v2/entrenamiento.py     MLP y PINN con puntos de colocación
dron_v2/evaluacion.py        un paso (RMSE, MAE, R², skill) y rollout realimentando ω
entrenar_v2.bat              plan completo de entrenamiento para Windows
SistemaDinamicoDron_v2.pyproj proyecto de Visual Studio que arranca main_v2.py
docs/GUIA_V2.md              esta guía
```

Se reutilizan sin cambios `dron/datos.py` (lectura y partición 68/16/16), `dron/modelos.py` (la misma red con 11 entradas) y `dron/fisica.py` (Newton-Euler y cinemática).

## 4. Cómo entrenar en tu PC

El entorno conda es el mismo de la versión 1 (`sistema-dinamico-dron`, Python 3.11 + PyTorch). La versión 1 se entrenó en una RTX 2060 SUPER, y el código detecta CUDA automáticamente.

### 4.1 Traer la rama

En Anaconda Prompt, dentro de la carpeta del repositorio:

```bash
git fetch origin
git checkout v2-entrada-omega-delta
conda activate sistema-dinamico-dron
```

Si el entorno no existe todavía: `conda env create -f environment.yml`.

**Comprobar que PyTorch ve la GPU:**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Si sale `False`, el entorno tiene PyTorch solo para CPU. Se puede reinstalar con CUDA con `pip install torch --index-url https://download.pytorch.org/whl/cu121`. También funciona en CPU, solo que más lento.

### 4.2 Verificar (no entrena)

```bash
python main_v2.py --verificar
```

Debe mostrar la GPU, 270 573 / 68 655 / 64 897 pares y el residuo físico con datos reales (≈ 0,37 / 0,36 / 0,06 rad/s²).

### 4.3 Prueba de humo (2 épocas, menos de un minuto)

```bash
python main_v2.py --rapido
```

Solo comprueba que todo corre de principio a fin. Sus números **no** valen como resultado.

### 4.4 Entrenamiento

Hay dos opciones:

- **Un solo entrenamiento** de MLP + PINN con la semilla 0: `python main_v2.py`
- **El plan completo**: `entrenar_v2.bat`

| Paso | Comando (dentro del .bat) | Qué responde | Entrenamientos |
|---|---|---|---|
| 1 | `--semillas 0 1 2 3 4 --salida principal` | MLP vs PINN con la nueva formulación | 10 |
| 2 | `--modelos PINN --gamma 0.01` y `--gamma 1.0` | Sensibilidad al peso de la física | 6 |
| 3 | `--modelos PINN --sin-colocacion` | Cuánto aportan los puntos de colocación | 3 |
| 4 | `--fraccion 0.1` | ¿La física ayuda con pocos datos? (hipótesis de Gu et al.) | 6 |

**Tiempo estimado en la RTX 2060 SUPER**, a partir de los registros de la versión 1 (unos 6 s por época la MLP; la PINN con colocación hace dos pasadas, unos 12–15 s por época): entre 5 y 15 minutos por modelo según dónde corte el early stopping. El plan completo (25 entrenamientos) debería tomar entre 3 y 5 horas. Es una estimación: el tiempo real aparece en la consola en cada época.

En Visual Studio, abre `SistemaDinamicoDron_v2.pyproj` (arranca `main_v2.py`) y pon los argumentos en *Project → Properties → Debug → Script arguments*.

### 4.5 Qué se guarda

Cada ejecución crea `resultados_v2/<nombre>/` con:

- `metricas.json`: un paso y rollout por modelo y semilla, épocas y tiempo;
- `historia_entrenamiento.csv`: pérdida total, de datos y física, y validación por época;
- `mlp_s0.pt`, `pinn_s0.pt`, …: pesos de cada modelo;
- `normalizacion.pt`: medias y desviaciones de entrenamiento, necesarias para exportar a C.

## 5. Qué esperar y cómo leerlo

- **Un paso.** La prueba preliminar con sklearn (`revision_R2.md`) dio un R² de Δω de 0,86 / 0,86 / 0,92 para la MLP, o sea, un skill score de esa magnitud. La prueba de humo de 2 épocas ya supera a la persistencia en los tres ejes. Se espera que las dos redes queden muy por encima de la versión 1.
- **PINN frente a MLP.** Ahora la comparación es justa (mismo dropout) y la física aporta información nueva gracias a la colocación. Lo más probable es que la diferencia aparezca sobre todo en el **paso 4** (pocos datos) y en el **rollout**, que es lo que reportan Gu et al. (2024) y Busetto et al. (2025). Si con todos los datos empatan, es un resultado válido y coherente con la literatura.
- **Rollout.** Ahora la red realimenta su propia ω, así que el error se acumula y puede crecer más que en la versión 1. En la prueba de humo (2 épocas) el rollout de 0,5–1 s diverge en p y q. Hay que ver si con el entrenamiento completo se estabiliza. **Si sigue divergiendo**, el siguiente paso es entrenar con pérdida multipaso (desenrollar 5–10 pasos en el entrenamiento), que es lo que recomiendan Rao et al. (2024). No está implementado todavía.
- **Embebido.** La red pasa de 7 a 11 entradas (7 107 parámetros, unas 7 700 FLOPs). El costo en el STM32/ESP32 cambia muy poco, pero `embebido/exportar_c.py` habrá que adaptarlo a 11 entradas cuando se elija el modelo.

## 6. Pendiente después del entrenamiento

1. Comparar `resultados_v2/principal/metricas.json` con `resultados/metricas.json` y actualizar el artículo (tabla de R²/skill, sección de métodos con la nueva entrada).
2. Si el rollout diverge, implementar la pérdida multipaso.
3. Adaptar `embebido/exportar_c.py` y los casos de prueba al modelo de 11 entradas.
