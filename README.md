# Modelado dinámico de la actitud del PAE-X450: MLP vs PINN

Implementación de la propuesta *«Modelado Dinámico de la Actitud de un Cuadricóptero F450 Mediante Redes Neuronales Cajas Negras e Informadas por la Física (PINN)»*.

- **MLP (caja negra):** 7 → 64 → 64 → 32 → 3, tanh, aprendizaje supervisado.
- **PINN (híbrida):** misma red, con el residuo de Newton-Euler en la pérdida.

> **Estado (02-12-2026):** objetivos 1 a 4 cumplidos; el 5 está medido en ESP32-S3 y falta la
> placa STM32H723 (ver [docs/AVANCE.md](docs/AVANCE.md)). Historial de la reconstrucción:
>
> **Reconstrucción (23-11-2026):** la carpeta `dron/` no venía en el archivo comprimido del proyecto y se
> reconstruyó a partir de este README, de `Explicacion_MLP_PINN_Modelo_Dinamico_Dron.pdf` y de
> `Datos/LEEME.md`. Se verificó contra los resultados originales (ver
> [docs/BITACORA.md](docs/BITACORA.md)). Los resultados originales se conservan en
> `resultados_originales/`.

## Plataforma de vuelo propia

La red se va a desplegar en un controlador de vuelo propio, diseñado para este trabajo: la placa
**DRON-STM32-v2.1** (STM32H723VGT6) con estación terrena (ESP32-S3 + E01) y aplicación del PC. Su
firmware, pruebas en PC y herramientas están en el repositorio
[darestrepog/TDG](https://github.com/darestrepog/TDG) (firmware 0.11: actitud, altura y mantener
posición con GPS a 10 Hz, registro de vuelo en microSD). Los vuelos registrados con esa plataforma
son la fuente prevista de datos reales para sustituir al dataset simulado (ver
[docs/AVANCE.md](docs/AVANCE.md), diferencia 4).

## Documentación

- [docs/AVANCE.md](docs/AVANCE.md): cumplimiento de los objetivos de la propuesta.
- [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md): resultados de los 34 entrenamientos.
- [docs/INFORME_ESP32S3.md](docs/INFORME_ESP32S3.md): validación y tiempos en la placa.
- [docs/BITACORA.md](docs/BITACORA.md): registro cronológico.
- [docs/USO_RESPONSABLE_IA.md](docs/USO_RESPONSABLE_IA.md): declaración de uso de IA.

## Estructura

```
main.py                    punto de entrada (entrena, evalúa y guarda resultados)
dron/datos.py              carga del dataset y pares x[k], u[k] -> omega[k+1]
dron/fisica.py             Newton-Euler con giroscópico de rotores y cinemática de Euler
dron/modelos.py            arquitectura común (7-64-64-32-3)
dron/entrenamiento.py      Adam, batch 128, early stopping, pérdida MLP y PINN
dron/evaluacion.py         one-step y rollout a 20, 50 y 100 pasos
Datos/                     dataset PAE-X450 (100 vuelos a 100 Hz)
experimentos.py            batería de 34 entrenamientos (semillas, γ, datos, robustez)
resumen_experimentos.py    resume los resultados de la batería
resultados/                métricas, historia, pesos y experimentos (se generan al ejecutar)
resultados_originales/     resultados de referencia con los que se verificó la reconstrucción
embebido/                  exportación a C, prueba en PC, benchmark STM32 y sketch ESP32-S3
articulo/                  artículo IEEE en LaTeX, bibliografía y scripts de las figuras
docs/                      bitácora, avance, experimentos, informe ESP32-S3, uso responsable de IA
environment.yml            entorno conda
SistemaDinamicoDron.pyproj proyecto de Visual Studio
```

## Preparar el entorno (conda)

En una terminal de Anaconda Prompt, desde esta carpeta:

```bash
conda env create -f environment.yml
conda activate sistema-dinamico-dron
```

## Ejecutar desde Visual Studio

1. Abrir `SistemaDinamicoDron.pyproj`.
2. En **Solution Explorer → Python Environments**, elegir el entorno `sistema-dinamico-dron` (si no aparece, **Add Environment → Existing environment** y buscar `python.exe` dentro de la carpeta de conda).
3. Pulsar **F5** (o **Ctrl+F5**). Para una prueba corta, añadir `--rapido` en *Project → Properties → Debug → Script arguments*.

El entrenamiento completo tarda del orden de 10 s por época por modelo; con early stopping suele detenerse antes de 200 épocas.

## Ejecutar en otro equipo (escritorio remoto)

1. Copiar la carpeta completa del proyecto (incluida `Datos\`) al equipo remoto.
2. Crear el entorno con `conda env create -f environment.yml` y abrir `SistemaDinamicoDron.pyproj` en Visual Studio, como arriba.
3. Ejecutar `main.py`. Al terminar deja en `resultados\`: `metricas.json`, `historia_entrenamiento.csv`, `mlp.pt` y `pinn.pt`. Copiar esa carpeta de vuelta para analizar los resultados.

## Decisiones tomadas frente a la propuesta

| Tema | Decisión | Motivo |
|---|---|---|
| Ángulos de entrada | `roll`, `pitch`, `yaw` reales del dataset | El dataset no trae estimaciones de Madgwick; los ángulos verdaderos son el equivalente más cercano. |
| Motores | `u_FL = pwm_3`, `u_FR = pwm_1`, `u_BL = pwm_2`, `u_BR = pwm_4`, normalizados `(pwm−1000)/1000` | Mapeo de `metadatos.json` (M1 FR, M2 BL, M3 FL, M4 BR). |
| Objetivo | `omega_{k+1}` a partir de `[angulos_k, u_k]` | Coincide con la evaluación one-step de la sección 3.3. |
| Física de la PINN | Newton-Euler **con** término giroscópico de rotores, usando las rpm **medidas** del dataset | Ver «Comprobación de la física» abajo. Las rpm solo van al término físico de la pérdida; no son entrada de la red. |
| Rollout | Predicción de `omega` → integración de ángulos con la cinemática de Euler → vuelve a entrar | La propuesta no define cómo cerrar el lazo; esta es la forma directa sin usar la velocidad angular como entrada. |
| Inercias | Valores nominales de `metadatos.json`, fijos | La propuesta habla de restricción explícita; el dataset tiene carga útil en 9 vuelos, que cambia la inercia. |
| Peso de la física | `gamma = 0.1`, residuo normalizado por la desviación de `dω/dt` | Valor inicial, no ajustado. |
| Regularización | `lambda = 1e-5` sobre pesos; dropout 0.1 solo en la MLP | Sigue la Tabla 1 de la propuesta. |

## Comprobación de la física (importante para la PINN)

Con los datos del dataset, la ecuación de la propuesta **sin** el giroscópico de rotores no describe bien `p` y `q` (error RMSE de ~1.6–1.8 rad/s² frente a una desviación de ~7.9 rad/s²). Al añadir el término `±Jm·Ω_neto·(q o p)/J`, con Ω medida, el error baja a ~0.2 rad/s² (conjunto de prueba: 0.19 y 0.20). Por eso `dron/fisica.py` lo incluye. El eje `r` no se ve afectado (error ~0.04 rad/s²).

Además, la diferencia finita `(omega_{k+1} − omega_k)/dt` no coincide con la aceleración instantánea en `k` (error ~1.2 rad/s² incluso con los datos verdaderos), porque la aceleración cambia dentro de los 10 ms. Por eso la PINN compara la diferencia finita con la física promediada sobre el intervalo `[k, k+1]` (estado medio, τ medio y Ω medio). Con ese promedio el error sobre prueba baja a ~0.24 rad/s² en `p` y `q`.

Estimar Ω desde el PWM con el modelo lineal del ESC da un error de ~1.0 rad/s² en `p` y `q`, así que no se usa; por eso la física de la PINN depende de las rpm medidas del dataset. Esto no es una entrada de la red, pero en un dron real habría que medir las rpm o mejorar ese modelo para poder aplicar la física a bordo.

## Limitaciones a tener en cuenta

- **Entrada sin velocidad angular.** La propuesta solo usa ángulos y PWM. Con esa entrada, la predicción de `omega_{k+1}` es difícil de mejorar frente a la persistencia (`omega_{k+1} ≈ omega_k`). Esto se ve en la tabla de one-step de los resultados.
- **Verdad, no sensores.** Los ángulos y velocidades son los verdaderos del simulador, no las lecturas de la IMU con ruido ni el filtro de Madgwick.
- **Torques.** La física usa los momentos `tau_x/y/z` del simulador, que en un dron real habría que estimar.
- **Dataset simulado.** Los resultados describen el modelo simulado, no un dron físico.

## Uso de inteligencia artificial

Se usó un asistente de IA como apoyo; ver [docs/USO_RESPONSABLE_IA.md](docs/USO_RESPONSABLE_IA.md).

## Datos

El dataset de `Datos/` corresponde al conjunto de 100 vuelos simulados del cuadricóptero
PAE-X450, generado con el simulador QuadSIM-PRIMBIO en el Semillero PRIMBIO (Grupo IAM-NANO,
Universidad Nacional de Colombia, Sede La Paz) por J. D. Jácome y F. J. Burgos Flórez,
con la participación del autor de este repositorio. Su descripción completa está en [Datos/LEEME.md](Datos/LEEME.md) y el
simulador con el que se puede regenerar está en
<https://github.com/JesusJacome18/PAE-Quadcopter-SIM>.

Los datos se incluyen para que los resultados puedan reproducirse. No están cubiertos por las
licencias de este repositorio; quien los use debe citar el dataset así:

> Jácome, J. D., y Burgos Flórez, F. J. (2026). *Dataset de vuelo simulado del cuadricóptero
> PAE-X450* [conjunto de datos], generado con QuadSIM-PRIMBIO 3.1. Semillero PRIMBIO,
> Universidad Nacional de Colombia, Sede La Paz. https://github.com/JesusJacome18/PAE-Quadcopter-SIM

## Licencia

- **Código** (`dron/`, `embebido/`, scripts `.py` y `.c`): licencia MIT, ver [LICENSE](LICENSE).
- **Artículo, documentación, figuras, presentaciones y póster** (`articulo/`, `docs/`,
  archivos `.pdf`, `.pptx`, `.docx` e imágenes propias): licencia
  [Creative Commons Atribución 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.es).
- **Excepciones:** el dataset de `Datos/` (ver la sección anterior) y las imágenes de placas
  comerciales de `Imagenes_presentacion/` (`ESP32S3_DevKitC1_espressif.png`, de Espressif, y
  `NUCLEO-H723ZG.jpg`, de STMicroelectronics) pertenecen a sus respectivos titulares.

## Cómo citar

Restrepo Gutiérrez, D. F. (2026). *Modelado dinámico de la actitud del PAE-X450: MLP vs PINN*
[software]. Universidad Nacional de Colombia, Sede La Paz.
https://github.com/nebbioficial-dotcom/sistema-dinamico-dron

```bibtex
@software{restrepo2026dron,
  author = {Restrepo Guti{\'e}rrez, Dar{\'i}o Francisco},
  title  = {Modelado din{\'a}mico de la actitud del {PAE-X450}: {MLP} vs {PINN}},
  year   = {2026},
  url    = {https://github.com/nebbioficial-dotcom/sistema-dinamico-dron}
}
```

Los metadatos de cita están en [CITATION.cff](CITATION.cff); GitHub los muestra en el botón
*Cite this repository*.
