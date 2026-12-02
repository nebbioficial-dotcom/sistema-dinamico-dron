# Uso responsable de inteligencia artificial en este proyecto

Este documento declara qué parte del trabajo se hizo con ayuda de una herramienta de inteligencia
artificial (IA), cómo se comprobó lo que ella produjo y qué sigue siendo responsabilidad del autor.
Se redactó para que un docente, un jurado o un lector del repositorio pueda saber qué creer y cómo
verificarlo.

- **Autor y responsable del trabajo:** Darío Francisco Restrepo Gutiérrez (Ingeniería Mecatrónica,
  Universidad Nacional de Colombia, Sede La Paz).
- **Herramienta usada:** Claude, un asistente de IA de Anthropic, en conversaciones de chat y de
  agente con acceso a archivos y a una terminal. Los modelos concretos cambiaron durante el trabajo
  (hacia el final, Claude Sonnet 5.5), y no se conserva un registro modelo por modelo.
- **Periodo:** noviembre–diciembre de 2026.
- **Fecha de este documento:** 2026-12-02.

## 1. Principio

La IA fue una herramienta de apoyo, no la autora de las decisiones. El autor definió el problema y
la propuesta, aportó el dataset, ejecutó las pruebas sobre su propia placa y decide qué se publica.
Todo resultado numérico del repositorio sale de código que se puede volver a ejecutar, no de texto
escrito por la IA.

## 2. Qué hizo la IA y qué hizo el autor

| Componente | Aporte de la IA | Aporte del autor |
|---|---|---|
| Propuesta, pregunta de investigación y objetivos | Ninguno; la IA la leyó como punto de partida | Redactó la propuesta (`Propuesta_Proyecto_F450_Segunda_Entrega_IEEE.docx`) |
| Dataset PAE-X450 | Ninguno | Lo obtuvo del trabajo del Semillero PRIMBIO (Jácome, 2026); es simulado |
| Código en `dron/`, `main.py` | Reconstruyó la carpeta `dron/`, que no venía en el archivo comprimido, a partir del README, del PDF explicativo y de `Datos/LEEME.md` | Aportó los documentos de origen y revisó el estado del repositorio |
| Experimentos (`experimentos.py`, `resultados/experimentos/`) | Diseñó y programó la batería de 34 entrenamientos y su resumen | Pidió el alcance y decide qué conclusiones se defienden |
| Exportación a C y sketch ESP32-S3 (`embebido/`) | Escribió el exportador, el código C, el sketch y el validador por serie | Cargó el sketch en su placa, ejecutó la validación y aportó los resultados medidos |
| Informes (`docs/`) | Redactó borradores de bitácora, avance e informe de la placa | Aportó los datos de la placa y revisa lo que se publica |
| Artículo IEEE (`articulo/`) | Redactó el borrador en LaTeX, el código de las figuras y la búsqueda de bibliografía adicional | Define el contenido final, la autoría y el envío |
| Figuras | Escribió los scripts en Python que las generan desde `resultados/` | Revisa que muestren lo que dicen |

## 3. Cómo se verificó lo que produjo la IA

- **Física comprobada contra datos.** La ecuación de Newton-Euler se contrastó con las aceleraciones
  del dataset antes de usarla en la PINN. Esa comprobación encontró que hacía falta el término
  giroscópico de los rotores, y está documentada en el README y en `docs/BITACORA.md`.
- **Reconstrucción contra originales.** El código reconstruido se comparó con los resultados
  originales que se conservan en `resultados_originales/`.
- **Resultados desde archivos.** Las cifras del artículo se toman de `resultados/experimentos/*.json`
  y de `articulo/metricas_extra.json`. Las figuras se regeneran con `articulo/generar_figuras.py` y
  `articulo/generar_figuras_extra.py`.
- **Código embebido validado en hardware.** El modelo exportado a C coincide con PyTorch con un error
  máximo de unos 1e-6 rad/s en el computador y de 5.4e-7 rad/s en la ESP32-S3 real (200 casos).
  Los tiempos se midieron con el temporizador interno de la placa.
- **Resultados negativos reportados.** La PINN no supera a la MLP con la entrada de la propuesta, y
  ninguna de las dos supera a la persistencia a un paso. Ambos hechos están escritos en el artículo y
  en `docs/EXPERIMENTOS.md`; no se ocultaron.
- **Bibliografía.** Las 24 referencias vienen de la propuesta del autor. Siete referencias añadidas
  por la IA se comprobaron en línea contra su fuente (título, autores y año).

## 4. Qué no se verificó todavía

Para que nadie dé por hecho más de lo que hay:

- **No hay medición en STM32H723.** El benchmark `embebido/bench_stm32.c` existe, pero no se ha
  ejecutado en la placa. La viabilidad a 500–1000 Hz está demostrada solo en ESP32-S3.
- **Un pico de 1330 µs en la ESP32-S3** no se ha explicado (se vio una vez entre 1000 inferencias).
- **Cuantización int8** no se ha probado.
- **Referencias del artículo.** Falta una revisión final, entrada por entrada, de las 24 que vienen
  de la propuesta, así como de los autores y la forma de citar el dataset.
- **Artículo con la clase IEEEtran real.** Compila en Overleaf, pero falta una lectura completa de
  todas las páginas por parte del autor.
- **Resultados de una sola semilla.** Las curvas de aprendizaje, la dispersión, la distribución del
  error, el ejemplo de rollout y la tabla de MAE/R² usan los modelos de la semilla 0.

## 5. Límites del trabajo (que no dependen de la IA)

- Los datos son **simulados**: los ángulos y velocidades son los verdaderos del simulador, no
  lecturas de una IMU con ruido. Los resultados describen el modelo simulado, no un dron físico.
- La física de la PINN usa las rpm medidas del simulador y los momentos reales; a bordo habría que
  estimarlos.
- **No usar para controlar un vehículo real** sin una validación específica en hardware y en
  condiciones seguras. Este repositorio es investigación académica, no software de vuelo.

## 6. Riesgos de usar IA y cómo se trataron aquí

| Riesgo | Qué se hizo |
|---|---|
| Que el texto de la IA afirme resultados que el código no produjo | Las cifras se leen de archivos de resultados; la IA reportó hallazgos desfavorables en lugar de ocultarlos |
| Referencias inventadas o mal atribuidas | Las añadidas por la IA se verificaron en línea; las demás siguen pendientes de revisión (sección 4) |
| Código que parece correcto y no lo es | Se comparó con los resultados originales, con PyTorch y con medidas en la placa real |
| Confundir lo que hizo la IA con lo que hizo el autor | Este documento y el agradecimiento sugerido del artículo (sección 8) |
| Privacidad | El dataset es simulado y no contiene datos personales. No se publicaron credenciales ni claves (se buscó en el repositorio) |

## 7. Cómo reproducir sin la IA

1. `conda env create -f environment.yml` y `conda activate sistema-dinamico-dron`.
2. `python main.py` entrena y evalúa la MLP y la PINN. `python experimentos.py` repite la batería.
3. `python embebido/exportar_c.py` regenera el código C y los casos de prueba.
4. `python articulo/generar_figuras.py` y `python articulo/generar_figuras_extra.py` regeneran las
   figuras del artículo.

Todo el código es texto plano y se puede leer, ejecutar y modificar sin la herramienta que ayudó a
escribirlo.

## 8. Declaración sugerida para el artículo y la entrega

> Se utilizó el asistente de IA Claude (Anthropic) como apoyo en la programación, la generación de
> figuras, la redacción de borradores y la búsqueda de bibliografía. El autor definió el problema,
> proporcionó los datos, ejecutó las validaciones en hardware, revisó y verificó los resultados y es
> el único responsable del contenido. Las referencias añadidas con ayuda de la IA fueron
> comprobadas contra sus fuentes.

Conviene confirmar con el docente o con la editorial la política de declaración de IA que aplique,
porque varía entre instituciones y revistas, y ajustar esta declaración a ella.

## 9. Actualización de este documento

Si se usa IA para nuevos componentes (por ejemplo, la medición en STM32 o la cuantización int8),
añadir una fila a la tabla de la sección 2 y actualizar la sección 4.
