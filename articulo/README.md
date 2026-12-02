# Artículo IEEE: modelado dinámico del F450 con MLP y PINN

Artículo en LaTeX (clase `IEEEtran`, formato conferencia, en español).

## Contenido

| Archivo | Qué es |
|---|---|
| `articulo.tex` | Texto del artículo |
| `referencias.bib` | 32 entradas: las 24 de la propuesta, la fuente del dataset y 7 añadidas en la revisión; el artículo cita 24 |
| `figuras/*.pdf` | Figuras vectoriales generadas con Python |
| `generar_figuras.py` | Figuras de los 34 entrenamientos y del ESP32-S3 |
| `generar_figuras_extra.py` | Curvas de aprendizaje, dispersión, error, ejemplo de rollout y MAE/RMSE/R² (`metricas_extra.json`) |

## Compilar

En Overleaf: subir la carpeta completa, abrir `articulo.tex` y compilar con pdfLaTeX (la clase `IEEEtran` y el estilo de bibliografía ya vienen incluidos).

En local (necesita TeX Live o MiKTeX con `IEEEtran`, `babel-spanish`, `tikz`, `booktabs`, `multirow`):

```
pdflatex articulo
bibtex articulo
pdflatex articulo
pdflatex articulo
```

## Regenerar las figuras

Desde la raíz del repositorio:

```
python articulo/generar_figuras.py
python articulo/generar_figuras_extra.py
```

Los tiempos del ESP32-S3 de la figura de tiempos están escritos como constantes en el script, tomados de `docs/INFORME_ESP32S3.md`, porque el sketch no guarda las muestras brutas.

## Antes de enviar

- Verificar cada referencia de `referencias.bib` contra la fuente original.
- Confirmar el año y la forma de citar el conjunto de datos (`jacome2026`) con sus autores.
- Confirmar que el repositorio indicado en la sección «Disponibilidad» es público.
- Añadir correo y filiación completos del autor, y director si corresponde.
