# Uso de inteligencia artificial

En este proyecto se usó el asistente Claude (Anthropic) como apoyo en la programación, la
preparación de los datos, las figuras, la redacción de borradores y la búsqueda de bibliografía.
El autor definió el problema, aportó el dataset y la propuesta, ejecutó las pruebas en hardware y
revisó el contenido final, del que es responsable.

Las cifras reportadas provienen de los archivos en `resultados/` y se pueden regenerar con el código
del repositorio (`main.py`, `experimentos.py` y los scripts de `articulo/`), sin necesidad de la
herramienta.

## Ejemplos de instrucciones usadas

Los siguientes son ejemplos representativos (parafraseados) del tipo de instrucciones que se dieron
al asistente, por si alguien quiere seguir un proceso similar:

1. «Este proyecto modela la dinámica de actitud de un cuadricóptero F450 con datos simulados. Con
   base en la propuesta adjunta, ayúdame a programarlo en Python y a tratar los datos del dataset.»
2. «Carga los 100 vuelos, revisa la frecuencia de muestreo, el mapeo de los motores y las unidades,
   y haz una partición por vuelos en entrenamiento, validación y prueba.»
3. «Implementa una MLP 7-64-64-32-3 que prediga ω(k+1) a partir de los ángulos y el PWM, y una PINN
   con la misma arquitectura que agregue a la pérdida el residuo de las ecuaciones de Newton-Euler.»
4. «Antes de usar la física en la PINN, compara la ecuación de Newton-Euler con las aceleraciones
   del dataset y dime si describe bien los datos.»
5. «Evalúa ambos modelos a un paso y en rollout de 20, 50 y 100 pasos, con varias semillas, distintas
   fracciones de datos y distintos pesos de la física, y compáralos con la persistencia.»
6. «Exporta la MLP a C para un microcontrolador y prepara un sketch para medir el tiempo de
   inferencia en un ESP32-S3.»
7. «Redacta un artículo en formato IEEE en español con los resultados, generando las figuras desde
   los archivos de resultados.»
