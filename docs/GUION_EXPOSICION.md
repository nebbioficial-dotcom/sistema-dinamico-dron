---
title: "Guion de exposición"
subtitle: "Modelado dinámico de la actitud de un cuadricóptero F450: MLP frente a PINN"
author: "Darío Francisco Restrepo Gutiérrez"
lang: es
---

*Duración aproximada: 18–20 minutos. Los textos en cursiva y entre paréntesis son indicaciones para ti, no se leen. Dilo con tus palabras: está escrito para hablar, no para memorizar.*

# Diapositiva 1 · Portada (10 s)

Buenas tardes. Voy a presentar el trabajo que desarrollé en la asignatura de Inteligencia Artificial: el modelado dinámico de la actitud de un cuadricóptero F450.

# Diapositiva 2 · Título (30 s)

El proyecto compara dos tipos de red neuronal, una de caja negra y otra informada por la física, usando datos simulados. Complementa el trabajo del dron con controlador STM32 que desarrollo aparte. Voy a contar el problema, los datos, los modelos, el entrenamiento, los resultados, la prueba en un microcontrolador y las conclusiones.

# Diapositiva 3 · Dónde entra el modelo dinámico (1 min)

*(Señala el diagrama.)*

Este es el lazo de control del dron. Arriba, la consigna de ángulo pasa por un PID de ángulo a 100 hertz y un PID de tasa a 500 hertz. El mezclador combina el empuje total con los momentos que pide el PID y le da una orden a cada motor. Abajo, los sensores y el filtro de Madgwick estiman los ángulos y la velocidad angular, y se realimentan.

*(Señala el bloque morado.)*

El bloque morado es la planta: la dinámica del dron. El PID se sintoniza alrededor de un punto de operación y esa planta se conoce con incertidumbre. La idea es que un modelo de esa dinámica, aprendido con datos de vuelo, podría complementar el control, siempre que sea lo bastante pequeño para correr en el microcontrolador.

# Diapositiva 4 · Pregunta y objetivos (1 min)

La pregunta es: ¿una red informada por la física, una PINN, supera a una red de caja negra, una MLP, y cabe en un microcontrolador a 500 o 1000 hertz?

Para responderla me planteé cinco objetivos. Caracterizar el dataset, implementar la MLP, implementar la PINN con la ecuación de Newton-Euler, evaluar a un paso y en rollout, y medir la viabilidad embebida. Los cuatro primeros están cumplidos. El quinto lo medí en un ESP32-S3; el STM32H723 queda pendiente.

# Diapositiva 5 · Datos y partición (1 min)

Los datos son **simulados**. Son 100 vuelos del PAE-X450, generados con QuadSIM-PRIMBIO: 410 622 registros a 100 hertz, con 56 variables y siete tipos de vuelo.

La entrada de la red son los tres ángulos de Euler y los cuatro PWM de los motores normalizados. La salida es la velocidad angular del instante siguiente: p, q y r.

La partición es por **vuelo completo**: 68, 16 y 16 por ciento. Así, ningún vuelo de prueba aparece en el entrenamiento y no hay fuga de información entre ambos.

# Diapositiva 6 · Las dos redes (1 min 30 s)

Las dos redes tienen exactamente la misma arquitectura: 7 entradas, tres capas ocultas de 64, 64 y 32 neuronas con activación tanh, y una salida lineal de 3 valores. Son 6 851 parámetros, unos 27 kilobytes.

Lo único que cambia es la función de pérdida. La MLP minimiza el error cuadrático más una regularización L2. La PINN suma a eso un término físico: el residuo de la ecuación de Newton-Euler, con el efecto giroscópico de los rotores, multiplicado por un peso γ, que vale 0,1 como valor de partida. Así, cualquier diferencia de resultado se debe a la física y no al tamaño de la red.

# Diapositiva 7 · Entrenamiento (1 min 30 s)

*(Señala la figura.)*

Entrené 34 modelos en una RTX 2060 SUPER, unos 137 minutos en total, con Adam, lotes de 128 y tasa de aprendizaje de 10⁻³. Uso parada temprana: si la validación no mejora en 15 épocas, se detiene y se recuperan los mejores pesos. La MLP paró en la época 74 en esta ejecución y la PINN en la 25.

Una aclaración sobre la figura: la pérdida de entrenamiento de la PINN incluye el término físico, así que no es comparable con la de la MLP. Lo comparable es el error de validación, a la derecha.

# Diapositiva 8 · A un paso (1 min 30 s)

*(Señala la gráfica de barras.)*

Primero, la predicción a un paso. La MLP queda por delante de la PINN en los tres ejes: 0,369 contra 0,377 radianes por segundo en la media. Es una diferencia de 2,3 por ciento: pequeña, pero consistente entre semillas.

Pero hay que ser honestos con la línea base. La **persistencia**, que consiste en suponer que la velocidad angular no cambia, da 0,052. A un paso, ninguna de las dos redes la supera.

*(Señala la dispersión.)*

Aquí se ve por qué: el R² de las redes es bajo, entre 0,08 y 0,29. Predicen valores moderados y no reproducen las velocidades extremas.

# Diapositiva 9 · Rollout (1 min 30 s)

Ahora el **rollout**, la prueba exigente. Consiste en predecir varios pasos seguidos, realimentando la propia predicción, de modo que los errores se acumulan. Lo evalué a 0,2, 0,5 y 1 segundo.

Aquí las dos redes se confunden: las diferencias caen dentro de la variación entre semillas. En cambio, en p y q las dos mejoran con claridad a la persistencia, porque la persistencia se queda fija en el valor inicial y el dron sí cambia de velocidad.

# Diapositiva 10 · Un rollout de 1 s (1 min)

Este es un ejemplo de rollout de un segundo. Ojo: es una ventana de alta excitación, un caso exigente y no uno típico. Las redes siguen la oscilación de p y q de forma aproximada, pero subestiman los picos y pierden la fase en algunos tramos. En r el seguimiento es pobre.

A la derecha, la distribución del error a un paso: la persistencia concentra el error cerca de cero, mucho más que las redes.

# Diapositiva 11 · Peso de la física y eficiencia de datos (1 min 30 s)

Probé dos cosas más. Primero, el peso γ de la física. El error **baja** cuanto menos pesa la física: 0,372 con γ igual a 0,01, casi lo de la MLP, y 0,377 y 0,378 con 0,1 y 1.

Segundo, la eficiencia de datos. La hipótesis que motiva a las PINN es que la física permite aprender con menos datos. Entrené con 10, 25, 50 y 100 por ciento de los vuelos y la PINN fue peor en las cuatro fracciones, por 0,007 a 0,009. La hipótesis no se confirmó.

# Diapositiva 12 · Robustez (1 min)

Con viento, el error sube en las dos redes por igual: a un paso, de 0,323 a 0,487 en la MLP y de 0,330 a 0,500 en la PINN. El ruido de 0,5 y 2 grados en los ángulos casi no cambia nada. Dos advertencias: la prueba tiene solo cuatro vuelos con viento, y no pude evaluar la carga útil porque no hay vuelos de prueba con carga.

# Diapositiva 13 · Por qué la física no ayudó (1 min 30 s)

*Esta es la diapositiva clave. Habla con calma.*

La ecuación de Newton-Euler dice que la velocidad angular siguiente es aproximadamente la actual más un incremento. Es decir, **necesita ω(k)**. Pero la entrada de mi red son solo ángulos y PWM: no contiene ω(k). Entonces el término físico le pide a la red algo que no puede lograr con la información que recibe.

La persistencia lo confirma: justamente porque usa ω(k), explica casi toda la varianza a un paso, con un R² de 0,98 a 1,00. En el artículo base de Gu y colaboradores, la red sí recibe el estado completo, incluida la velocidad angular, y ahí la física sí ayuda.

La lección: la física debe restringir la relación entre la entrada y la salida de la red. Y conviene decirlo con precisión: esto no prueba que las PINN no sirvan, sino que con esta entrada no mejoraron.

# Diapositiva 14 · Despliegue en un ESP32-S3 (1 min 30 s)

Exporté la MLP a C, en punto flotante de 32 bits, y la probé en un ESP32-S3. Frente a PyTorch, el error máximo es de 5,4 por 10⁻⁷ radianes por segundo: la implementación reproduce el modelo dentro del redondeo.

Cada inferencia tarda 402 microsegundos en promedio, a 240 megahertz. A 500 hertz eso ocupa el 20 por ciento del periodo; a 1 kilohertz, el 40 por ciento de media. Pero hubo un pico de 1 330 microsegundos, una sola muestra entre mil, que supera el periodo de 1 kilohertz y cuyo origen no identifiqué. El STM32H723 y la cuantización a 8 bits quedan pendientes.

# Diapositiva 15 · Conclusiones (1 min 30 s)

Concluyo tres cosas. Uno: con ángulos y PWM como entrada, la PINN no supera a la MLP, y a un paso ninguna supera a la persistencia. Dos: la causa es de diseño, la red no recibe ω. Tres: la MLP corre en el ESP32-S3 en 402 microsegundos, con margen a 500 hertz.

El siguiente paso con más impacto esperado es añadir ω(k) a la entrada, o predecir el incremento de ω, y volver a comparar; luego medir en el STM32H723, cuantizar a 8 bits y probar con datos de un dron real.

# Diapositiva 16 · Alcance y uso de IA (1 min)

Quiero ser claro con los límites: los datos son simulados y el modelo no es apto para controlar un vehículo real; falta medir en el STM32, explicar el pico de 1 330 microsegundos y probar la versión de 8 bits.

También declaro que usé el asistente Claude, de Anthropic, como apoyo en la programación, las figuras, los borradores y la búsqueda de bibliografía. Yo revisé el contenido y soy responsable de él.

# Diapositivas 17 y 18 · Referencias y cierre (20 s)

Estas son las referencias principales. Muchas gracias; quedo atento a sus preguntas.

# Si vas corto de tiempo

- Une las diapositivas 9 y 10 en una sola explicación.
- Resume la 11 y la 12 en dos frases cada una.
- **Nunca** recortes la 13: es la idea central del trabajo.
