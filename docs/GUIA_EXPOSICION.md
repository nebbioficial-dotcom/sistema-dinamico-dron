---
title: "Guía de exposición y preguntas probables"
subtitle: "Modelado dinámico de la actitud de un cuadricóptero F450: MLP frente a PINN"
author: "Darío Francisco Restrepo Gutiérrez · Ingeniería Mecatrónica, UNAL Sede La Paz"
lang: es
---

# 1. El mensaje central (30 segundos)

> Comparé una red neuronal de caja negra (MLP) con una informada por la física (PINN) para predecir la velocidad angular de un F450, con 100 vuelos simulados. Con ángulos y PWM como entrada, la PINN **no** mejora a la MLP, y a un paso ninguna supera a la persistencia. La causa es de diseño: la red no recibe ω(k), que la ecuación física necesita. La MLP sí cabe en un ESP32-S3: 402 µs por inferencia.

Si te quedas sin tiempo, di solo esto. Todo lo demás lo sostiene.

## Las tres ideas que el jurado debe llevarse

1. **El resultado es negativo y está bien explicado:** la física no ayudó, y se sabe por qué.
2. **La física implementada es seria:** incluye el término giroscópico de los rotores, que reduce el error de la ecuación frente a los datos de 1,65 a ≈ 0,2 rad/s² en p.
3. **El trabajo es honesto sobre sus límites:** datos simulados, STM32 sin medir, int8 sin probar.

# 2. Cifras para memorizar

| Tema | Cifra |
|--------|----------------------------|
| Dataset | 100 vuelos simulados, 410 622 registros, 100 Hz, 56 variables, 7 tipos de vuelo |
| Partición | Por vuelo, 68 / 16 / 16 % (270 573 / 68 655 / 64 897 pares) |
| Red | 7-64-64-32-3, tanh, 6 851 parámetros (26,8 KB en float32) |
| PINN | MSE + γ·L_fís, γ = 0,1, sin dropout; MLP: MSE + L2 (λ = 10⁻⁵), dropout 0,1 |
| Entrenamiento | Adam, lote 128, tasa 10⁻³, parada temprana (MLP época 74, PINN época 25) |
| Corridas | 34 modelos, 137 min sumados, RTX 2060 SUPER; 5 semillas para la MLP y la PINN con γ = 0,1, y 3 en las demás configuraciones |
| Un paso (media p, q, r) | MLP 0,369 · PINN 0,377 · persistencia 0,052 rad/s |
| Diferencia a un paso | ≈ 0,009 rad/s (2,3 %), unas ocho desviaciones estándar entre semillas |
| R² a un paso | MLP 0,29 / 0,19 / 0,11 · PINN 0,25 / 0,16 / 0,08 · persistencia 0,98–1,00 |
| Rollout 0,2 / 0,5 / 1,0 s | MLP 0,386 / 0,367 / 0,383 · PINN 0,389 / 0,376 / 0,397 · persistencia 0,563 / 0,613 / 0,657 |
| Comprobación física | Error de la ecuación en p y q: 1,65 y 1,79 rad/s² sin término giroscópico; ≈ 0,2 con él (0,22 y 0,23 en `docs/AVANCE.md`) |
| Residuo físico de las redes | ≈ 40 rad/s² en p y q (MLP 40,9 / 42,7 / 27,2; PINN 41,9 / 43,9 / 27,5): dominado por el error de datos |
| Paradas | MLP 54 ± 16 épocas en promedio (74 en la semilla 0); PINN 27 ± 2 (25 en la semilla 0, mejor validación hacia la época 10) |
| Peso de la física γ | 0,372 (γ = 0,01), 0,377 (0,1), 0,378 (1); la MLP, 0,369 |
| Eficiencia de datos | La PINN es peor con las 4 fracciones (10, 25, 50, 100 %), por 0,007 a 0,009 rad/s |
| Viento | A un paso: MLP 0,323 → 0,487; PINN 0,330 → 0,500 rad/s. En rollout a 1 s sube hasta 0,60 en ambas |
| Ruido en ángulos | 0,5° y 2°: con 2° el error sube como máximo ≈ 0,003 rad/s |
| ESP32-S3 | 402 µs media (mediana 401, p99 413, mín. 393, **máx. 1330**), 240 MHz, 1 000 inferencias |
| Fidelidad en placa | Error máximo 5,4×10⁻⁷ rad/s frente a PyTorch (200 casos) |
| Ocupación | 20 % del periodo a 500 Hz; 40 % a 1 kHz de media, pero el pico de 1330 µs lo supera |

# 3. Guion por diapositiva

Tiempo total aproximado: 18–20 minutos. Las notas del orador del PowerPoint tienen el mismo guion con más detalle.

| # | Diapositiva | Qué decir (idea clave) | Tiempo |
|----|-----------|-----------------------------------------|-------|
| 1 | Portada | Saludo y presentación. | 10 s |
| 2 | Título | Título, autor, y que complementa el trabajo del dron con STM32. Anuncia el orden: problema, datos, modelos, entrenamiento, resultados, ESP32, conclusiones. | 30 s |
| 3 | Dónde entra el modelo | Señala la caja "Dinámica del dron (planta)" en el diagrama. El PID se sintoniza en un punto de operación y la planta tiene incertidumbre. Un modelo aprendido podría complementarlo si cabe en el microcontrolador. | 1 min |
| 4 | Pregunta y objetivos | Lee la pregunta. Objetivos 1–4 cumplidos; el 5 está medido en ESP32-S3 y el STM32H723 queda pendiente. | 1 min |
| 5 | Datos y partición | Datos **simulados**. Entrada: ángulos y 4 PWM; salida: ω(k+1). Partición por vuelo completo para evitar fuga entre entrenamiento y prueba. | 1 min |
| 6 | Las dos redes | Misma arquitectura; solo cambia la pérdida. La PINN suma γ·L_fís, el residuo de Newton-Euler con término giroscópico. | 1,5 min |
| 7 | Entrenamiento | 34 corridas. La pérdida de entrenamiento de la PINN incluye el término físico y no es comparable; el MSE de validación sí. | 1,5 min |
| 8 | A un paso | La MLP gana por 2,3 %. **Pero** la persistencia (0,052) supera a ambas. Explica que el R² bajo se ve en la dispersión. | 1,5 min |
| 9 | Rollout | Diferencias dentro de la variación entre semillas. Ambas mejoran a la persistencia en p y q a largo plazo. | 1,5 min |
| 10 | Ejemplo de rollout | Es una ventana de alta excitación, un caso exigente y **no típico**. Siguen el patrón de p y q, subestiman los picos y pierden la fase en algunos tramos; en r el seguimiento es pobre. La distribución del error muestra que la persistencia concentra el error en cero. | 1 min |
| 11 | γ y eficiencia de datos | Menos física, mejor. La PINN es peor con las cuatro fracciones: la hipótesis "la física ayuda con pocos datos" **no** se confirma. | 1,5 min |
| 12 | Robustez | Viento degrada a ambas por igual; ruido casi no afecta. Carga útil no evaluada. Solo 4 vuelos de prueba con viento. | 1 min |
| 13 | Por qué la física no ayudó | **La diapositiva clave.** Newton-Euler necesita ω(k); la red no lo recibe. La persistencia lo confirma (R² 0,98–1,00). Lección: la física debe restringir la relación entrada–salida. | 1,5 min |
| 14 | ESP32-S3 | 402 µs, error 5,4×10⁻⁷ frente a PyTorch, 20 % del periodo a 500 Hz. Menciona el pico de 1330 µs como pendiente. | 1,5 min |
| 15 | Conclusiones | Tres conclusiones y el siguiente paso (ω(k) en la entrada o Δω, STM32H723, int8, dron real). | 1,5 min |
| 16 | Alcance y IA | Límites y uso responsable de IA, con naturalidad y sin disculparte. | 1 min |
| 17-18 | Referencias y gracias | Abre a preguntas. | 20 s |

# 4. Preguntas probables y cómo responderlas

## 4.1 Motivación y alcance

**¿Para qué sirve este modelo si la persistencia lo supera a un paso?**
A un paso, con estos datos, no aporta frente a la persistencia, y lo digo en el trabajo. El valor está en tres cosas: (1) el diagnóstico de por qué la física no ayudó, que lleva a un rediseño concreto; (2) el pipeline completo, de los datos al despliegue en el microcontrolador; (3) en rollout a largo plazo las redes sí mejoran a la persistencia en p y q. Con ω(k) en la entrada, el modelo tendría sentido como corrector de la persistencia.

**¿Cómo se relaciona con el trabajo del dron?**
Es el modelo de la planta del lazo de control del F450 (diapositiva 3). Complementa el firmware del controlador STM32H723; por ahora no está integrado al lazo.

**¿Por qué una PINN y no identificación clásica de parámetros?**
La pregunta del proyecto era si añadir la ecuación de Newton-Euler a la pérdida mejoraba a una red de caja negra con la misma arquitectura. La identificación clásica es una alternativa válida y no se comparó aquí; lo reconozco como trabajo futuro posible.

## 4.2 Datos

**¿Los datos son reales?**
No, son simulados con QuadSIM-PRIMBIO sobre el modelo PAE-X450. Los ángulos y velocidades son los verdaderos del simulador, no estimaciones de un filtro de actitud (Madgwick, Mahony), así que con una IMU real el rendimiento sería distinto.

**¿Por qué dividir por vuelo y no por muestras?**
Porque las muestras consecutivas de un vuelo están muy correlacionadas. Si se mezclaran, habría fuga entre entrenamiento y prueba y las métricas saldrían infladas. La partición por vuelo sigue el benchmark de Busetto et al.

**¿Qué tipos de vuelo hay?**
Siete: estacionario, puntos aleatorios, figura 8, hélice, escalones, actitud libre y despegue/aterrizaje. A la salida del mezclador se suma una señal APRBS por motor para que el PWM no sea casi una función del estado, de modo que se identifique dinámica y no solo el controlador.

**¿Hay vuelos con viento o carga?**
Un 35 % de los vuelos incluye viento (turbulencia de Dryden) y un 15 % de los vuelos de trayectoria o actitud libre lleva carga útil. En el conjunto de prueba hay 4 vuelos con viento y 12 sin él, y **ninguno con carga**, por eso la carga no se evaluó.

## 4.3 Modelos y física

**¿Qué es una PINN?**
Una red neuronal cuya pérdida incluye, además del error de datos, el residuo de una ecuación física. Aquí, la ecuación de Newton-Euler de la dinámica rotacional: se compara la variación de ω predicha con la que dicen las ecuaciones.

**¿Qué ecuación usas exactamente?**
La dinámica rotacional de Newton-Euler con el término giroscópico de los rotores. El residuo se compara con la diferencia finita de ω, promediada en el intervalo [k, k+1]. Usa los momentos del simulador y las rpm medidas.

**¿Cómo sabes que la física está bien implementada?**
Con los datos: sin el término giroscópico, el error de la ecuación frente a la aceleración real en p y q es de 1,65 y 1,79 rad/s²; con él baja a ≈ 0,2. También importa promediar la física en [k, k+1]: comparar con la física instantánea en k deja un error de ≈ 1,2 rad/s² incluso con datos perfectos. Es decir, el fallo no parece estar en la ecuación, aunque no se probó con ω(k) en la entrada.

**¿Por qué γ = 0,1?**
Fue el valor base; luego se barrió γ en {0,01; 0,1; 1}. El error baja cuanto menor es γ (0,372; 0,377; 0,378), lo que ya indica que la física no aporta con esta entrada.

**¿Por qué la misma arquitectura en las dos?**
Para que la única diferencia sea la pérdida. Así, cualquier diferencia de resultado se atribuye a la física y no al tamaño de la red.

**¿Por qué la PINN no usa dropout y la MLP sí?**
Es un detalle de configuración que reporto (MLP 0,1; PINN sin dropout). Es una diferencia real entre los dos modelos y una posible crítica; no se aisló su efecto.

## 4.4 La causa: ω(k) fuera de la entrada

**¿Por qué no incluiste ω(k) como entrada?**
El diseño partió de ángulos y PWM, y fue el propio resultado el que mostró que era una limitación: la ecuación dice ω(k+1) ≈ ω(k) + Δt·f, y sin ω(k) la red no puede cumplirla. Lo reconozco como la lección principal y es el primer paso del trabajo futuro.

**¿Eso no invalida el experimento?**
No lo invalida: responde a la pregunta con esa entrada. Lo que muestra es que la forma de introducir la física importa, no que la física no sirva. En el artículo base (Gu et al.) la red recibe el estado completo, incluida la velocidad angular, y ahí la PINN sí mejora de 5 a 26 %.

**¿Cómo confirmas que esa es la causa y no otra?**
Con evidencia indirecta, las tres observaciones del artículo: (1) el residuo físico de ambas redes es ≈ 40 rad/s² y está dominado por el error de datos; la PINN ni siquiera lo reduce; (2) la insensibilidad al ruido en los ángulos sugiere que las redes predicen sobre todo a partir del PWM; (3) la persistencia, que usa ω(k), da R² de 0,98 a 1,00 y supera a ambas a un paso. **No** hice el experimento directo (añadir ω(k) y reentrenar); es el siguiente paso y lo digo así.

## 4.5 Entrenamiento y estadística

**¿Cuántas semillas usaste?**
Cinco para la MLP y para la PINN con γ = 0,1, y tres en las demás configuraciones (barrido de γ, fracciones de datos, etc.). Sirven para medir la variación entre corridas. La diferencia a un paso (0,009 rad/s) equivale a unas ocho desviaciones estándar entre semillas.

**¿Entonces la diferencia es significativa?**
Es consistente entre semillas, pero la prueba tiene solo 16 vuelos, y la variación entre semillas no captura la variación entre vuelos. Por eso la describo como "pequeña pero consistente" y no como una diferencia definitiva. En rollout las diferencias caen dentro de la variación entre semillas.

**¿Qué es el rollout?**
Predecir varios pasos hacia adelante realimentando la propia predicción. Evalúo a 20, 50 y 100 pasos (0,2, 0,5 y 1,0 s) desde 324 puntos de inicio en los 16 vuelos de prueba.

**¿Qué es la persistencia y por qué la usas?**
Suponer que ω no cambia: ω̂(k+h) = ω(k). Es la línea base más simple. A 100 Hz ω cambia poco entre muestras, por eso a un paso es muy difícil de superar sin conocer ω(k).

**La pérdida de la PINN es mucho mayor en la gráfica de entrenamiento. ¿Entrena peor?**
No: su pérdida incluye el término físico y no es comparable con la de la MLP. La comparación justa es el MSE de validación (derecha de la figura).

**¿Por qué paró tan temprano la PINN (época 25)?**
Se detiene tras 15 épocas sin mejorar la validación. La PINN toca su mejor validación hacia la época 10 y se corta en la 25 (27 ± 2 en promedio); la MLP sigue mejorando (54 ± 16). El artículo lo lee como coherente con la causa de diseño: el término físico le pide a la red algo inalcanzable y el entrenamiento lo paga. Es una lectura, no una prueba.

## 4.6 Resultados y honestidad

**El R² es muy bajo (0,29, 0,19, 0,11). ¿Los modelos sirven?**
A un paso, con esa entrada, explican poco de la varianza de ω, y lo muestro en la dispersión. Es consistente con la causa: sin ω(k) la red no puede reconstruir la velocidad actual. En rollout largo sí mejoran a la persistencia en p y q.

**¿Por qué el RMSE es parecido en todos los horizontes (≈ 0,37–0,40)?**
Es una observación de los resultados (ver la figura de rollout). Mi hipótesis es que el error está dominado por no conocer ω(k), pero no lo comprobé con un experimento; lo presento como hipótesis.

**¿Qué pasó con la hipótesis de que la física ayuda con pocos datos?**
No se confirmó: la PINN es peor con las cuatro fracciones (10, 25, 50 y 100 %), por 0,007 a 0,009 rad/s.

**¿El viento cambia la conclusión?**
Degrada a las dos redes por igual (a un paso, de 0,323 a 0,487 en la MLP y de 0,330 a 0,500 en la PINN). Solo hay 4 vuelos de prueba con viento, así que es una indicación, no una conclusión firme.

**¿El ruido de 2° casi no afecta? ¿Eso es bueno?**
No necesariamente. El artículo lo señala como una pista y no como una virtud: sugiere que la red depende poco de los ángulos de entrada.

## 4.7 Despliegue embebido

**¿Por qué ESP32-S3 y no el STM32H723?**
El STM32H723 es el objetivo, pero la medición se hizo en el ESP32-S3; el STM32H723 sigue pendiente. La MLP se exportó a C y se compiló también para Cortex-M7 (27,4 KB de pesos, 640 B de pila, 344 B de código).

**¿Cómo mediste el tiempo?**
1 000 inferencias a 240 MHz con el temporizador interno: media 402 µs, mediana 401, p99 413, mínimo 393 y máximo 1330 µs.

**¿Qué pasa con el máximo de 1330 µs?**
Es una sola muestra entre 1 000 y no se identificó su origen. El artículo menciona como causas plausibles tareas del sistema operativo de la placa o un fallo de caché, pero no las verifiqué; si los picos se repiten, la inferencia tendría que aislarse en un núcleo dedicado. A 1 kHz el periodo es 1000 µs y el pico lo supera; por eso hay que explicarlo antes de usarlo en un lazo de 1 kHz. A 500 Hz (2000 µs) hay margen.

**¿Es suficiente 402 µs para el control?**
A 500 Hz ocupa el 20 % del periodo, y a 1 kHz el 40 % de media. Es viable en media; la decisión de integrarlo depende del pico y de que el modelo aporte algo, lo que hoy no ocurre a un paso.

**¿Cómo sabes que el código en C es fiel al modelo?**
Con 200 casos de prueba en la placa, el error máximo frente a PyTorch es de 5,4×10⁻⁷ rad/s.

**¿Y la cuantización a int8?**
No se evaluó; está en el trabajo futuro.

## 4.8 Uso de IA y proceso

**¿Usó IA para hacer el trabajo?**
Sí, y lo declaro: usé el asistente Claude (Anthropic) como apoyo en la programación, las figuras, los borradores y la búsqueda de bibliografía. Yo revisé el contenido y soy responsable de él. El documento `docs/USO_RESPONSABLE_IA.md` del repositorio detalla qué hizo la IA, qué hice yo y qué no está verificado.

**¿Qué NO está verificado?**
STM32 sin medir, pico de 1330 µs sin explicar, int8 sin probar, referencias de la propuesta pendientes de revisar, y figuras adicionales con una sola semilla.

**¿Puedo reproducir los resultados?**
Sí: el repositorio `sistema-dinamico-dron` incluye el código, los resultados de los 34 entrenamientos y el procedimiento para reproducir sin IA.

## 4.9 Trabajo futuro

**¿Qué haría después?**
En orden: (1) añadir ω(k) a la entrada, o predecir el incremento Δω, y volver a comparar MLP y PINN; (2) medir en el STM32H723; (3) cuantizar a int8; (4) probar con datos de un dron real.

**¿Qué esperas que pase al añadir ω(k)?**
Es una hipótesis, no un resultado: la red podría cumplir la ecuación y la PINN tendría margen para ayudar. No lo afirmo hasta medirlo.

# 5. Frases para salir de una pregunta difícil

- "No lo medí; está en el trabajo futuro." (sin inventar)
- "Es una hipótesis, no un resultado: lo propondría como siguiente experimento."
- "Con 16 vuelos de prueba lo presento como una indicación, no como una conclusión firme."
- "Los datos son simulados, así que no extrapolo a un dron real."

# 6. Lo que NO debes afirmar

- Que la PINN "no sirve" en general: solo que **con esta entrada** no mejoró.
- Que el modelo está listo para controlar un dron real.
- Que el STM32H723 ya se midió.
- Que la causa de los 1330 µs es conocida.
- Que añadir ω(k) arreglará la PINN (es una hipótesis).
- Que la diferencia MLP–PINN es grande: es de 2,3 %.
