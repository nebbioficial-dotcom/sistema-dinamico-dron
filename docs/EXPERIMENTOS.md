# Experimentos del objetivo 4

Generado por `resumen_experimentos.py` a partir de 34 entrenamientos en `resultados/experimentos/`. Valores: media ± desviación estándar entre semillas; RMSE en rad/s sobre los 16 vuelos de prueba (residuo físico en rad/s²).

## 1. Precisión: MLP frente a PINN (100 % de los datos)

**One-step (RMSE)**

| Modelo | p | q | r | Épocas |
|---|---|---|---|---|
| MLP (5 semillas) | 0.4083 ± 0.0013 | 0.4256 ± 0.0014 | 0.2717 ± 0.0014 | 54.4 ± 15.7 |
| PINN (5 semillas) | 0.4183 ± 0.0011 | 0.4376 ± 0.0035 | 0.2751 ± 0.0007 | 27.0 ± 1.6 |
| Persistencia | 0.0734 | 0.0711 | 0.0134 | — |

**Rollout 20 pasos (0.2 s)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 0.4011 ± 0.0041 | 0.4320 ± 0.0161 | 0.3262 ± 0.0109 |
| PINN | 0.4064 ± 0.0123 | 0.4305 ± 0.0069 | 0.3298 ± 0.0085 |
| Persistencia | 0.7262 | 0.7191 | 0.2443 |

**Rollout 50 pasos (0.5 s)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 0.3669 ± 0.0090 | 0.4247 ± 0.0219 | 0.3096 ± 0.0062 |
| PINN | 0.3707 ± 0.0156 | 0.4481 ± 0.0273 | 0.3100 ± 0.0082 |
| Persistencia | 0.6839 | 0.7132 | 0.4410 |

**Rollout 100 pasos (1.0 s)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 0.4124 ± 0.0096 | 0.5145 ± 0.0075 | 0.2221 ± 0.0060 |
| PINN | 0.4141 ± 0.0083 | 0.5305 ± 0.0085 | 0.2460 ± 0.0104 |
| Persistencia | 0.7787 | 0.8000 | 0.3928 |

**Residuo físico (one-step, rad/s²)**

| Modelo | p | q | r |
|---|---|---|---|
| MLP | 40.85 ± 0.12 | 42.73 ± 0.14 | 27.20 ± 0.14 |
| PINN | 41.86 ± 0.12 | 43.93 ± 0.34 | 27.54 ± 0.07 |

## 2. Peso de la física γ (PINN, 100 % de los datos)

| Configuración | one-step p | one-step q | one-step r | rollout 100 (media p,q,r) | residuo (media) | Épocas |
|---|---|---|---|---|---|---|
| γ = 0.01 (3) | 0.4140 ± 0.0009 | 0.4306 ± 0.0022 | 0.2724 ± 0.0015 | 0.3833 ± 0.0059 | 37.31 ± 0.16 | 26.3 ± 1.2 |
| γ = 0.1 (5) | 0.4183 ± 0.0011 | 0.4376 ± 0.0035 | 0.2751 ± 0.0007 | 0.3969 ± 0.0055 | 37.78 ± 0.13 | 27.0 ± 1.6 |
| γ = 1.0 (3) | 0.4189 ± 0.0019 | 0.4396 ± 0.0040 | 0.2752 ± 0.0007 | 0.3916 ± 0.0078 | 37.87 ± 0.22 | 25.7 ± 1.5 |
| MLP (5) | 0.4083 ± 0.0013 | 0.4256 ± 0.0014 | 0.2717 ± 0.0014 | 0.3830 ± 0.0053 | 36.93 ± 0.09 | 54.4 ± 15.7 |

## 3. Eficiencia de datos

Entrenamiento con una fracción de los 68 vuelos (estratificada por tipo de vuelo); validación y prueba completas. Métrica: media de p, q, r.

| Datos | Vuelos | MLP one-step | MLP rollout 100 | PINN one-step | PINN rollout 100 |
|---|---|---|---|---|---|
| 10 % | 7 | 0.4020 ± 0.0122 | 0.4230 ± 0.0160 | 0.4089 ± 0.0050 | 0.4317 ± 0.0133 |
| 25 % | 18 | 0.3801 ± 0.0049 | 0.3943 ± 0.0079 | 0.3890 ± 0.0036 | 0.4025 ± 0.0062 |
| 50 % | 34 | 0.3736 ± 0.0015 | 0.3918 ± 0.0081 | 0.3822 ± 0.0016 | 0.4003 ± 0.0044 |
| 100 % | 68 | 0.3685 ± 0.0009 | 0.3830 ± 0.0053 | 0.3770 ± 0.0013 | 0.3969 ± 0.0055 |

## 4. Robustez

Viento: los 16 vuelos de prueba separados en 4 con viento y 12 sin viento. Ruido: ruido gaussiano añadido a los ángulos de entrada en la prueba one-step. La prueba no tiene vuelos con carga útil, así que la carga no se puede evaluar aquí. Métrica: media de p, q, r.

| Modelo | one-step sin viento | one-step con viento | rollout 100 sin viento | rollout 100 con viento | one-step sin ruido | ruido 0.5° | ruido 2° |
|---|---|---|---|---|---|---|---|
| MLP | 0.3232 ± 0.0008 | 0.4872 ± 0.0028 | 0.2808 ± 0.0071 | 0.6010 ± 0.0093 | 0.3685 ± 0.0009 | 0.3686 ± 0.0009 | 0.3702 ± 0.0011 |
| PINN | 0.3300 ± 0.0016 | 0.4998 ± 0.0021 | 0.3033 ± 0.0124 | 0.6031 ± 0.0174 | 0.3770 ± 0.0013 | 0.3772 ± 0.0013 | 0.3800 ± 0.0012 |

Tiempo total de entrenamiento sumado: 137 min (4 procesos en paralelo en la RTX 2060 SUPER).

## 5. Lectura de los resultados

### Respuesta a la pregunta de investigación (con la entrada de la propuesta: ángulos + PWM)

| Criterio | ¿La PINN supera a la MLP? | Evidencia |
|---|---|---|
| Precisión one-step | **No.** La MLP es mejor por ~0.01 rad/s (≈ 2.5 %) | Diferencia de ~8 desviaciones estándar entre semillas: es real, aunque pequeña |
| Precisión en rollout | **No.** Empate a 20 y 50 pasos; la MLP es mejor a 100 pasos en q y r | Las diferencias a 20/50 pasos están dentro de la variación entre semillas |
| Eficiencia de datos | **No.** La PINN es peor con 10, 25, 50 y 100 % de los datos | La brecha (~0.007–0.009 rad/s) no se cierra con menos datos. Con 10 % la PINN varía menos entre semillas (± 0.005 frente a ± 0.012), pero no es más precisa |
| Robustez al viento | **No.** Ambas se degradan igual | One-step: 0.32 → 0.49 (MLP) y 0.33 → 0.50 (PINN); rollout 100: 0.28 → 0.60 en las dos |
| Robustez al ruido en los ángulos | **Empate.** Ninguna se ve afectada | Con 2° de ruido el error sube menos de 0.003 rad/s en ambas |
| Peso de la física γ | Cuanto **menor** γ, mejor | γ = 0.01 casi iguala a la MLP; γ = 0.1 y γ = 1 son peores |

### Por qué la física no ayuda con esta entrada

1. **La red no ve la velocidad angular actual.** La entrada es [φ, θ, ψ, u]; la salida, ω en k+1.
   La física de Newton-Euler dice que ω_{k+1} ≈ ω_k + Δt·f(ω_k, τ_k). Sin ω_k en la entrada, la red
   no puede cumplir esa ecuación, así que el término físico pide algo **imposible** y solo
   estorba: la PINN se detiene antes (27 épocas frente a 54) y con peor validación.
2. **El residuo físico lo domina el error de datos.** Un error de 0.4 rad/s en ω_{k+1} dividido
   entre Δt = 0.01 s da ~40 rad/s² de residuo, tanto en la MLP como en la PINN. La PINN ni siquiera
   consigue un residuo menor que la MLP (41.9 frente a 40.9 rad/s² en p).
3. **El ruido en los ángulos casi no cambia nada**, lo que indica que las redes extraen poca
   información de los ángulos: predicen sobre todo a partir del PWM y de valores típicos de ω.
   Es otra señal de que a la entrada le falta información.
4. **Ninguna red supera a la persistencia a un paso** (0.37–0.38 frente a 0.05 rad/s de media), pero
   ambas la superan en rollout de p y q (≈ 0.40 frente a ≈ 0.72 rad/s), porque no se quedan fijas
   en el valor inicial.

### Qué cambiaría el resultado

La comparación es justa, pero la **entrada definida en la propuesta limita a las dos redes y,
sobre todo, a la PINN**. El siguiente experimento con más impacto esperado es añadir p, q, r en k a
la entrada (10 variables) o predecir el incremento ω_{k+1} − ω_k, como recomienda la documentación del
dataset. Con ω_k en la entrada, la física de Newton-Euler sí es alcanzable y la PINN podría mostrar
la ventaja que plantea la propuesta.

Limitaciones de esta batería: 3 a 5 semillas por configuración; solo 4 vuelos de prueba con viento;
ningún vuelo de prueba con carga útil.
