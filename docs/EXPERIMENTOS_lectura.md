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
