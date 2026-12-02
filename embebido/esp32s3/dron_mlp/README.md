# MLP del F450 en ESP32-S3 (Arduino IDE)

Sketch `dron_mlp/` con la misma red que el STM32 (`embebido/modelo_dron.c`).

## Cargar en Arduino IDE

1. Instalar el paquete **esp32** de Espressif (Gestor de tarjetas).
2. Herramientas → Placa: **ESP32S3 Dev Module**. Si usas el puerto USB nativo del S3, activa **USB CDC On Boot: Enabled**.
3. Abrir `dron_mlp/dron_mlp.ino`. Los archivos `modelo_dron.c` y `modelo_dron.h` deben estar en la misma carpeta.
4. Subir y abrir el monitor serie a **115200 baudios**.

## Qué verás

- Validación contra la salida de PyTorch (error esperado < 1e-3 rad/s).
- Tiempo medio de inferencia en microsegundos (media de 2000 repeticiones).
- Después, envía por el monitor una línea con 7 números:

```
0.0 0.0 -2.57785 0.5911 0.62255 0.6403 0.58013
```

Respuesta: `p, q, r` en rad/s y el tiempo de esa inferencia.

## Notas

- Entrada: ángulos en rad; PWM normalizado `(pwm − 1000)/1000`.
- Si cambias el modelo, vuelve a ejecutar `python embebido/exportar_c.py` y copia `modelo_dron.c/.h` aquí.
- La compilación se comprobó en el host con una cabecera simulada de Arduino; el tiempo real debe medirse en la placa.
