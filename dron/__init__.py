"""
Paquete del modelo dinámico de actitud del PAE-X450 (MLP vs PINN).

Módulos:
    datos         carga del dataset y pares x[k], u[k] -> omega[k+1]
    fisica        Newton-Euler con giroscópico de rotores y cinemática de Euler
    modelos       arquitectura común 7-64-64-32-3 (tanh)
    entrenamiento Adam, batch 128, early stopping, pérdidas MLP y PINN
    evaluacion    one-step y rollout a 20, 50 y 100 pasos

Nota: esta carpeta se reconstruyó a partir del README, de
Explicacion_MLP_PINN_Modelo_Dinamico_Dron.pdf y de los resultados guardados
en resultados/, porque no venía en el archivo comprimido del proyecto.
"""
