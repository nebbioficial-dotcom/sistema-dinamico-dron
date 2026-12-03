@echo off
REM Plan completo de entrenamiento de la version 2 (ver docs\GUIA_V2.md).
REM Ejecutar desde "Anaconda Prompt", en la carpeta del proyecto:  entrenar_v2.bat
REM Cada paso guarda sus resultados en resultados_v2\<nombre>\ y se puede correr por separado.

call conda activate sistema-dinamico-dron
if errorlevel 1 (echo No se pudo activar el entorno sistema-dinamico-dron & exit /b 1)

echo === Paso 0: verificacion (no entrena) ===
python main_v2.py --verificar || exit /b 1

echo === Paso 1: comparacion principal, 5 semillas de MLP y PINN (gamma 0.1) ===
python main_v2.py --semillas 0 1 2 3 4 --salida principal || exit /b 1

echo === Paso 2: barrido del peso de la fisica (3 semillas) ===
python main_v2.py --modelos PINN --gamma 0.01 --semillas 0 1 2 --salida gamma_0.01 || exit /b 1
python main_v2.py --modelos PINN --gamma 1.0  --semillas 0 1 2 --salida gamma_1.0  || exit /b 1

echo === Paso 3: ablacion, PINN sin puntos de colocacion (3 semillas) ===
python main_v2.py --modelos PINN --sin-colocacion --semillas 0 1 2 --salida sin_colocacion || exit /b 1

echo === Paso 4: eficiencia de datos, 10 %% de los vuelos (3 semillas) ===
python main_v2.py --fraccion 0.1 --semillas 0 1 2 --salida datos_10 || exit /b 1

echo Listo. Resultados en resultados_v2\
