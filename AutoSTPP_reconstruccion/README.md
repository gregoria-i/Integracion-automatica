# Reconstrucción de la metodología AutoSTPP

## Estructura

data
|-Spatiotemporal
|   |-eartquakes_jp.npz  # datos de sismos en Japón
|   |-banales.npy  # datos de muestra del repositorio Bañales-2025
|
|-src
|   |-data
|   |   |-lightning
|   |   |    |-sliding_window.py  # Descarga,valida y separa datos t/t/v
|   |   |-data.py  # Prepara secuencias temporales y espaciotemporales para entrenar modelos.
|   |   
|   |-experiment
|       |-cli.py  # Configura para entrenar usando la GPU, lo modifiqué para ajuste automático       
|       |-run_stpp.py  # Carga modelo entrenado o entrena modelo
|
|   |-models
|   |   |-lightning
|   |   |   |-stpp.py  # (BASE) Entrena, evalúa y visualiza modelos de procesos puntuales espaciotemporales.
|
|-download.py  # Descargar los datos del artículo
|-Makefile  # Se crean comandos