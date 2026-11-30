# Reconstrucción de la metodología AutoSTPP

## Estructura

```text 
AutoSTPP_reconstruccion
|
|-configs
|   |- autoint_stpp.yaml  # Define semilla, entrenamiento, registro, modelo y datos
|
|-data
|   |-spatiotemporal
|       |-eartquakes_jp.npz  # datos de sismos en Japón
|       |-banales.npy  # datos de muestra del repositorio Bañales-2025
|-src
|   |-data
|   |   |-lightning
|   |   |   |-sliding_window.py  # Descarga,valida y separa datos t/t/v
|   |   |       
|   |   |-data.py  # Prepara secuencias temporales y espaciotemporales para entrenar modelos.
|   |   
|   |-experiment
|   |   |-cli.py  # Configura para entrenar usando la GPU, lo modifiqué para ajuste automático       
|   |   |-run_stpp.py  # Carga modelo entrenado o entrena modelo
|   |
|   |-models
|   |    |-lightning
|   |        |-stpp.py  # (BASE) Entrena, evalúa y visualiza modelos de p.p. espaciotemporales.
|   |
|   |-utils.py  # Amplía el límite de archivos abiertos y busca el último checkpoint
|
|-download.py  # Descargar los datos del artículo
|-Makefile  # Se crean comandos
```
