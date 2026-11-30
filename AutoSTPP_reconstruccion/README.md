# Reconstrucción de la metodología AutoSTPP

## Estructura

```text 
AutoSTPP_reconstruccion
|
|-configs
|   |- autoint_stpp_eartquakes.yaml  # Define semilla, entrenamiento, registro, modelo y datos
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
|   |   |-synthetic.py  # Genera, prepara y analiza datos sintéticos de p.p. espaciotemporales.
|   |   
|   |-experiment
|   |   |-cli.py  # Configura para entrenar usando la GPU, lo modifiqué para ajuste automático       
|   |   |-run_stpp.py  # Carga modelo entrenado o entrena modelo
|   |
|   |-integration
|   |   |-autoint.py  # Construye redes integrables (una es prodnet) y calcula intensidades mediante derivadas
|   |   
|   |-models
|   |   |-lightning
|   |       |-autoint_stpp.py  # AutoSTPP: Modela y aprende la intensidad de p.p. espaciotemporales
|   |       |-stpp.py  # (BASE) Entrena, evalúa y visualiza modelos de p.p. espaciotemporales.
|   |
|   |-visualization
|   |   |-plotter.py  # Visualiza intensidades y trayectorias espaciotemporales en 2D y 3D.
|   |
|   |-download_data.py  # Descargar los datos del artículo
|   |-utils.py  # Amplía el límite de archivos abiertos y busca el último checkpoint
|
|-Makefile  # Se crean comandos
```
