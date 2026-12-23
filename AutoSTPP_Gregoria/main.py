
from src.autostpp import AutoSTPP

if __name__=='__main__':
    # crear la red con la configuración inicial
    config_file = "configs/autoint_stpp.yaml"
    obj = AutoSTPP(config_file)

    # adjust the format of the data
    data = "data/Muestra.npy"
    obj.prepare_data(data)

    # cross-validation with thinning
    obj.CV()

    # Save best model features and train again
    obj.save_best()
    obj.train_best()

    # Visualize
    obj.plot()
