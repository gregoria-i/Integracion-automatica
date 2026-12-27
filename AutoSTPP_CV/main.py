"""
main.py
Script to execute everything with a structure that retrieves the work of Zhou-Yu, Bañales and Chartier

@author: Andrea Gregorio
@date: December 2026
"""

from src.autostpp import AutoSTPP

if __name__=='__main__':
    # initial configuration
    config_file = "configs/autoint_stpp.yaml"
    obj = AutoSTPP(config_file)

    # adjust the format of the data
    data = "data/Muestra.npy"
    obj.prepare_data(data)

    # cross-validation with thinning
    obj.CV()

    # save best model features and train again
    obj.save_best()
    obj.train_best()

    # sisualize
    obj.plot_gif()
