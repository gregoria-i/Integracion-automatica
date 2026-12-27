"""
autostpp.py
Script with AutoSTPP class and the necessary imports for the whole process

@author: Andrea Gregorio
@date: December 2026
"""

from prepare import load_data, thinning
from plot import create_gif, plot_ll
import numpy as np  # prov

class AutoSTPP:
    def __init__(self, csv_file, config_file):
        self.csv_file = csv_file
        self.config_file = config_file

        # self.prepare_data()
        # self.create_nn()
        self.plot_error()

    def prepare_data(self):
        self.data = load_data(self.csv)  # np.ndarray
        
    def create_nn(self):
        #AutoIntSTPointProcess()

        # luego debe entrenarse la red con los datos usando cross validation del tipo de AutoUQ (con thinnings distintos), 
        # para luego elegir el mejor modelo, y calcular la intensidad con los parámetros del mejor modelo,
        # y por último pasar esos valores para graficar el gif
        pass

    def plot_error(self):
        nll_t = np.random.exponential(1.5,10)  # prov
        nll_v = np.random.exponential(1.2,10)  # prov
        sll_t = np.random.exponential(2.5,10)  # prov
        sll_v = np.random.exponential(2.2,10)  # prov
        tll_t = np.random.exponential(3.5,10)  # prov
        tll_v = np.random.exponential(3.2,10)  # prov

        ll = [[nll_t, nll_v], [sll_t, sll_v], [tll_t, tll_v]]
        plot_ll(ll)

    def plot_gif(self):
        # create_gif(self.lambs, x_range, y_range, t_range, fps, scaler=None, cmin=None, cmax=None,
        #                history=None, decay=0.3, base_size=300, cmap=rose_vivid_matplotlib, fn='result.mp4')
        pass

if __name__=='__main__':
    csv = 'data/Muestra.csv'
    config = 'configs/autoint_stpp.yaml'
    obj = AutoSTPP(csv_file=csv, config_file=config)