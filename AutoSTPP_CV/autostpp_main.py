"""
autostpp.py
Script with AutoSTPP class and the necessary imports for the whole process

@author: Andrea Gregorio
@date: December 2026
"""

from src.prepare import load_data
from src.cross_validation import random_thinning_cv
from src.plot import create_gif, plot_ll
from src.autoint_stpp import AutoIntSTPointProcess

import yaml

class AutoSTPP_CV:
    """
    Auto Spatio-Temporal Point Process with cross-validation
    """
    def __init__(self, csv_file, yaml_file):
        # Load csv and YAML
        self.data = load_data(csv_file)  # np.ndarray
        with open(yaml_file) as f:
            self.configs = yaml.safe_load(f)



        # CROSS-VALIDATION 
        self.results = random_thinning_cv(data=self.data, 
                                     configs=self.configs,
                                     create_model=AutoIntSTPointProcess,
                                     fit=fit)

        # BEST CONFIG
        self.best = min(self.results, key=lambda r: r['best_val_nll'])

        # PLOT METRICS OF TRAIN AND VAL
        self.ll = [[self.best['mean_train_nll'], self.best['mean_val_nll']], 
                   [self.best['mean_train_sll'], self.best['mean_val_sll']], 
                   [self.best['mean_train_tll'], self.best['mean_val_tll']]]
        
        plot_ll(self.ll)

        # FINAL TRAINNING
        self.model = train(self.data, self.best)  # with all data, or I should use thinning again and just pass train_data?
        
        # CALCULATE LAMBDA
        self.lambs = self.model.calc_lamb(st_x, st_x_cum, st_y, st_y_cum,
                                          scales, biases,
                                          self.x_range, self.y_range, self.t_range, device)

        # PLOT GIF
        fig = create_gif(self.lambs, self.x_range, self.y_range, self.t_range, history=(his_st[:, 1:], his_st[:, 0]),
                         cmax=cmax, fps=12, fn=f'AutoIntSTPP_CV.gif',)
        

if __name__=='__main__':
    csv = 'data/Muestra.csv'
    config = 'configs/autoint_stpp.yaml'
    obj = AutoSTPP_CV(csv_file=csv, config_file=config)
    