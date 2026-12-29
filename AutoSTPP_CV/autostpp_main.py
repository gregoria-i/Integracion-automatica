"""
autostpp.py
Script with AutoSTPP class and the necessary imports for the whole process

@author: Andrea Gregorio
@date: December 2026
"""

from src.prepare import load_data
from src.cross_validation import random_thinning_cv
from src.plot import create_gif, plot_ll
from src.autoint_stpp import AutoIntSTPointProcess, fit
from src.sliding_window import SlidingWindowWrapper

import torch
import yaml
import numpy as np

class AutoSTPP_CV:
    """
    Auto Spatio-Temporal Point Process with cross-validation
    """
    def __init__(self, csv_file, yaml_file):
        # Load csv and YAML
        self.data = load_data(csv_file)  # np.ndarray
        with open(yaml_file) as f:
            self.params = yaml.safe_load(f)

        self.configs = []
        for conf in self.params['configs']:
            temp = dict(self.params['model'], **conf)
            self.configs.append(temp)

        # CROSS-VALIDATION 
        self.results = random_thinning_cv(data=self.data, 
                                          configs=self.configs,
                                          create_model=AutoIntSTPointProcess,
                                          fit=fit,
                                          n_splits=self.params['cross_validation']['n_splits'],
                                          p=self.params['cross_validation']['p'],
                                          seed=self.params['seed_everything'],
                                          epochs=self.params['trainer']['max_epochs'],
                                          batch_size=self.params['data']['batch_size'],
                                          lookback=self.params['data']['lookback'],
                                          accelerator=self.params['trainer']['accelerator'])

        # BEST CONFIG
        self.best = min(self.results, key=lambda r: r['best_val_nll'])

        # PLOT METRICS OF TRAIN AND VAL
        self.ll = [[self.best['mean_train_nll'], self.best['mean_val_nll']], 
                   [self.best['mean_train_sll'], self.best['mean_val_sll']], 
                   [self.best['mean_train_tll'], self.best['mean_val_tll']]]
        
        plot_ll(self.ll)

        # FINAL TRAINNING
        torch.manual_seed(self.params["seed_everything"])

        self.model = AutoIntSTPointProcess(**self.best["config"])

        self.final_history = fit(self.model,
                                 self.data,
                                 epochs=self.best["best_epoch"],
                                 batch_size=self.params["data"]["batch_size"],
                                 lookback=self.params["data"]["lookback"],
                                 accelerator=self.params["trainer"]["accelerator"])
        
        # CALCULATE LAMBDA (on_validation_epoch_end-sliding windows)
        device = self.model.device
        scales = self.model.scales
        biases = self.model.biases

        sliding = SlidingWindowWrapper(
            [self.data],
            lookback=self.params["data"]["lookback"],
            normalized=True,
            min=torch.tensor(biases).float(),
            max=torch.tensor(biases + scales).float(),
            device="cpu"
        )

        st_x = sliding.st_X
        st_y = sliding.st_Y
        st_x_cum = sliding.st_X_cum
        st_y_cum = sliding.st_Y_cum

        t_nstep, x_nstep, y_nstep = self.model.hparams.nsteps

        his_st = self.data

        t_start = 0.0
        t_end = float(his_st[-1, 0])

        self.t_range = torch.linspace(t_start, t_end, t_nstep)

        # Normalized range
        self.x_range = torch.linspace(0.0, 1.0, x_nstep)
        self.y_range = torch.linspace(0.0, 1.0, y_nstep)

        self.model.eval()

        self.lambs = self.model.calc_lamb(st_x, st_x_cum, st_y, st_y_cum,
                                          scales, biases,
                                          self.x_range, self.y_range, self.t_range, device)

        self.x_range = self.x_range.numpy() * scales[1] + biases[1]
        self.y_range = self.y_range.numpy() * scales[2] + biases[2]

        cmax = np.max(self.lambs)

        # PLOT GIF
        fig = create_gif(self.lambs, self.x_range, self.y_range, self.t_range, history=(his_st[:, 1:], his_st[:, 0]),
                         cmax=cmax, fps=12, fn=f'AutoIntSTPP_CV.gif',)
        

if __name__=='__main__':
    csv = 'data/Muestra.csv'
    config_yaml = 'configs/autoint_stpp_modificado.yaml'
    obj = AutoSTPP_CV(csv_file=csv, yaml_file=config_yaml)
    