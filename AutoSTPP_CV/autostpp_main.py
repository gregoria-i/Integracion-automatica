"""
autostpp.py
Script with AutoSTPP class and the necessary imports for the whole process

@author: Andrea Gregorio
@date: December 2026
"""

from src.prepare import load_data
from src.cross_validation import random_thinning_cv
from src.plot import create_gif, plot_ll

class AutoSTPP_CV:
    """
    Auto Spatio-Temporal Point Process with cross-validation
    """
    def __init__(self, csv_file, config_file):
        self.csv_file = csv_file
        self.config_file = config_file

        self.data = load_data(self.csv)  # np.ndarray
        
        #AutoIntSTPointProcess()

        # luego debe entrenarse la red con los datos usando cross validation del tipo de AutoUQ (con thinnings distintos), 
        # para luego elegir el mejor modelo, y calcular la intensidad con los parámetros del mejor modelo,
        # y por último pasar esos valores para graficar el gif
        pass

        self.ll = [[self.nll_t, self.nll_v], [self.sll_t, self.sll_v], [self.tll_t, self.tll_v]]
        plot_ll(self.ll)

        if 'static' in self.hparams.vis_type:
            for lambs, title in zip(lambs_list, subplot_titles):
                # print(t_range)  # está imprimiendo tiempos cada .04
                fig = create_gif(lambs, x_range, y_range, t_range, history=(his_st[:, :-1], his_st[:, -1]),
                                 cmax=cmax, fps=12, fn=f'{title}.gif',)
                self.logger.experiment.track(Image(f'{title}.gif'), name=f'static-{idx}-{title}', 
                                             context={'subset': 'val'})

if __name__=='__main__':
    csv = 'data/Muestra.csv'
    config = 'configs/autoint_stpp.yaml'
    obj = AutoSTPP_CV(csv_file=csv, config_file=config)
    