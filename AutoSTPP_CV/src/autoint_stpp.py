import torch
import numpy as np
from src.structures_autoint import Cuboid, SumNet, ProdNet, act_dict
from src.utils import scale_ll
from tqdm import tqdm

import pytorch_lightning as pl
# from aim import Figure, Image
from loguru import logger
from typing import Union, Optional, Callable, Any
from torch.optim.optimizer import Optimizer
from pytorch_lightning.core.optimizer import LightningOptimizer
from typing import List
# from src.plot import create_gif
from abc import abstractmethod
from src.sliding_window import SlidingWindowWrapper
from torch.utils.data import DataLoader


class BaseSTPointProcess(pl.LightningModule):
    """Spatiotemporal Point Process Model"""
    
    def __init__(
        self,
        learning_rate: float = 0.004,
        step_size: int = 20,
        gamma: float = 0.5,
        weight_decay: float = 0.0,
        name: str = 'sthp0',
        ## Visuailzation params
        start_idx: Union[int, List[int]] = 2,
        vis_bounds: List[List[float]] = None,
        nsteps: List[int] = [101, 101, 201],
        round_time: bool = True,
        max_history: int = 20,
        vis_batch_size: int = 8192,
        vis_type: List[str] = ['static']  
    ):
        """ABSTRACT Spatiotemporal Point Process Model
        
        Parameters
        ----------
        learning_rate : float, optional
            Learning rate of STPP
        step_size : int, optional
            Scheduler step size
        gamma : float, optional
            Scheduler gamma,
        weight_decay : float, optional
            Weight decay of Adam optimizer
        name: str, optional
            Name of the dataset, plot intensity if synthetic
        start_idx: Union[int, List[int]] optional
            The idx of sequence in test set to be plotted
        vis_bounds: List[List[float]], optional
            The 2x2 [[xmin, xmax], [ymin, ymax]] bounds for intensity visualization
        nsteps: List[int], optional
            The number of steps to visualize for each dimension (x, y, t)
        round_time: bool, optional
            Whether to round time range to integers between, then t_nstep will be ignored
        max_history: int, optional
            The maximum history length to truncate, ignored if trunc is False
        vis_batch_size: int, optional
            The batch size for intensity computation
        vis_type: List[str], optional
            The type of visualization, 'interactive' or 'static', can be neither or both
        """
        super().__init__()

        self.save_hyperparameters()        
        ## Input spatiotemporal X+y by sequence index
        # self.st_x = {}
        # self.st_y = {}
        # self.st_x_cum = {}
        # self.st_y_cum = {}
        
        self.scales = np.ones(3)
        self.biases = np.zeros(3)
        self.early_stop = False
        
    def on_fit_start(self):
        logger.info(f'model.dtype: {self.dtype}')
        logger.info(self)
        self.project()

    def optimizer_step(
        self, 
        epoch: int, 
        batch_idx: int, 
        optimizer: Union[Optimizer, LightningOptimizer], 
        optimizer_closure: Optional[Callable[[], Any]] = None
    ) -> None:
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self.project()
        
    # def calc_norm(self, st_x, st_x_cum):
    #     st_x_cum = st_x_cum.clone().detach().cpu()
    #     st_x = st_x.detach().cpu()
    #     st_x_cum[:, :, 0] = torch.tensor(np.diff(st_x_cum[:, :, 0].numpy(), axis=1, prepend=0))
    #     self.scales = (st_x_cum[0, 2, :] - st_x_cum[0, 1, :]) / (st_x[0, 2, :] - st_x[0, 1, :])
    #     self.scales = self.scales.numpy()
    #     self.biases = st_x_cum[0, 2, :] - st_x[0, 2, :] * self.scales
    #     self.biases = self.biases.numpy()

    def training_step(self, batch, batch_idx):
        st_x, st_y, _, _, _ = batch
        nll, sll, tll = self(st_x, st_y)
        
        # if type(self.scales) is list:
        #     self.calc_norm(st_x, st_x_cum)
        nll_scaled, sll_scaled, tll_scaled = scale_ll(None, nll, sll, tll, self.scales)
        
        if torch.isnan(nll) and not self.early_stop:
            logger.error("Numerical error, quiting...")
            self.early_stop = True
            
        self.log('train_nll', nll_scaled.item(), on_step=False, on_epoch=True)  # for each epoch
        self.log('train_sll', sll_scaled.item(), on_step=False, on_epoch=True)
        self.log('train_tll', tll_scaled.item(), on_step=False, on_epoch=True)
        return nll

    def validation_step(self, batch, batch_idx):
        st_x, st_y, _, _, _ = batch
        nll, sll, tll = self(st_x, st_y)
        
        # if type(self.scales) is list:
        #     self.calc_norm(st_x, st_x_cum)
        nll_scaled, sll_scaled, tll_scaled = scale_ll(None, nll, sll, tll, self.scales)
            
        self.log('val_nll', nll_scaled.item(), on_step=False, on_epoch=True)  # for each epoch
        self.log('val_sll', sll_scaled.item(), on_step=False, on_epoch=True)  # for each epoch
        self.log('val_tll', tll_scaled.item(), on_step=False, on_epoch=True)  # for each epoch

        # st_x_dict = {}
        # st_y_dict = {}
        # st_x_cum_dict = {}
        # st_y_cum_dict = {}
        # 
        # indices = loc[0].unique()  # All sequence indices in this batch
        # for idx in indices:
        #     idx = idx.item()
        #     mask = loc[0] == idx
        #     st_x_dict[idx] = st_x[mask]
        #     st_y_dict[idx] = st_y[mask]
        #     st_x_cum_dict[idx] = st_x_cum[mask]
        #     st_y_cum_dict[idx] = st_y_cum[mask]
            
        return nll   # {
            # 'loss': nll,
            # 'st_x': st_x_dict,
            # 'st_y': st_y_dict,
            # 'st_x_cum': st_x_cum_dict,
            # 'st_y_cum': st_y_cum_dict
        #  }
    
    def on_train_batch_start(self, batch, batch_idx):
        if self.early_stop:
            return -1
        
    # def on_validation_batch_end(
    #     self, 
    #     outputs: Optional[Any], 
    #     batch: Any, 
    #     batch_idx: int, 
    #     dataloader_idx: int = 0
    # ) -> None:
    #     if self.trainer.state.fn != "validate":
    #         return
    #     
    #     indices = outputs['st_x'].keys()
    #     
    #     for idx in indices: 
    #         if idx not in self.st_x:
    #             self.st_x[idx] = []
    #             self.st_y[idx] = []
    #             self.st_x_cum[idx] = []
    #             self.st_y_cum[idx] = []
    #         
    #         self.st_x[idx].append(outputs['st_x'][idx])
    #         self.st_y[idx].append(outputs['st_y'][idx])
    #         self.st_x_cum[idx].append(outputs['st_x_cum'][idx])
    #         self.st_y_cum[idx].append(outputs['st_y_cum'][idx])
        
    # def on_validation_epoch_end(self):
    #     if self.trainer.state.fn != "validate" or not self.st_x:
    #         return
        
    #     device = self.st_x[0][0].device
    #     indices = self.st_x.keys()
    #     hessians = []
    #     maes = []
        
    #     if type(self.hparams.start_idx) is int:
    #         start_idx = [self.hparams.start_idx]
    #     else:
    #         start_idx = self.hparams.start_idx
        
    #     if min(start_idx) > max(indices):
    #         logger.critical("No sequence to plot! The maximum start_idx is %d" % max(indices))
            
    #     ############## Loading synthetic dataset ##############
    #     x_nstep, y_nstep, t_nstep = self.hparams.nsteps
    #     synt, T, cmax, bounds = load_synt(self.hparams.name, x_nstep, y_nstep)
    #     # synt = None
    #     # T = 0
        
    #     # For each ST sequences
    #     for idx in indices:
    #         if synt is None and idx not in start_idx:
    #             continue  # Skip if not the idx to plot
            
    #         ## Stack ST inputs
    #         st_x = torch.cat(self.st_x[idx], 0).cpu()
    #         st_y = torch.cat(self.st_y[idx], 0).cpu()
    #         st_x_cum = torch.cat(self.st_x_cum[idx], 0).cpu()
    #         st_y_cum = torch.cat(self.st_y_cum[idx], 0).cpu()
            
    #         scales = self.scales
    #         biases = self.biases
            
    #         ############## Calculate synthetic intensity ##############
    #         his_st = st_y_cum.squeeze(1).detach().clone().cpu().numpy()
    #         his_st[:, -1] += idx * T
            
    #         t_start = 0.0 # his_st[0, -1]
    #         t_end = his_st[-1, -1]
    #         logger.info(f'Intensity time range : {t_start} ~ {t_end}')
            
    #         ## Round time ranges to nearest decimals
    #         if self.hparams.round_time:
    #             t_start = float(round(t_start))
    #             t_end = float(round(t_end))
    #             t_num = int(t_end - t_start) + 1
    #             if synt is None:
    #                 t_num = (t_num - 1) * (t_nstep // t_num) + 1
    #         else:
    #             t_num = t_nstep
    #         t_range = torch.linspace(t_start, t_end, t_num)
    #         print(t_start, t_end, t_num)  # 7.0, 10.0, 76
    #         print(t_range)  # está imprimiendo tiempos cada .04
            
    #         if self.hparams.vis_bounds is not None:
    #             ## Normalize space
    #             [x_min, x_max], [y_min, y_max] = self.hparams.vis_bounds
    #             bounds = {
    #                 "x_min": x_min,
    #                 "x_max": x_max,
    #                 "y_min": y_min,
    #                 "y_max": y_max
    #             }
                    
    #         if synt is not None:
    #             lambs_gt, x_range, y_range, t_range = synt.get_lamb_st(x_num=x_nstep, y_num=y_nstep, 
    #                                                                    t_num=t_num, t_start=t_start, t_end=t_end,
    #                                                                    **bounds)
    #             ## Normalize range
    #             t_range -= idx * T
    #             x_range = (torch.Tensor(x_range) - biases[0]) / scales[0]
    #             y_range = (torch.Tensor(y_range) - biases[1]) / scales[1]
    #         else:
    #             ## Normalized range
    #             lambs_gt = None
    #             x_range = torch.linspace(0.0, 1.0, x_nstep)
    #             y_range = torch.linspace(0.0, 1.0, y_nstep)
        
    #         ############## Calculate model intensity ##############
    #         lambs = self.calc_lamb(st_x, st_x_cum, st_y, st_y_cum, scales, biases,
    #                                x_range, y_range, t_range, device)
    #         ################### Compute Hessian ###################
    #         if synt is not None:
    #             for p, q in zip(lambs, lambs_gt):
    #                 p = p.flatten() / p.sum()
    #                 q = q.flatten() / q.sum()
    #                 dist = np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2)
    #                 hessians.append(dist)
            
    #         #################### Compute λ MAE ####################
    #         if synt is not None:
    #             for p, q in zip(lambs, lambs_gt):
    #                 lamb_t = np.sum(p) / x_nstep / y_nstep
    #                 lamb_t_gt = np.sum(q) / x_nstep / y_nstep
    #                 maes.append(abs(lamb_t - lamb_t_gt))
                    
    #         ###################### Plotting #######################
    #         if idx not in start_idx:
    #             continue  # Skip if not the idx to plot
            
    #         ## Denormalize
    #         x_range = x_range.numpy() * scales[0] + biases[0]
    #         y_range = y_range.numpy() * scales[1] + biases[1]
    #         his_st[:, -1] -= idx * T
            
    #         if cmax is None:
    #             if lambs_gt is not None:
    #                 cmax = np.array([lambs_gt, lambs]).max()
    #             else:
    #                 cmax = np.array(lambs).max()
            
    #         if synt is not None:
    #             lambs_list = [lambs_gt, lambs]
    #             subplot_titles = ['Ground Truth', type(self).__name__]
    #         else:
    #             lambs_list = [lambs]
    #             subplot_titles = [type(self).__name__]
            
    #         if 'static' in self.hparams.vis_type:
    #             for lambs, title in zip(lambs_list, subplot_titles):
    #                 # print(t_range)  # está imprimiendo tiempos cada .04
    #                 fig = create_gif(lambs, x_range, y_range, t_range, history=(his_st[:, :-1], his_st[:, -1]),
    #                                          cmax=cmax, fps=12, fn=f'{title}.gif',)
    #                 self.logger.experiment.track(Image(f'{title}.gif'), name=f'static-{idx}-{title}', 
    #                                              context={'subset': 'val'})

    #     if synt is not None:
    #         hessian = np.mean(hessians)
    #         mae = np.mean(maes)
    #         logger.info(f'λt Mean Absolute Error: {mae}')
    #         logger.info(f'Hessian distance: {hessian}')
    #         self.log('lamb_mae', mae)
    #         self.log('hessian', hessian)
    
    @abstractmethod
    def calc_lamb(self, st_x, st_x_cum, st_y, st_y_cum, scales, biases,
                  x_range, y_range, t_range, device):
        """Computing the intensity function over 3D [t, x, y] samples

        Parameters
        ----------
        st_x : torch.Tensor
            Normalized spatiotemporal sliding windows, N events, delta-time
        st_x_cum : torch.Tensor
            Normalized spatiotemporal sliding window, 1 event, delta-time
        st_y : torch.Tensor
            Spatiotemporal sliding window, N events, cumulative-time
        st_y_cum : torch.Tensor
            Spatiotemporal sliding window, 1 event, cumulative-time
        scales : np.ndarray
            Normalization scales
        biases : np.ndarray
            Normalization biases
        x_range : torch.Tensor
            Normalized x range for intensity calculation
        y_range : torch.Tensor
            Normalized y range for intensity calculation
        t_range : torch.Tensor
            Unscaled & 0-shifted t range for intensity calculation
        device : torch.device
        """
        pass

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), 
                                     lr=self.hparams.learning_rate,
                                     weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.hparams.step_size, 
                                                    gamma=self.hparams.gamma)
        return [optimizer], [scheduler]


class AutoIntSTPointProcess(BaseSTPointProcess):
    
    def __init__(
        self, 
        n_prodnet: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        activation: str = 'tanh',
        bias: bool = True,
        trunc: bool = False,
        **kwargs  # for BaseSTPointProcess
    ) -> None:
        """AutoInt Point Process

        Parameters
        ----------
        n_prodnet : int
            Number of ProdNet layers in the Cuboid L and M
            Increasing number of ProdNet improves model expressiveness at the cost of training time
        num_layers : int
            Number of layers in each ProdNet component
        hidden_size : int
            Hidden size of each ProdNet component
        activation : str
            Activation function of each ProdNet component
        bias : bool
            Whether to use bias in each ProdNet component
        trunc: bool, optional
            Whether to truncate the history for intensity computation
        """ 
        super().__init__(**kwargs)
        self.save_hyperparameters()
        self.create()
        
    def create(self):
        """
        Create the model
        """
        act = act_dict[self.hparams.activation]
        L_prod_nets = [ProdNet(out_dim=1, bias=self.hparams.bias, neg=True, activation=act, 
                               num_layers=self.hparams.num_layers, 
                               hidden_size=self.hparams.hidden_size) for _ in range(self.hparams.n_prodnet)]
        M_prod_nets = [ProdNet(out_dim=1, bias=self.hparams.bias, activation=act, 
                               num_layers=self.hparams.num_layers,
                               hidden_size=self.hparams.hidden_size) for _ in range(self.hparams.n_prodnet)]
        cuboid = Cuboid(L=SumNet(*L_prod_nets), M=SumNet(*M_prod_nets))
        
        # log background intensity
        self.background = torch.nn.Parameter(torch.ones(1))
        # ∫_0^t λ
        self.F = cuboid
        
    def project(self):
        """
        Employ non-negative constraint
        """
        self.F.project()
        
    def forward(self, st_x, st_y):
        """
        Calculate NLL for a batch of sliding windows

        :param st_x: [batch, seq_len, 3], the event timings
        :param st_y: [batch, 1, 3], the time to forecast
        :return: nll: scalar, the average negative log likelihood
        """
        # Calculate spatiotemporal distance to previous events
        t_x_cum = torch.cumsum(st_x[..., 0], -1)  # [batch, seq_len]
        t_diff = t_x_cum[:, -1:] - t_x_cum + st_y[..., -1:, 0]  # [batch, seq_len]

        if not torch.all(t_diff >= 0):
            idx = torch.argmin(t_diff)
            logger.debug(t_diff[idx // t_diff.shape[1]])
            raise ValueError('Negative time difference.')

        s_x = st_x[..., 1:]
        s_y = st_y[..., 1:]
        s_diff = s_y - s_x   # [batch, seq_len, 2]
        st_diff = torch.cat([t_diff.unsqueeze(-1), s_diff], -1)

        ########## Calculate intensity ############
        # [batch, seq_len]
        batch, seq_len, _ = st_diff.shape
        lambs = self.F.forward(st_diff.view(-1, 3)).view([batch, seq_len])
        
        # Sum up all events' influence
        lambs_sum = torch.sum(lambs, -1) + torch.exp(self.background)
        
        ########## Calculate temporal intensity ############
        # [batch, seq_len]
        lamb_t = self.F.lamb_t_stpp(s_x.reshape(-1, 2), 
                                    t_diff.view(-1, 1)).view([batch, seq_len])
        lamb_t = torch.sum(lamb_t, -1) + torch.exp(self.background)  # sum up all events' influence

        ######### Calculate integral intensity ##########
        # [batch, seq_len]
        # cumulative intensity of every event
        lamb_ints = self.F.int_lamb_stpp(s_x.reshape(-1, 2), (t_x_cum[:, -1:] - t_x_cum).view(-1, 1),
                                         t_diff.view(-1, 1)).view([batch, seq_len])
        # lamb_ints = torch.where(lamb_ints >= 0, lamb_ints, torch.zeros_like(lamb_ints))

        ######### Calculate loss ########
        lamb_ints = torch.sum(lamb_ints, -1)
        background_int = st_y[..., -1, 0] * torch.exp(self.background)
        lamb_ints += background_int  # Add background intensities' integral

        tll = torch.log(lamb_t).mean() - lamb_ints.mean()
        ll = torch.log(lambs_sum).mean() - lamb_ints.mean()

        ######### Debugging numerical error ########
        if not torch.all(lambs_sum > 0):
            idx = torch.argmax(torch.isnan(torch.log(lambs_sum)).float())
            logger.debug(idx)
            logger.debug(t_diff[idx])
            logger.debug(lambs[idx])
            logger.debug(torch.sum(lambs[idx]))
            logger.debug(torch.log(torch.sum(lambs[idx])))
            logger.debug(lambs_sum)
            logger.debug(torch.log(lambs_sum))
            logger.debug('-' * 79)
            raise ValueError('Negative intensities.')

        if not torch.all(lamb_t > 0):    
            raise ValueError('Negative temporal intensities.')
        
        sll = ll - tll
        return -ll, sll, tll

    @torch.no_grad()
    def calc_lamb(self, st_x, st_x_cum, st_y, st_y_cum, scales, biases,
                  x_range, y_range, t_range, device):
        """\lambda(x,y,t)"""
        # s_grids = torch.stack(torch.meshgrid(x_range, y_range, indexing='ij'), dim=-1).view(-1, 2).to(device)
        X, Y = torch.meshgrid(x_range, y_range, indexing='ij')
        s_grids = torch.stack((X, Y), dim=-1)
        s_grids = lista_p_grid = s_grids.view(-1,2) # acomodar en listas de 2 elementos
        s_grids = lista_p_grid.to(device)

        backgrounds = self.calc_background(s_grids)  # (mu) no usa s-grids

        if type(backgrounds) is torch.Tensor:  # no debería usarse porque por .item() debería ser un float
            backgrounds = backgrounds.reshape(len(x_range), len(y_range)).cpu().detach().numpy()  # numpy array

        ## Convert to history
        his_st_cum = torch.vstack((st_x_cum[0], st_y_cum.reshape(-1, 3))).detach().cpu().numpy()

        lambs = []  # para guardar las intensidades
        for t in tqdm(t_range):  # por cada tiempo en el rango de tiempo (que tendrá una barra)
            tiempos_hist = his_st_cum[:, 0]  # selecciona todas las filas de la historia, menos la última, y solo toma la última columna (la de tiempos)
            i = sum(tiempos_hist <= t.item()) - 1  # número de tiempos que son menores a t - 1 para hacerlo coincidir con índices python

            if i == -1:  # Si no ha ocurrido ningún evento antes
                lamb = np.ones((len(x_range), len(y_range)))  # matriz de tamaño (x_range)x(y_range)
                lamb = lamb * backgrounds  # inicia con la intensidad de fondo
                
            else:
                his_st_cum_ = his_st_cum[:i + 1]  # historial hasta el tiempo t por índice
                his_st_cum_ = torch.tensor(his_st_cum_).float().to(device) 

                # st_x__ = st_x[:i + 1, 0].to(device)   # History events (scaled)
                st_x_ = his_st_cum_.clone()  # para no modificar hist_st_cum_

                # Sustitución de tiempos de ocurrencia por tiempos interevento
                tiempos = st_x_[:, 0]
                delta_tiempos = torch.diff(tiempos)
                st_x_[1:, 0] = delta_tiempos

                biases_tensor = torch.tensor(biases, dtype=st_x_.dtype, device=device)
                scales_tensor = torch.tensor(scales, dtype=st_x_.dtype, device=device)
                st_x_ = (st_x_ - biases_tensor) / scales_tensor  # tensor de (historial - errores) escalado

                if self.hparams.trunc:  # Solo considera un número definido de eventos que todavía afectan en la intensidad
                    his_st_cum_ = his_st_cum_[-self.hparams.max_history:]
                    st_x_ = st_x_[-self.hparams.max_history:]

                # DIFERENCIAS ESPACIALES
                # transponer las coordenadas del grid, agregar una dimensión con el unsqueeze
                # transponer las coordenadas del historial, agregar una dimensión
                s_diff = s_grids.T.unsqueeze(-1) - st_x_[:, 1:].T.unsqueeze(-2)  
                s_diff = s_diff.permute([1, 2, 0])  # [len(s_grids), len(his_st_cum_), 2]

                # DIFERENCIAS TEMPORALES
                t_diff = t - his_st_cum_[:, 0]  
                t_diff = torch.stack([t_diff] * len(s_grids), dim=0).unsqueeze(-1)  # [len(s_grids), len(his_st_cum_), 1]
                t_diff = t_diff / scales[0]  # se escala también

                # DIFERENCIAS ESPACIO TEMPORALES
                st_diff = torch.cat((t_diff, s_diff), -1) 
                st_diff = st_diff.view(-1, 3)  # acomodar en listas de 3 elementos

                lamb = []
                batch_size = self.hparams.vis_batch_size

                for b in range(0, len(st_diff), batch_size):
                    # lamb.append(self.calc_f(st_diff[i:i + batch_size]).cpu().detach().numpy())
                    st_batch = st_diff[b:b + batch_size]
                    f_batch = self.calc_f(st_batch)
                    f_batch = f_batch.cpu().detach().numpy()
                    lamb.append(f_batch)

                lamb = np.concatenate(lamb, 0)
                lamb = lamb.reshape(len(s_grids), -1)
                lamb = lamb.sum(-1).reshape(len(x_range), len(y_range))
                lamb += backgrounds  # se le suma la intensidad de fondo hasta este punto
            
            lamb = lamb / np.prod(scales)  # intensidad en el espacio original
            print(f"t = {t}")
            print(lamb)
            lambs.append(lamb)
       
        return np.array(lambs)  # regresa el arreglo con las intensidades
    
    def calc_f(self, st_diff):
        return self.F.forward(st_diff)

    def calc_background(self, s_grids):
        return torch.exp(self.background).item()

class LLHistory(pl.Callback):

    def __init__(self):
        self.history = {
            "epoch": [],
            "train_nll": [],
            "train_sll": [],
            "train_tll": [],
            "val_nll": [],
            "val_sll": [],
            "val_tll": []
        }

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics

        self.history["epoch"].append(trainer.current_epoch + 1)

        for key in self.history:
            if key == "epoch":
                continue

            if key in metrics:
                self.history[key].append(metrics[key].detach().cpu().item())

def fit(model, data_train, data_val=None,
        epochs=50, batch_size=128, weight_decay=None,
        lookback=20, accelerator="cpu"):

    ########## Create sliding windows ##########

    if len(data_train) <= lookback:
        raise ValueError("Not enough training events.")

    sliding_train = SlidingWindowWrapper(
        [data_train],
        lookback=lookback,
        normalized=True,
        device="cpu"
    )

    model.scales = (sliding_train.max - sliding_train.min).cpu().numpy()
    model.biases = sliding_train.min.cpu().numpy()

    if weight_decay is not None:
        model.hparams.weight_decay = weight_decay

    ########## Create DataLoaders ##########

    train_loader = DataLoader(
        sliding_train,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = None

    if data_val is not None:

        if len(data_val) <= lookback:
            raise ValueError("Not enough validation events.")

        sliding_val = SlidingWindowWrapper(
            [data_val],
            lookback=lookback,
            normalized=True,
            min=sliding_train.min,
            max=sliding_train.max,
            device="cpu"
        )

        val_loader = DataLoader(
            sliding_val,
            batch_size=batch_size,
            shuffle=False
        )

    ########## Train the model ##########

    history = LLHistory()

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        callbacks=[history]
    )

    trainer.fit(model, train_loader, val_loader)

    return history.history
