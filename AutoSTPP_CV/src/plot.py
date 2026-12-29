"""
plot.py

inverse_transform and create_gif from AutoInt repository
plot_ll to visualize nll, sll, tll of the best model
"""

from loguru import logger
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from tqdm.auto import tqdm
from rose_colormap import rose_vivid

def inverse_transform(x_range, y_range, t_range, scaler):
    """
    t_range, x_range, y_range : 1D array of any length
    """
    # Inverse transform the data
    temp = np.zeros((len(x_range), 3))
    temp[:, 1] = x_range
    x_range = scaler.inverse_transform(temp)[:, 1]

    temp = np.zeros((len(y_range), 3))
    temp[:, 2] = y_range
    y_range = scaler.inverse_transform(temp)[:, 2]

    temp = np.zeros((len(t_range), 3))
    temp[:, 0] = t_range
    t_range = scaler.inverse_transform(temp)[:, 0]

    return x_range, y_range, t_range

def create_gif(lambs, x_range, y_range, t_range, fps, scaler=None, cmin=None, cmax=None,
                       history=None, decay=0.3, base_size=300, cmap=rose_vivid, fn='result.mp4'):
    """
    The result could be saved as file with command `ani.save('file_name.mp4', writer='ffmpeg', fps=fps)`
                                        or command `ani.save('file_name.gif', writer='imagemagick', fps=fps)`

    :param lambs: list, len(lambs) = len(t_range), element: [len(x_range), len(y_range)]
    :param fps: # frame per sec
    :param fn: file_name
    """
    if type(t_range) is torch.Tensor:
        t_range = t_range.detach().cpu().numpy() 
    # Inverse transform the range to the actual scale
    if scaler is not None:
        x_range, y_range, t_range = inverse_transform(x_range, y_range, t_range, scaler)

    if cmin is None:
        cmin = 0
    if cmax == "outlier":
        cmax = np.max([np.max(lamb_st) for lamb_st in lambs])
    if cmax is None:
        cmax = np.max(lambs)
    logger.debug(f'Inferred cmax: {cmax}')

    grid_x, grid_y = np.meshgrid(x_range, y_range, indexing='ij')

    frn = len(t_range)  # frame number of the animation

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111, xlabel='x', ylabel='y',
                         title='Spatio-temporal Conditional Intensity')
    ax.set_box_aspect(1)
    ax.title.set_position([.5, .95])
    text = ax.text(min(x_range), min(y_range), "t={:.2f}".format(t_range[0]), fontsize=10)
    plot = [ax.pcolormesh(grid_x, grid_y, lambs[0], cmap=cmap, vmin=cmin, vmax=cmax)]  # Para ajustar la misma escala en cada imagen del gif

    fig.colorbar(plot[0], ax=ax, pad=0.1, label='λ')

    if history is not None:
        his_s, his_t = history
        plat = ax.plot(grid_x, grid_y, color='white', alpha=0.2)
        points = ax.scatter([], [], color='black')  # add locations
        plot.append(plat)
        plot.append(points)

    pbar = tqdm(total=frn + 2)

    def update_plot(frame_number):
        t = t_range[frame_number]
        plot[0].set_array(lambs[frame_number].ravel())  # solo cambiamos el arreglo de intensidades
        text.set_text('t={:.2f}'.format(t))

        if history is not None:
            mask = np.logical_and(his_t < t, his_t >= t_range[0])
            locs = his_s[mask]
            times = his_t[mask]
            sizes = np.exp((times - t) * decay) * base_size
            plot[2].remove()
            plot[2] = ax.scatter(locs[:, 0], locs[:, 1], c='white', s=sizes, marker='x')

        pbar.update()

    ani = animation.FuncAnimation(fig, update_plot, frn, interval=1000 / fps)
    ani.save(fn, writer='ffmpeg', fps=fps)
    return ani

def plot_ll(ll):
    """
    ll: Must be [[self.nll_t, self.nll_v], [self.sll_t, self.sll_v], [self.tll_t, self.tll_v]]
    """
    titles = ["NLL", "SLL", "TLL"]
    fig, ax = plt.subplots(1,3, figsize=(15, 8))
    for i in range(3):
        ax[i].plot(range(1, len(ll[i][0]) + 1), ll[i][0], label="Train", color="#A8A8A8FF")
        ax[i].plot(range(1, len(ll[i][1]) + 1), ll[i][1], label="Validation", color="#EA3680")
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("Epoch")
        ax[i].set_ylabel(titles[i])
        ax[i].grid()
        ax[i].legend()

    plt.show()
