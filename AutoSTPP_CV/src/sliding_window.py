# from tqdm.auto import trange

import numpy as np

import torch
# from torch.nn.utils.rnn import pad_sequence
# from torch.utils.data import Dataset
# import inspect

from copy import deepcopy


class SlidingWindowWrapper(torch.utils.data.Dataset):
    """
    Wrap data of a spatiotemporal point process
    """

    def __init__(self, seqs, lookback=20, lookahead=1, normalized=False, min=None, max=None, 
                 device="cpu"):
        """
        Take a batch of sequences, applying sliding window to each of it to create a
        fixed length dataset.
        
        st_X: torch.tensor, [N, lookback, 3]
        st_Y: torch.tensor, [N, lookahead, 3]

        :param seqs: a list of sequences of np shape [N, 3], time is the first dimension
        """
        self.seqs_cum = seqs
        self.seqs = deepcopy(self.seqs_cum)  # Crea copia independiente y completa de los datos
        for i, seq in enumerate(self.seqs):
            self.seqs[i][:, 0] = np.diff(seq[:, 0], axis=0, prepend=0)  # los tiempos deben estar ordenados
                                                                        # y luego esto calcula las diferencias
                                                                        # entre tiempos consecutivos
        self.st_X = []  # Aquí es dondé se almacenarán las ventanas
        self.st_Y = []
        self.st_X_cum = []
        self.st_Y_cum = []
        self.indices = []

        # Create normalizer
        if normalized and (min is None or max is None):
            temp = np.vstack(self.seqs)
            self.min = torch.tensor(np.min(temp, 0)).float().to(device)
            self.max = torch.tensor(np.max(temp, 0)).float().to(device)
            self.min[0] = 0.0
        elif normalized:
            self.min = min
            self.max = max


        for seq_i, (seq, seq_cum) in enumerate(zip(self.seqs, self.seqs_cum)):
            for i in range(lookback, len(seq) + 1 - lookahead):
                self.st_X_cum.append(seq_cum[i - lookback: i])
                self.st_Y_cum.append(seq_cum[i: i + lookahead])

                self.st_X.append(seq[i - lookback: i])
                self.st_Y.append(seq[i: i + lookahead])

                self.indices.append((seq_i, i))  # Get the location in original sequence

        # Reagrupa las ventanas en un array multidimensional
        self.st_X = torch.tensor(np.stack(self.st_X)).float().to(device)
        self.st_Y = torch.tensor(np.stack(self.st_Y)).float().to(device)

        self.st_X_cum = torch.tensor(np.stack(self.st_X_cum)).float().to(device)
        self.st_Y_cum = torch.tensor(np.stack(self.st_Y_cum)).float().to(device)

        if normalized:
            if torch.any(self.max <= self.min):
                raise ValueError("Invalid normalization scales.")
            def scale(st):
                return (st - self.min) / (self.max - self.min)

            self.st_X = scale(self.st_X)
            self.st_Y = scale(self.st_Y)

    def __len__(self):
        return len(self.st_X)

    def __getitem__(self, idx):
        """
        :return:
            - normalized sequence diff
            - un-normalized original sequence
        """
        return self.st_X[idx], self.st_Y[idx], self.st_X_cum[idx], self.st_Y_cum[idx], self.indices[idx]

