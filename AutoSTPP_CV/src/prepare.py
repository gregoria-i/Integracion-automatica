"""
prepare.py
thinning
"""

import numpy as np

def load_data(csv_file):
    """
    from csv to np.ndarray
    """
    data = np.loadtxt(csv_file, delimiter=",", skiprows=1)
    return data

def thinning(data, seed, p=0.8):
    """
    from np.ndarray determine 'train' or 'data'
    """
    data = data[np.argsort(data[:, 0], kind="stable")]  # sort by time (first column)
    
    rng = np.random.default_rng(seed)
    mask = rng.random(len(data)) < p

    # Partition with mask
    data_train = data[mask]
    data_val = data[~mask]

    print("Total events:", len(data))
    print("Train:", len(data_train))
    print("Validation:", len(data_val))

    return data_train, data_val

