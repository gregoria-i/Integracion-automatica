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
    data = data[np.argsort(data[:, 0], kind="stable")]
    return data
