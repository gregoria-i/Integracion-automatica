"""
cross_validation.py

The functions in this script came from a private Chartier repositoryFrom this script. 
I am interested in thinning_split, thinning_cv and how to determine the best model
"""
import numpy as np
import torch

def thinning(data, seed, p=0.8):
    """
    from np.ndarray determine 'train' or 'data'
    """
    data = data[np.argsort(data[:, 0], kind="stable")]  # sort by time (first column)
    rng = np.random.default_rng(seed)

    while True:  # until |data[mask]|=!0
        mask = rng.random(len(data)) < p
        if mask.any() and not mask.all():
            break

    # Partition with mask
    data_train = data[mask]
    data_val = data[~mask]

    print("Total events:", len(data))
    print("Train:", len(data_train))
    print("Validation:", len(data_val))

    return data_train, data_val

def random_thinning_cv(data, configs, create_model, fit, n_splits=5, p=0.8, seed=121, log=print,
                       epochs=50, batch_size=128, lookback=20, accelerator="cpu"):
    """Random-thinning cross-validation over model/training configurations.
    Each config is a dict with model kwargs, configs is a list of configs
    Independent to the nn-arquitecture 
    """
    results = []
    
    for i, config in enumerate(configs):
        cfg = dict(config)
        wd = cfg.pop("weight_decay", 0.0)

        nll, sll, tll = [], [], []
        train_nll, train_sll, train_tll = [], [], []

        for s in range(n_splits): 
            data_train, data_val = thinning(data, seed=seed + s, p=p)
            torch.manual_seed(seed + 1000 * i + s)
            model = create_model(**cfg)
            h = fit(model, data_train, data_val, weight_decay=wd,
                    epochs=epochs, batch_size=batch_size, lookback=lookback, accelerator=accelerator)
            
            nll.append(h["val_nll"])
            sll.append(h["val_sll"])
            tll.append(h["val_tll"])

            train_nll.append(h["train_nll"])
            train_sll.append(h["train_sll"])
            train_tll.append(h["train_tll"])

        mean = np.mean(nll, 0)
        k = int(np.argmin(mean))  # to minimize nll
        res = dict(config=dict(cfg, weight_decay=wd),
                   epochs=h["epoch"],
                   best_epoch=h["epoch"][k],
                   best_val_nll=float(mean[k]),
                   mean_val_nll=mean.tolist(),
                   mean_val_sll=np.mean(sll, 0).tolist(),
                   mean_val_tll=np.mean(tll, 0).tolist(),
                   mean_train_nll=np.mean(train_nll, 0).tolist(),
                   mean_train_sll=np.mean(train_sll, 0).tolist(),
                   mean_train_tll=np.mean(train_tll, 0).tolist(),
                   sd_val_nll=np.std(nll, 0).tolist(),
                   sd_train_nll=np.std(train_nll, 0).tolist(),
                   split_val_nll=np.asarray(nll).tolist())
        
        results.append(res)
        log(f"[{i + 1}/{len(configs)}] {res['config']}: best_val nll/event {res['best_val_nll']:.4f} "
            f"at epoch {res['best_epoch']}")
    return results
