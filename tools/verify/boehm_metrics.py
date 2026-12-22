import numpy as np


def metrics(y, model, reference, sigma):
    y = np.asarray(y, dtype=float)
    model = np.asarray(model, dtype=float)
    reference = np.asarray(reference, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    for arr in (y, model, reference):
        if arr.ndim != 1:
            raise ValueError("y, model, reference must be 1D")
    if not (y.size == model.size == reference.size) or y.size < 2:
        raise ValueError("lengths must be equal and >=2")
    for arr in (y, model, reference):
        if not np.all(np.isfinite(arr)):
            raise ValueError("arrays must be finite")
    if sigma_arr.ndim != 0 or not np.isfinite(sigma_arr) or float(sigma_arr) <= 0:
        raise ValueError("sigma must be a positive finite scalar")
    sigma = float(sigma_arr)
    resid = y - model
    rmse = float(np.sqrt(np.mean(resid**2)))
    mean_rmse = float(np.sqrt(np.mean((y - np.mean(y)) ** 2)))
    initial_rmse = float(np.sqrt(np.mean((y - y[0]) ** 2)))
    direction_hit = float(np.mean(np.sign(np.diff(y)) == np.sign(np.diff(model))))
    reference_max_abs = float(np.max(np.abs(reference - model)))
    const = 0.5 * np.log(2.0 * np.pi * sigma**2)
    nll = float(np.sum(const + resid**2 / (2.0 * sigma**2)))
    return {
        "rmse": rmse,
        "mean_rmse": mean_rmse,
        "initial_rmse": initial_rmse,
        "direction_hit": direction_hit,
        "reference_max_abs": reference_max_abs,
        "nll": nll,
    }
