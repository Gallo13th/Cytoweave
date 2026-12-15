"""Reference contrasts of independent groups, not latent initial states."""
import numpy as np


def summarize(x):
    """Site x occasion x replicate. NaN denotes missing, never a measured zero.

    The covariance estimate assumes independent group means and independent
    replicates within groups. No cross-site independence assumption is made.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or not x.shape[0] or x.shape[1] < 2 or not x.shape[2]:
        raise ValueError("expected feature x occasions including reference x replicates")
    if np.isinf(x).any() or (x <= 0).any():
        raise ValueError("expected finite positive or missing observations")
    y = np.log2(x)
    count = np.isfinite(y).sum(axis=2)
    avg = np.divide(np.nansum(y, axis=2), count, where=count > 0,
                    out=np.full(count.shape, np.nan))
    ss = np.nansum((y-avg[:, :, None])**2, axis=2)
    vm = np.divide(ss, count*(count-1), where=count >= 2, out=np.full_like(avg, np.nan))
    valid = (count[:, 1:] >= 2) & (count[:, :1] >= 2)
    cov = np.broadcast_to(vm[:, :1, None], (len(x), x.shape[1]-1, x.shape[1]-1)).copy()
    j = np.arange(x.shape[1]-1)
    cov[:, j, j] += vm[:, 1:]
    cov[~(valid[:, :, None] & valid[:, None, :])] = np.nan
    return dict(counts=count, log_mean=avg, contrast=avg[:, 1:]-avg[:, :1],
                reference_variance=vm[:, 0], covariance=cov)


def target_pair(train, holdout):
    """Same validation measurements, either a separate control or a shared one."""
    a, b = summarize(train), summarize(holdout)
    if a["log_mean"].shape != b["log_mean"].shape:
        raise ValueError("unaligned panels")
    return b["contrast"], b["log_mean"][:, 1:] - a["log_mean"][:, :1]
