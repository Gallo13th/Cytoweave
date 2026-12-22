import numpy as np
from scipy.optimize import minimize


class Transfer:
    def __init__(self, times, values):
        t = np.array(times, dtype=float, copy=True)
        y = np.array(values, dtype=float, copy=True)
        if not t.size or t.ndim != 1 or y.ndim != 1 or t.shape != y.shape:
            raise ValueError("times and values must be 1D with matching shapes")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
            raise ValueError("times and values must be finite")
        if np.any(t < 0):
            raise ValueError("times must be >= 0")
        self.times, self.values = t, y
        self.A0, self.sigma = 2.0, 0.1

    def predict(self, k):
        return self.A0 * (1.0 - np.exp(-k * self.times))

    def sensitivity(self, k):
        return self.A0 * self.times * np.exp(-k * self.times)

    def objective(self, k):
        p = self.predict(k)
        r = p - self.values
        n = self.values.size
        nll = 0.5 * n * np.log(2.0 * np.pi * self.sigma**2) + np.sum(r * r) / (
            2.0 * self.sigma**2
        )
        grad = np.sum(r * self.sensitivity(k)) / self.sigma**2
        return float(nll), float(grad)

    def fit(self, start, maxiter=300):
        if not 0.01 <= start <= 2:
            raise ValueError("invalid start")
        x0 = float(start)
        res = minimize(
            self.objective,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.01, 2.0)],
            options={"maxiter": int(maxiter)},
        )
        k = float(res.x[0])
        nll, _ = self.objective(k)
        return {
            "k": k,
            "nll": float(nll),
            "success": bool(res.success),
            "message": str(res.message),
            "nfev": int(res.nfev),
        }
