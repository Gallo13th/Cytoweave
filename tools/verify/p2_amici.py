import numpy as np
import amici
from pathlib import Path


class External:
    def __init__(self, model_path, build_dir, times):
        self._times = np.asarray(times, dtype=float)
        if (
            self._times.size == 0
            or np.any(self._times < 0)
            or self._times.ndim != 1
            or not np.isfinite(self._times).all()
        ):
            raise ValueError("times must be a finite 1-D array")
        self._uniq = np.unique(self._times)  # sorted unique
        self._idx = np.searchsorted(self._uniq, self._times)

        b = Path(build_dir)
        b.mkdir(parents=True, exist_ok=True)
        imp = amici.SbmlImporter(str(model_path))
        imp.sbml2amici(
            "external",
            str(b),
            observables={"obsB": {"formula": "B"}},
            compute_conservation_laws=False,
        )
        mod = amici.import_model_module("external", str(b))
        self.model = mod.get_model()
        if tuple(self.model.getParameterIds()) != ("amici_k",):
            raise ValueError("parameters")
        self.model.setTimepoints(self._uniq)

        self.solver = self.model.getSolver()
        self.solver.setSensitivityMethod(amici.SensitivityMethod.forward)
        self.solver.setSensitivityOrder(amici.SensitivityOrder.first)
        self.solver.setAbsoluteTolerance(1e-11)
        self.solver.setRelativeTolerance(1e-11)

    @staticmethod
    def _get(obj, name):
        return getattr(obj, name) if hasattr(obj, name) else obj[name]

    def run(self, k):
        self.model.setParameterById("amici_k", float(k))
        self.model.setTimepoints(self._uniq)
        rd = amici.runAmiciSimulation(self.model, self.solver)

        status = int(self._get(rd, "status"))
        if status != 0:
            raise RuntimeError(f"AMICI simulation failed: status={status}")

        y = self._get(rd, "y")
        sy = self._get(rd, "sy")
        if y is None or sy is None:
            raise RuntimeError("AMICI returned no y/sy result")

        y = np.asarray(y, dtype=float)
        sy = np.asarray(sy, dtype=float)
        n = len(self._uniq)
        if (
            y.ndim != 2
            or sy.ndim != 3
            or y.shape[0] != n
            or sy.shape[0] != n
            or sy.shape[1:] != (1, 1)
            or y.shape[1] != 1
        ):
            raise RuntimeError(
                f"Invalid AMICI result shapes: y={y.shape}, sy={sy.shape}, n={n}"
            )
        if not (np.isfinite(y).all() and np.isfinite(sy).all()):
            raise RuntimeError("AMICI returned non-finite y/sy")

        return y[self._idx, 0], sy[self._idx, 0, 0]

    def objective(self, k, values):
        y, dy = self.run(k)
        r = y - values
        return float(
            0.5 * np.sum((r / 0.1) ** 2 + np.log(2 * np.pi * 0.1**2))
        ), float(np.dot(r, dy) / 0.01)
