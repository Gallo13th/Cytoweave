"""Verify an installed Cytoweave copy without importing from the source tree.

Run with isolated Python after ``pip install --no-deps --target <site> .``:

    python -I tools/verify/verify_install.py --site <site>

For the strongest source-tree isolation, run the command from outside the
repository. Runtime dependencies must already be available in that Python.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, type=Path, help="pip --target directory")
    args = parser.parse_args()
    site = args.site.resolve()
    if not site.is_dir():
        raise SystemExit(f"Install target does not exist: {site}")

    # -I ignores PYTHONPATH and user site packages.  Only this explicit target
    # may provide Cytoweave; NumPy and SciPy come from the prepared runtime.
    sys.path.insert(0, str(site))

    import numpy as np
    import cytoweave as cw
    from importlib.metadata import PackageNotFoundError, version

    module_path = Path(cw.__file__).resolve()
    if not module_path.is_relative_to(site):
        raise AssertionError(f"Cytoweave did not come from the install target: {module_path}")

    # The retired ``aivc`` compatibility alias must not come back through a
    # stale install: only ``cytoweave`` is a distributed package now.
    if importlib.util.find_spec("aivc") is not None:
        raise AssertionError("The retired aivc compatibility alias is still importable")

    try:
        installed_version = version("cytoweave")
    except PackageNotFoundError as error:
        raise AssertionError("Installed distribution metadata is missing") from error
    if installed_version != cw.__version__:
        raise AssertionError(
            f"Distribution version {installed_version} != module version {cw.__version__}"
        )

    problem = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    result = cw.simulate(cw.compile(problem, "ODE"), rng=20261204)
    if not isinstance(result, cw.SimulationResult):
        raise AssertionError(f"Installed ODE simulation did not complete: {result}")
    times = np.asarray(problem.output_grid, dtype=float)
    equilibrium = 2.0 / 0.5
    expected = equilibrium + (1.0 - equilibrium) * np.exp(-0.5 * times)
    np.testing.assert_allclose(result.states[:, 0], expected, rtol=1.0e-7, atol=1.0e-9)

    print(f"Installed module: {module_path}")
    print(f"Cytoweave: {cw.__version__}; NumPy: {np.__version__}")
    print("Independent install import, metadata and ODE simulation: PASS")


if __name__ == "__main__":
    main()
