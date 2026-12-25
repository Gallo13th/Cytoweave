"""One synthetic 400-cell block per VCC shape. No dataset reads or fitted inputs."""

from random import Random
from time import perf_counter

from cytoweave.panel_certificate import IntegerKernel


def main():
    for genes, depth, total_rows in [(18080, 53912, 40400), (18533, 20000, 360000)]:
        rng = Random(42)
        kernel = IntegerKernel([1 + g % 13 for g in range(genes)],
                               [(2, 1), (2, 3)] + [(1, 1)] * (genes - 2))
        bound = kernel.panel_error(depth, total_rows, 100)
        if bound * 10**9 >= 1:
            raise ArithmeticError("insufficient whole-panel error guarantee")
        start = perf_counter()
        for _ in range(400):
            row = kernel.draw(depth, rng, 100)
            if len(row) != genes or min(row) < 0 or sum(row) != depth:
                raise ArithmeticError("invalid synthetic row")
        print(f"G={genes} L={depth} 400 rows OK in {perf_counter()-start:.2f}s, "
              f"union bound for {total_rows} rows <= {float(bound):.4g}", flush=True)


if __name__ == "__main__":
    main()
