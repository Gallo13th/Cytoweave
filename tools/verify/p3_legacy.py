"""Independent archival and regenerated decision audit. Never rewrite test fixtures."""

from pathlib import Path
import tempfile, hashlib, json, sys
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2] / "tests/fixtures"


def original(name):
    d = ROOT / name
    pins = json.loads(Path(__file__).with_name("p3_pins.json").read_text())
    expected = {k: v for k, v in pins.items() if k.startswith(name + "/")}
    if d.is_symlink() or any(f.is_symlink() or not f.is_file() for f in d.iterdir()):
        raise ValueError("archive shape")
    actual = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in d.iterdir()
    }
    if not expected or actual != expected:
        raise ValueError("archive digest")
    return d


def rank(items):
    return [
        [
            getattr(r, "candidate_id", None) or r.mechanism_id,
            r.rank_bic,
            r.rank_aic,
            r.rank_nll,
        ]
        for r in items
    ]


def decisions(stage, tmp):
    if stage == "i":
        from cytoweave import stage_i_benchmark as m, stage_i_discovery as d

        a = original("stage_i_synthetic")
        m.write_fixture(tmp)

        def run(path):
            results = {}
            for key, data in m.load_fixture(path).datasets.items():
                r = d.discover(data, n_starts=1)
                results[key] = [r.edge_status, r.selected_mechanism, rank(r.ranking)]
            return results

        return run(a), run(tmp)
    if stage == "j":
        from cytoweave import stage_j_model as m, stage_j_recovery as d

        a = original("stage_j_synthetic")
        m.write_fixture(tmp)
        # Independent immutable archive loader, only after verifying every file.
        historical = m.SyntheticPanel(
            schema=m.FIXTURE_SCHEMA,
            base_dir=a,
            observations=m.parse_observations((a / "observations.tsv").read_bytes()),
            **{
                n: json.loads((a / (n + ".json")).read_text())
                for n in (
                    "manifest",
                    "parameters",
                    "calibration",
                    "preregistration",
                    "design",
                )
            },
        )

        def run(panel):
            r = d.run_synthetic_recovery(
                panel,
                config=d.RecoveryConfig(
                    n_starts=1,
                    max_iterations=40,
                    profile_grid_points=5,
                    profile_refine_iterations=2,
                    profile_max_iterations=25,
                ),
            )
            return [
                r.edge_claim.status,
                r.comparison.selected_candidate,
                rank(r.comparison.ranking),
                dict(r.edge_claim.criteria),
            ]

        return run(historical), run(m.load_synthetic_panel(tmp))
    if stage not in ("k", "k45"):
        raise ValueError("stage")
    from cytoweave import stage_k_recovery as d

    original("stage_k_network")
    large = stage == "k45"
    r = d.run_default_synthetic_recovery(
        config=d.RecoveryConfig(
            n_starts=1,
            max_iterations=45 if large else 18,
            profile_grid_points=5,
            profile_refine_iterations=2,
            profile_max_iterations=10,
            control_n_starts=1,
            control_max_iterations=20 if large else 10,
        )
    )
    if not r.truth_loaded_after_lock:
        raise ValueError("truth leak")
    return {
        b.benchmark_id: [
            b.verdict.verdict,
            b.verdict.selected_structure_id,
            rank(b.comparison.ranking),
            dict(b.hidden_claim.criteria),
        ]
        for b in r.runs
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(
            json.dumps(
                dict(
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    result=decisions(sys.argv[1], Path(tmp)),
                ),
                allow_nan=False,
            )
        )
