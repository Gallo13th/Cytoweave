"""Offline, ordered acceptance run. Use a fresh, dependency-checked environment.

Stage G is accepted only in its *truthful* state:

* the fixed Rhea/UniProt structural manifest verifies (independent
  *Drosophila melanogaster* taxon 7227 structural evidence);
* the species-neutral observation analysis of the pinned PLOS Biology
  ``dsGFP`` control LC-MS table verifies (*Anopheles gambiae*, taxon 7165);
* the binding entrypoint refuses the cross-taxon binding with
  ``E-CONTEXT-001`` before any binding, so the integration decision is
  ``NO_GO`` rather than a false success.

The process exits ``0`` when that truthful NO_GO is reproduced and ``!= 0``
otherwise.  It never records a successful observation integration.
"""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys


def _contract_codes(error) -> set[str]:
    return {item.code for item in error.report.errors}


def run(out: Path) -> dict:
    # No source or observation files are opened until the interpreter passes.
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        raise RuntimeError('Stage G requires Python 3.11–3.13')
    pip_check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    pip_warnings = pip_check.stderr.strip() or pip_check.stdout.strip()
    if pip_check.returncode:
        raise SystemExit(f'Environment rejected before reading pathway/data. Use a clean project venv.\n{pip_warnings}')
    import numpy as np
    from scipy.integrate import solve_ivp
    import cytoweave
    from cytoweave.errors import ContractError
    from cytoweave.stage_g1_manifest import build_stage_g1_manifest
    from cytoweave.stage_g_real_data import (
        G1_REAL_DATA_CROSS_TAXON_BLOCKER,
        G1_REAL_DATA_TAXON_ID,
        G1_REAL_DATA_STRUCTURE_TAXON_ID,
        build_stage_g_real_data_integration,
        build_stage_g_real_data_observation,
    )

    for package, minimum, upper in [('numpy', '1.26.0', '3.0.0'), ('scipy', '1.11.0', '2.0.0')]:
        v = np.lib.NumpyVersion(version(package))
        if not minimum <= v < upper:
            raise RuntimeError(f'Unsupported {package} version: {v}')
    smoke = solve_ivp(lambda t, y: -y, (0., 1.), [1.], rtol=1e-9, atol=1e-12)
    if not smoke.success or not np.isclose(smoke.y[0, -1], np.exp(-1.), rtol=1e-8):
        raise RuntimeError('SciPy/NumPy numerical smoke check failed')

    manifest = build_stage_g1_manifest(execute_synthetic_demo=False)
    manifest.assert_valid()
    structure = manifest.to_dict()
    out.mkdir(parents=True, exist_ok=False)  # never mix reports from separate runs
    manifest.write(out / 'structure.json')

    analysis = build_stage_g_real_data_observation(work_directory=out / 'observation')
    observation = analysis.report.to_dict()
    if (structure['source']['snapshot']['sha256'] != observation['rhea']['snapshot_sha256']
            or structure['source']['entity_map']['map_digest'] != observation['rhea']['entity_map_digest']
            or structure['structure']['chebi_by_state'] != {r['state_id']: r['chebi_id'] for r in observation['mapping']}):
        raise RuntimeError('Observation evidence does not match the verified pathway')
    if not analysis.report.ok:
        raise RuntimeError('A blocking species-neutral observation gate failed')
    if (analysis.report.integration_decision != 'NO_GO'
            or G1_REAL_DATA_CROSS_TAXON_BLOCKER not in analysis.report.integration_blockers
            or analysis.report.observation_binding_ready
            or any(analysis.report.readiness[k] for k in ('simulation_ready', 'fit_ready', 'identify_ready'))):
        raise RuntimeError('Expected a truthful observation-only NO_GO')
    if (observation['data']['organism'] != 'Anopheles gambiae'
            or observation['data']['taxon_id'] != G1_REAL_DATA_TAXON_ID
            or observation['rhea']['taxon_id'] != G1_REAL_DATA_STRUCTURE_TAXON_ID
            or observation['data']['taxon_id'] == observation['rhea']['taxon_id']):
        raise RuntimeError('Observation and structure organisms are not recorded independently')

    # The binding entrypoint must refuse before any binding and never return.
    try:
        build_stage_g_real_data_integration(work_directory=out / 'refused-integration')
    except ContractError as error:
        if 'E-CONTEXT-001' not in _contract_codes(error):
            raise RuntimeError(f'Expected E-CONTEXT-001, got {sorted(_contract_codes(error))}') from error
    else:
        raise RuntimeError('Cross-taxon observation binding must be refused, not accepted')

    (out / 'observation.json').write_text(json.dumps(observation, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'integration-decision.json').write_text(
        json.dumps({
            'decision': 'NO_GO',
            'entrypoint': 'build_stage_g_real_data_integration',
            'code': 'E-CONTEXT-001',
            'blocker': G1_REAL_DATA_CROSS_TAXON_BLOCKER,
            'data_organism': observation['data']['organism'],
            'data_taxon_id': observation['data']['taxon_id'],
            'structure_organism': observation['rhea']['organism'],
            'structure_taxon_id': observation['rhea']['taxon_id'],
            'binding_attempted': False,
        }, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    summary = {
        'python': sys.version.split()[0], 'numpy': version('numpy'), 'scipy': version('scipy'),
        'cytoweave': cytoweave.__version__, 'structure_digest': manifest.digest,
        'observation_report_digest': observation['report_digest'],
        'observed_values': observation['data']['n_values'],
        'observation_decision': 'NO_GO',
        'observation_blockers': list(analysis.report.integration_blockers),
        'integration_decision': 'NO_GO',
        'integration_rejection_code': 'E-CONTEXT-001',
        'binding_attempted': False,
        'readiness': dict(analysis.report.readiness),
        'pip_check': 'PASS' if pip_check.returncode == 0 else 'HOST_CONFLICTS',
        'pip_check_output': pip_warnings,
    }
    (out / 'completed.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path, help='new output directory')
    print(json.dumps(run(p.parse_args().out.resolve()), ensure_ascii=False, indent=2))
