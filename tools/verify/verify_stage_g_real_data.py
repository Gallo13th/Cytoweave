"""Offline verification of the Stage-G real-data provenance boundary.

The pinned PLOS Biology 6/24/38 h ``dsGFP`` control LC-MS peak areas are from
*Anopheles gambiae* embryos (NCBI taxon ``7165``).  The fixed Rhea 2026_04
pyrimidine slice is independent *Drosophila melanogaster* structural evidence
(UniProt taxon ``7227``).  Binding the two would cross taxa, so the corrected
contract is a **truthful NO_GO**, not a successful integration.

The tool therefore verifies two separate things:

* the species-neutral observation analysis
  (:func:`cytoweave.stage_g_real_data.build_stage_g_real_data_observation`)
  passes every blocking observation gate and reports
  ``integration_decision = NO_GO`` with the ``cross_taxon_binding`` blocker;
* the binding entrypoint
  (:func:`cytoweave.stage_g_real_data.build_stage_g_real_data_integration`)
  raises ``E-CONTEXT-001`` **before any binding**, i.e. without ever calling
  ``bind_observation``/``bind_problem``/``attach_observation_data`` or loading a
  dataset.

``NO_GO`` is the expected, documented decision for this source.  The process
exits ``0`` only when the observation analysis is truthful and the cross-taxon
binding is correctly refused before binding; it exits ``1`` if a gate fails,
if the rejection is missing or has another code, or if any binding call was
reached.  It never prints an integration PASS.

No simulation, fitting, parameter estimation or identification is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from cytoweave.errors import ContractError
import cytoweave.stage_g_real_data as real


_BINDING_SYMBOLS = (
    "bind_observation",
    "bind_problem",
    "attach_observation_data",
    "load_intensity_data",
)


def _forbid_binding(record: list[str]):
    """Replace every binding symbol with a tripwire that records the call."""

    originals: dict[str, object] = {}

    def make(name: str):
        def _tripwire(*_args, **_kwargs):
            record.append(name)
            raise AssertionError(
                f"{name} was called before the cross-taxon E-CONTEXT-001 rejection"
            )
        return _tripwire

    for name in _BINDING_SYMBOLS:
        originals[name] = getattr(real, name)
        setattr(real, name, make(name))
    return originals


def _restore_binding(originals: dict[str, object]) -> None:
    for name, value in originals.items():
        setattr(real, name, value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the species-neutral Stage-G observation analysis and truthful NO_GO.",
    )
    parser.add_argument(
        "--fixture-dir", type=Path, default=None,
        help="Pinned fixture directory (default: the repository fixture).",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=None,
        help="Writable directory for the deterministic NPZ (default: a new temporary directory).",
    )
    parser.add_argument(
        "--json", type=Path, default=None,
        help="Write the observation report plus the integration decision to this path.",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="Write the documented Markdown observation report to this path.",
    )
    args = parser.parse_args(argv)

    fixture = (
        args.fixture_dir if args.fixture_dir is not None
        else real.default_stage_g_real_data_fixture()
    )
    work = (
        args.work_dir if args.work_dir is not None
        else Path(tempfile.mkdtemp(prefix="cytoweave-stage-g-real-data-"))
    )
    work.mkdir(parents=True, exist_ok=True)

    analysis = real.build_stage_g_real_data_observation(
        fixture_directory=fixture,
        work_directory=work / "observation",
    )
    report = analysis.report

    binding_calls: list[str] = []
    originals = _forbid_binding(binding_calls)
    rejection: ContractError | None = None
    premature_binding: str | None = None
    try:
        real.build_stage_g_real_data_integration(
            fixture_directory=fixture,
            work_directory=work / "refused-integration",
        )
    except ContractError as error:
        rejection = error
    except AssertionError as error:
        # The tripwire below raised because a binding call was reached first.
        premature_binding = str(error)
    finally:
        _restore_binding(originals)

    rejection_codes = (
        {item.code for item in rejection.report.errors} if rejection is not None else set()
    )
    refused = (
        rejection is not None
        and "E-CONTEXT-001" in rejection_codes
        and not binding_calls
        and premature_binding is None
    )

    failures = [gate for gate in report.blocking_gates if not gate.passed]
    analysis_ready = (
        report.observation_analysis_ready
        and not report.observation_binding_ready
        and not report.simulation_ready
        and not report.fit_ready
        and not report.identify_ready
    )
    truthful_no_go = (
        report.integration_decision == "NO_GO"
        and real.G1_REAL_DATA_CROSS_TAXON_BLOCKER in report.integration_blockers
    )
    passed = report.ok and not failures and analysis_ready and truthful_no_go and refused

    payload = report.to_dict()
    payload["integration_attempt"] = {
        "entrypoint": "build_stage_g_real_data_integration",
        "decision": "NO_GO",
        "rejected_before_any_binding": refused,
        "rejection_codes": sorted(rejection_codes),
        "binding_calls": list(binding_calls),
        "premature_binding_error": premature_binding,
        "readiness": {
            "simulation_ready": report.simulation_ready,
            "fit_ready": report.fit_ready,
            "identify_ready": report.identify_ready,
        },
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(
            report.to_markdown() + "\n"
            + "## Integration attempt\n\n"
            + "- Entrypoint: `build_stage_g_real_data_integration`\n"
            + "- Decision: `NO_GO`\n"
            + f"- Rejected before any binding: `{refused}`\n"
            + f"- Rejection codes: {', '.join(f'`{code}`' for code in sorted(rejection_codes))}\n"
            + f"- Binding calls: {binding_calls or 'none'}\n",
            encoding="utf-8",
        )

    print(f"Fixture: {fixture}")
    print(
        "Observation: "
        f"{report.data_organism} (NCBI taxon {report.data_taxon_id}) "
        f"| condition: {report.data_condition}"
    )
    print(
        "Structure: "
        f"{report.structure_organism} (NCBI taxon {report.structure_taxon_id}) "
        "| independent structural evidence"
    )
    print(f"Data manifest: {report.data_manifest_sha256}")
    print(f"Observation NPZ: {report.dataset_sha256}")
    print("Mapping: " + ", ".join(
        f"{item.state_id}={item.rhea_analyte}({item.chebi_id})" for item in report.mapping
    ))
    print("Unmapped: " + ", ".join(item.analyte for item in report.unmapped))
    print(
        "Times: " + ", ".join(f"{value}{report.time_unit}" for value in report.times)
        + " | samples: " + ", ".join(report.sample_ids)
    )
    print(f"Observation report digest: {report.report_digest}")
    print("Gates:")
    for gate in report.gates:
        marker = "PASS" if gate.passed else gate.status.value
        print(f"  {gate.gate_id}: {marker}")
    print(
        "Readiness: observation_analysis_ready="
        f"{report.observation_analysis_ready}, observation_binding_ready="
        f"{report.observation_binding_ready}, simulation_ready={report.simulation_ready}, "
        f"fit_ready={report.fit_ready}, identify_ready={report.identify_ready}"
    )
    print(
        "Integration decision: NO_GO | code: E-CONTEXT-001 "
        f"| blocker: {real.G1_REAL_DATA_CROSS_TAXON_BLOCKER}"
    )
    if rejection is not None:
        print(
            "Integration probe: refused before binding | rejection codes: "
            + ", ".join(sorted(rejection_codes))
        )
        print(
            "Binding calls: "
            + (", ".join(binding_calls) if binding_calls else "none")
        )
        if premature_binding is not None:
            print(f"Premature binding error: {premature_binding}")
    print("STAGE G REAL-DATA OBSERVATION ANALYSIS: " + ("PASS" if passed else "FAIL"))
    print(
        "STAGE G REAL-DATA INTEGRATION: NO_GO "
        "(cross-taxon binding correctly refused before binding)"
        if refused
        else "STAGE G REAL-DATA INTEGRATION: FAIL (cross-taxon refusal not observed)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
