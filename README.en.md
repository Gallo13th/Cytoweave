# Cytoweave

[![CI](https://github.com/Gallo13th/Cytoweave/actions/workflows/ci.yml/badge.svg)](https://github.com/Gallo13th/Cytoweave/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey)](LICENSES/CC-BY-4.0.txt)

**Cytoweave is a composable, auditable mathematical-constraint and reaction system for AI virtual cell (AIVC) research.**

It organizes genes, proteins, metabolites, reactions, regulation, observations, and interventions into **compilable, checkable, and reproducible** model modules rather than shipping one monolithic equation system that claims to cover every cellular process. The goal is to give anyone building AIVC models on top of known dynamical structure a reusable set of wheels: composable specifications, verifiable backends, explicit mathematical gates, and traceable evidence boundaries.

> An assemblable model is not necessarily simulatable; a simulatable model is not necessarily fittable; a fittable model is not necessarily uniquely identifiable.
>
> Model structure, initial conditions, observations, interventions, approximations, and evidence are recorded separately, and every scientific claim must pass its corresponding gate.

**Start with measured data**　[HeLa EGFR time series and held-out forecasts](docs/design/egfr-demo.md) · [Script](tools/analysis/egfr_demo.py) · [Notebook builder](tools/analysis/build_egfr_demo.py). Open local-data/egfr-demo/index.html after local replay to inspect both source tables and individual forecasts.

**Beyond the mean**　[Donor holdout and curve reconstruction](docs/math/06-replicates.md) · [Script](tools/analysis/replicate_study.py) · [Notebook builder](tools/analysis/build_replicate_study.py)

**Mathematical foundations**　[Observation and identifiability](docs/math/README.md) · [EGFR temporal contrasts](docs/math/04-egfr.md) (Chinese)

## Highlights

- **Specifications and lifecycle** — deeply immutable `ModelSpec` / `ProblemSpec`, type checking, deterministic digests, and intervention and observation binding.
- **Reaction-centered mathematics** — a single reaction core derives ODE / DDE / DAE / CLE / SSA / CME / FPE / PDE backends; rate expressions carry explicit discrete and continuous semantics.
- **Constraint system** — `HARD` / `SOFT` / `TEST` constraints, structured residuals, and evidence reports; hard constraints cannot be silently softened.
- **Observations and real omics** — raw counts (10x UMI), continuous intensities (LFQ / LC-MS), left-censoring at detection limits, versioned entity maps, and adapter-level gates.
- **Pathway assembly** — Stage E0–E3 module declarations, assembly and decoupling, fixed Reactome snapshot adaptation, and multimodal joint observation; Stage H human HK→GPI→PFK executable slice with an independent synthetic kinetic overlay.
- **Auditability** — source backlinks, audit regressions, fixed byte digests, deterministic fixtures, and executable notebooks with saved outputs.
- **Mechanism discovery and data admission** — Stage I synthetic hidden-feedback benchmark, M0–M3 candidate discovery, G3 profile/local identifiability, the G4 real-data admission gate (currently `NO_GO`), and simulation-only active experimental design.
- **Explicit refusal** — `simulate / fit / identify` are never enabled merely because data were attached; missing time, calibration, or mechanistic evidence results in rejection or `NOT_TESTABLE`.

## Installation

Python 3.11–3.13 is required.

```bash
git clone https://github.com/Gallo13th/Cytoweave.git
cd Cytoweave
python -m pip install -e ".[notebooks]"
```

For the core library alone (without notebook dependencies), `python -m pip install -e .` suffices; the only runtime dependencies are NumPy and SciPy. The wheel ships the library only and does not include the fixed `tests/fixtures/` snapshots; example helpers that rely on default fixture paths must run inside a repository checkout or receive an explicit fixture path.

## Quick start

```python
import cytoweave as cw

# 1. Declare the problem: birth–death process, initial value 1, units and bounds checked at declaration
problem = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)

# 2. Compile to an explicit backend; unsupported combinations raise ContractError instead of degrading silently
compiled = cw.compile(problem, "ODE")

# 3. Simulate; the same ProblemSpec can be evaluated on every supported backend
result = cw.simulate(compiled, rng=20261204)
print(result.states[-1])  # approaches the equilibrium k_birth / k_death = 4.0
```

For constraint injection, inference, DDE/DAE, spatial and population models, real-omics observation kernels, and pathway assembly, see the executable notebooks under [`notebooks/`](notebooks/).

## Documentation

Start at [`docs/index.md`](docs/index.md). The authoritative design documents are written in Chinese (summarized in English here), and each links back to the code contracts it governs:

| Document | Content |
|---|---|
| [Architecture and module map](docs/architecture.md) | Compilation pipeline, package layout, module responsibilities, gates, and error contracts |
| [AIVC research overview](docs/design/aivc-overview.md) | Research goals, system boundaries, and technical approach |
| [Composable constraint system: mathematics and function design](docs/design/constraint-system.md) | Core mathematical objects, function contracts, acceptance gates, and issue crosswalk |
| [Function design rules](docs/design/function-design-rules.md) | Naming, function-contract classes, inputs/outputs, boundary conditions, errors, and side effects |
| [Data structure specification](docs/design/data-structure-spec.md) | Types, invariants, lifecycle, serialization, and implementation differences |
| [Data semantic boundaries](docs/design/data-boundaries.md) | Omics modalities, observation/intervention semantics, identifiability, and rejection rules |
| [Stage E pathway integration](docs/design/stage-e-pathway-integration.md) | Modules, contexts, ports, source adaptation, and joint observation |
| [Stage F0 transcriptome](docs/design/stage-f0-transcriptome-integration.md) | Fixed 10x snapshots, raw-count semantics, capture thinning, and scale non-identifiability |
| [Stage F1 intensity kernels](docs/design/stage-f1-intensity-observation.md) | Lognormal instrument response, left-censoring, and relative-intensity boundaries |
| [Stage E real-omics demo](docs/design/stage-e-real-omics-demo.md) | Real Reactome modules, real observation binding, and cross-context rejection |
| [Stage H executable pathways](docs/design/stage-h-executable-pathways.md) ([implementation note](docs/design/stage-h-implementation.md)) | Human HK→GPI→PFK fixed structure, independent declared-synthetic overlay, exact LᵀN certificate, and closed gates |
| [Stage I mechanism discovery, data admission and active design](docs/design/stage-i-discovery-and-data-admission.md) ([implementation note](docs/design/stage-i-implementation.md)) | Synthetic hidden-feedback benchmark, M0–M3 candidate discovery, G3 profile/local identifiability, real-data G4 `NO_GO`, and simulation-only active design |
| [Stage J measured time series, mechanism recovery and data admission](docs/design/stage-j-real-data-recovery.md) ([implementation note](docs/design/stage-j-implementation.md)) | PXD003660 metadata desk review `NO_GO`, J-2 normalization/admission gate, synthetic MCF-10A panel, J-4 candidate recovery/G3 and J-5 simulation-only design; real-data `fit`/`identify` closed |
| [Stage K relative observation admission and mechanism discovery](docs/design/stage-k-relative-data-discovery.md) ([implementation note](docs/design/stage-k-implementation.md)) | PXD062515 synthetic relative rebuild, K-2 `CALIBRATION=RELATIVE_ONLY` relative admission `GO`/`NO_GO`, K-3 E05 training-view masking, K-4 synthetic equivalence-class recovery and directed + signed edge scoring; real EV2 stays `local_only` and `NO_GO`, absolute claims closed |
| [Stage L pathway catalog and cell superclasses](docs/design/stage-l-pathway-catalog-and-cell-superclasses.md) ([implementation note](docs/design/stage-l-implementation.md)) | Offline SQLite structure catalog (Reactome 98, taxa 9606/4932 only), SGD E0–E2 evidence index, `CellContextSpec` with superclass retrieval, human schema skeleton and machine-readable refusals, and the H/I/K pure-data seam (`NO_GO`); only `catalog_query_ready` may open, `fit`/`identify`/`execute` and real-data reads stay closed |
| [Stage M cell-line multi-omics state and retrospective drug-response testing](docs/design/stage-m-cell-state-multiomics.md) ([implementation note](docs/design/stage-m-implementation.md)) | Partial-omics cell-state model, cell-line-grouped hold-out prediction, four baselines and five-view partial-data ablation, adjudication (`SUPPORTED`/`CONTRADICTED`/`NOT_TESTABLE`/`UNADJUDICATED`) of seven pre-registered literature claims, negative controls and partial-data recovery on synthetic DepMap 19Q4 / PRISM 19Q4 fixtures; real full matrices stay `local_only`, RPPA is excluded and causal/absolute/clinical claims stay closed |
| [Textbook mathematics (Ch. 1–3)](docs/reference/textbook-math-ch01-03.md), [(Ch. 4–6 and appendices)](docs/reference/textbook-math-ch04-06-appendix.md) | Derived mathematical skeleton of the reference textbook (not a verbatim transcription) |
| [Data sources and licenses](docs/data-sources.md) | Fixture provenance, licenses, reproduction, and data-ingestion order |
| [Roadmap and capability status](docs/roadmap.md) | Current capabilities, closed gates, the G4 decision gate, and next directions |
| [Milestones and status log](docs/history.md) | 2026-12 audit and repair rounds, authoritative documents, and closed/deferred items |
| [Audit records](docs/audit/formalization-audit-2026-12.md) | Formalization audit report, mathematical foundations, independent derivations, and software contracts |

## Package layout

| Path | Responsibility |
|---|---|
| `src/cytoweave/` | Sole implementation: specifications, reaction mathematics, backends, constraints, observations, inference, Stage E/F, and real-omics adapters |
| `tests/` | 1000+ unit/property/regression tests and deterministic real-data fixtures |
| `notebooks/` | 27 executable examples with saved outputs |
| `docs/` | Design documents, textbook mathematics, audit records, and release and data documentation |
| `tools/` | Data pipeline, notebook builder, and verification scripts |
| `LICENSES/` | License texts for documentation and third-party material |

New code should use `import cytoweave as cw`. The full module map is in the [architecture document](docs/architecture.md).

## Executable examples

| Stage | Notebook | Content |
|---|---|---|
| P1.1 | [Synthetic reference cell](notebooks/reference_cell.ipynb) | [Mathematical guide (Chinese)](docs/design/reference-cell.md) · [Script](src/cytoweave/reference_cell.py) · ODE, SSA, CLE and held-out count prediction |
| P1.2 | [Pathway balance and feedback](notebooks/pathway_reference.ipynb) | [Mathematical guide (Chinese)](docs/design/pathway-reference.md) · [Script](src/cytoweave/pathway_reference.py) · Open and closed boundaries, ERK fixed point and solver parity |
| A | [Birth–death process](notebooks/birth_death.ipynb) | CME, SSA, and exact steady-state comparison |
| A | [Self-repressing gene](notebooks/self_repressing_gene.ipynb) | Gene-expression reaction core across backends |
| B | [Constraints and inference](notebooks/stage_b_inference.ipynb) | Refitting on synthetic data, posterior predictive checks, and constraint diagnostics |
| C | [DDE and stability](notebooks/stage_c_dde_stability.ipynb) | History semantics, delay characteristic equation, and stability boundary |
| C | [DAE and bifurcation](notebooks/stage_c_dae_bifurcation.ipynb) | Algebraic constraints, equilibria, and qualitative analysis |
| D | [Space, population and reduction](notebooks/stage_d_spatial_population_reduction.ipynb) | Boundary flux, population density, and reduction interfaces |
| Omics | [Omics data ingestion](notebooks/omics_data_ingestion.ipynb) | Data semantics, observation design, and gates |
| Omics | [Omics constraint injection](notebooks/omics_constraint_injection.ipynb) | Observation constraints, soft residuals, and non-identifiable terms |
| E0 | [Module contracts](notebooks/stage_e0_module_contracts.ipynb) | Port topology, deterministic digests, contexts, and diagnostics |
| E1 | [Pathway assembly](notebooks/stage_e1_pathway_assembly.ipynb) | Complete model, boundary derivation, drift, certificate re-validation, and multi-instance assembly |
| E2 | [Reactome source adaptation](notebooks/stage_e2_reactome_adapter.ipynb) | Fixed snapshots, separation of structural and kinetic evidence, and conflict blocking |
| E3 | [Joint three-modality observation](notebooks/stage_e3_joint_omics.ipynb) | Unit calibration, statistical residuals, conditional-likelihood decomposition, and time gates |
| F0 | [Real transcriptome ingestion](notebooks/stage_f0_real_transcriptome.ipynb) | Fixed 10x snapshot, raw UMI panel, observation binding, and closed gates |
| F1 | [Real intensity kernels](notebooks/stage_f1_real_intensity.ipynb) | Real proteome/metabolome intensity panels, instrument response, and detection-limit censoring |
| E demo | [Real omics in Stage E](notebooks/stage_e_real_omics_demo.ipynb) | Real Reactome modules, same-cell joint observation, and cross-context rejection |
| Stage 3 | [Real metabolome time series and Rhea pathways](notebooks/real_metabolome_time_series.ipynb) | *Anopheles gambiae* real metabolome, independent *Drosophila melanogaster* Rhea structural evidence, automatic stoichiometry, and observation equations |
| H | [Executable human pathway slice](notebooks/stage_h_executable_pathway.ipynb) | Fixed Reactome structure, declared synthetic overlay, four-state ODE, LᵀN certificate, boundary fluxes, and rejected cases |
| I | [Synthetic mechanism discovery and data admission](notebooks/stage_i_mechanism_discovery.ipynb) | Synthetic M1 recovery, M0/M2/M3 negative controls, N0/N1 refusal, profile identifiability, simulation-only EIG ranking, and G4 synthetic GO / real-data NO_GO |
| J | [Measured time series and mechanism recovery](notebooks/stage_j_real_data_recovery.ipynb) | PXD003660 metadata desk-review NO_GO, synthetic MCF-10A panel, J-4 candidate recovery / gamma profile, J-5 simulation-only EIG ranking, J-2 synthetic admission GO/NO_GO, and closed real `fit`/`identify` |
| K | [Relative observation admission and mechanism discovery](notebooks/stage_k_relative_discovery.ipynb) | Synthetic K-1 relative rebuild, K-2 relative admission GO/NO_GO with a closed numeric entry, K-3 E05 training-view masking, K-4 synthetic equivalence-class recovery/controls/scorecard, and the real-EV2 local-only and exploratory-diagnostic boundary |
| K | [PXD062515 real-data validation](notebooks/stage_k_real_data_validation.ipynb) | Real HeLa EGF pY data: train rep1–4 → held-out rep5–6, 15 min, and independent FeIMAC enrichment; replicate/time/cross-batch prediction metrics, temporal-program figures, and known EGFR→ERK mechanism retrospective with explicit relative-claim boundaries |
| L | [Offline catalog and cell-context queries](notebooks/stage_l_catalog_demo.ipynb) | SQLite integrity/query counts, yeast E2/E1/E0 candidates, human schema skeleton and refusals, superclass expansion flag, explanation/conflict, H/I/K seam with `NO_GO` and closed readiness on synthetic fixtures; records offline full-build L-2/L-4 aggregates without querying real data |
| M | [Cell-line multi-omics state and retrospective drug response](notebooks/stage_m_cell_state.ipynb) | Source lock and pre-registered claim table, multi-omics views and cell-line-grouped splits, held-out prediction/calibration/ablation against baselines, seven literature-claim adjudications, negative controls and partial-data recovery; records the DepMap/PRISM local-only and unresolved-download-URL boundary and keeps causal/absolute claims closed |
| M | [Real PRISM/DepMap validation](notebooks/stage_m_real_validation.ipynb) | Zenodo 24386492 (CC BY 4.0; PRISM 19Q4 + DepMap 24Q4): real AUC for 376 cell lines × 544 drugs; Ridge held-out RMSE 0.175; BRAF/KRAS literature directions supported but not recovered by the model |
| N | [ERK mechanistic model and PRISM validation](notebooks/stage_n_erk_mechanistic.ipynb) | Real PRISM/DepMap: ERK module, non-black-box steady-state AUC model, 357/120 cell-line split, model RMSE 0.0501 vs per-drug 0.0531, BRAF/KRAS supported, NRAS NOT_TESTABLE |

## Toolchain

Scripts in `tools/` provide reproducible development workflows and are not runtime dependencies:

| Script | Purpose |
|---|---|
| [`tools/data/real_data_pipeline.py`](tools/data/real_data_pipeline.py) | Download full public sources, verify pinned byte counts and SHA-256 digests, unpack safely, rebuild, and byte-compare every real-data fixture |
| [`tools/data/make_*.py`](tools/data/) | Build a single deterministic fixture from full sources (supports separate data and output roots) |
| [`tools/verify/verify_real_data_snapshots.py`](tools/verify/verify_real_data_snapshots.py) | Verify every count, intensity, Reactome, and Rhea fixture through the production adapters |
| [`tools/verify/verify_audit_fixes.py`](tools/verify/verify_audit_fixes.py) | Re-verify that mathematical-foundation and software-contract audit fixes continue to hold |
| [`tools/verify/verify_stage_i_admission.py`](tools/verify/verify_stage_i_admission.py) | Verify the Stage I G4 admission gate: complete synthetic checklist `GO`, negative checklists `NO_GO`, pinned digests, and exit codes |
| [`tools/verify/verify_stage_i_demo.py`](tools/verify/verify_stage_i_demo.py) | Re-run Stage I synthetic discovery/identifiability/design-only/admission offline, emit JSON+Markdown, and check replay determinism |
| [`tools/data/stage_j_acquire.py`](tools/data/stage_j_acquire.py) | Stage J-1 controlled acquisition CLI: offline metadata desk review, explicit opt-in metadata `probe`, and authorized `import-local` byte/digest validation |
| [`tools/verify/verify_stage_j_demo.py`](tools/verify/verify_stage_j_demo.py) | Re-run the whole Stage J J-1→J-5 chain offline (desk-review NO_GO, synthetic panel, recovery/profile, simulation-only design, synthetic gate), emit JSON+Markdown, and check boundaries and replay |
| [`tools/data/stage_k_rebuild.py`](tools/data/stage_k_rebuild.py) | Stage K-1 relative rebuild CLI: offline synthetic fixture byte check (`--check --synthetic`) and read-only authorized local-EV2 ingestion with digest verification |
| [`tools/verify/verify_stage_k_recovery.py`](tools/verify/verify_stage_k_recovery.py) | Verify Stage K-4 synthetic recovery/refusal/equivalence-class/scorecard/digest replay, the closed numeric entry, and the offline boundary |
| [`tools/verify/verify_stage_k_demo.py`](tools/verify/verify_stage_k_demo.py) | Re-run the whole Stage K K-1→K-4 chain offline (synthetic rebuild, relative admission GO/NO_GO, E05 masking, synthetic equivalence-class recovery/scorecard), emit JSON+Markdown, and check boundaries and replay |
| [`tools/data/stage_l_sources.py`](tools/data/stage_l_sources.py) | Stage L-1 source-lock CLI: offline `--check --offline --fixture` metadata/byte/digest validation; `--probe`/`--download` are explicit opt-ins that only write outside the repository |
| [`tools/verify/verify_stage_l_catalog.py`](tools/verify/verify_stage_l_catalog.py) | Stage L-6 offline integration verifier: replays the whole L-1→L-5 fixture chain, catalog integrity and query counts, context/evidence/query expectations, closed gates and the `NO_GO` boundary |
| [`tools/data/stage_m_sources.py`](tools/data/stage_m_sources.py) | Stage M-1 source-lock/claim-table CLI: offline `--check --offline --fixture` metadata/byte/digest validation; `--probe`/`--download`/`--build-lock` are explicit opt-ins that only write outside the repository |
| [`tools/verify/verify_stage_m_demo.py`](tools/verify/verify_stage_m_demo.py) | Stage M-5 offline integration verifier: M-1 source lock/claim table, M-2 alignment/views/grouped splits, M-3 model/baselines/ablation/predict readiness, M-4 adjudication/negative controls/partial recovery/replay and the boundary; emits JSON+Markdown with classified exit codes |
| [`tools/verify/check_docs_links.py`](tools/verify/check_docs_links.py) | Validate relative documentation links, anchors, and stale path references |
| [`tools/build_notebooks.py`](tools/build_notebooks.py) | Rebuild or validate executable notebooks (`--check` validates without clearing outputs) |
| [`tools/verify/verify_install.py`](tools/verify/verify_install.py) | Import from an isolated install target and run an ODE simulation smoke test |

## Development and verification

From the repository root:

```bash
python -m pip install -e ".[notebooks]"

# Unit and regression tests
PYTHONPATH=src python -m unittest discover -s tests -v

# Syntax and documentation consistency
python -m compileall -q src tests tools
python tools/verify/check_docs_links.py

# Notebook outputs and figures (does not rewrite notebooks)
python tools/build_notebooks.py --check

# Real-data fixtures, audit regressions and install smoke test
python tools/data/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python tools/verify/verify_real_data_snapshots.py
python tools/verify/verify_audit_fixes.py
rm -rf .install-smoke
python -m pip install --no-deps --target .install-smoke/site .
(cd .install-smoke && python -I ../tools/verify/verify_install.py --site site)

# Stage H: structural fixture, KEGG-like fixture, and executable demo (all offline)
PYTHONPATH=src python tools/verify/verify_stage_h_fixtures.py
PYTHONPATH=src python tools/verify/verify_kegg_like_fixture.py
PYTHONPATH=src python tools/verify/verify_stage_h_demo.py

# Stage I: G4 admission and synthetic mechanism-discovery demo (all offline)
PYTHONPATH=src python tools/verify/verify_stage_i_admission.py
PYTHONPATH=src python tools/verify/verify_stage_i_demo.py --json /tmp/stage-i-demo.json --markdown /tmp/stage-i-demo.md

# Stage J: metadata desk review, J-4/J-5 verification, and J-6 integration demo (all offline)
PYTHONPATH=src python tools/data/stage_j_acquire.py report --offline tests/fixtures/stage_j_catalog
PYTHONPATH=src python tools/verify/verify_stage_j_recovery.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_j_design.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_j_demo.py --offline --check-no-go --synthetic-smoke --json /tmp/stage-j-demo.json --markdown /tmp/stage-j-demo.md

# Stage K: relative rebuild, relative admission, synthetic discovery scoring, and the K-6 integration demo (all offline)
PYTHONPATH=src python tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stage_k_*.py'
PYTHONPATH=src python tools/verify/verify_stage_k_recovery.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_k_demo.py --offline --check-no-go --synthetic-smoke --json /tmp/stage-k-demo.json --markdown /tmp/stage-k-demo.md

# Stage L: source lock, catalog/context/evidence/query fixtures, and the L-6 integration verifier (all offline)
python tools/data/stage_l_sources.py --check --offline --fixture
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stage_l_*.py'
PYTHONPATH=src python tools/verify/verify_stage_l_catalog.py --offline --fixture --json /tmp/stage-l-verify.json --markdown /tmp/stage-l-verify.md

# Stage M: source lock/claim table, M-2/M-3/M-4 tests, and the M-5 integration verifier (all offline)
python tools/data/stage_m_sources.py --check --offline --fixture
PYTHONPATH=src python -m pytest tests/test_stage_m_*.py -q
PYTHONPATH=src python tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke --json /tmp/stage-m-demo.json --markdown /tmp/stage-m-demo.md
```

GitHub Actions runs the same checks on Python 3.11 / 3.12 / 3.13, builds a wheel to validate package metadata, and runs the install smoke test from outside the repository. The audit reference environment is **Python 3.12.2, NumPy 1.26.4, SciPy 1.15.3**; it reproduces the audit conclusions without replacing the cross-version CI matrix.

Running `tools/build_notebooks.py` without arguments **rebuilds every notebook and clears saved outputs**; run it only when regenerating examples. Use `--check` for routine validation.

## Full real-data sources

The repository contains only small deterministic fixtures; full upstream files are never committed. To re-download and rebuild all fixtures on a machine with network access:

```bash
python3 -m venv "$HOME/aivc_data/pipeline-venv"
"$HOME/aivc_data/pipeline-venv/bin/pip" install 'openpyxl>=3.1,<4'
"$HOME/aivc_data/pipeline-venv/bin/python" tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

The pipeline safely unpacks only declared 10x archive members, rebuilds fixtures in a temporary directory, and compares outputs byte-for-byte; it never overwrites versioned fixtures. Upstream drift, HTTP errors, or any file difference aborts the run. Provenance and licenses are documented in [data sources](docs/data-sources.md).

## Scientific boundaries

- Real omics data enter the **observation layer only**: F0 uses a fixed 10x Genomics PBMC 1k (v3, CC BY 4.0) raw-UMI subset; F1 uses PRIDE PXD006847 MaxQuant LFQ intensities (EBI Terms of Use) and PLOS Biology 2024 LC-MS metabolite peak areas (CC BY 4.0; the source is a **dsGFP-control sample of *Anopheles gambiae* embryos**, NCBI taxon 7165). These data do not constitute real-cell fitting, absolute molecule numbers, absolute concentrations, absolute rates, or unique kinetic conclusions.
- The real part of E2 is limited to **fixed-release, fixed-digest Reactome minimal snapshot structure**; kinetic overlays are separately registered synthetic assumptions, and database records never supply rates or parameters. Rhea adaptation likewise provides only fixed reaction structure, ChEBI mappings, and UniProt enzyme evidence; the three exact *Drosophila melanogaster* (taxon 7227) enzyme annotations are unreviewed (TrEMBL) and must not be called measured kinetics. That fruit-fly evidence is **independent of the mosquito data**: it is not *Anopheles* experimental evidence and does not constitute same-species validation. Binding the *Anopheles* metabolome to the *Drosophila* Rhea slice is rejected cross-taxon (taxon 7165 ≠ 7227) with `E-CONTEXT-001`; the integration decision is `NO_GO`, and only observation-layer analysis is retained.
- Pathway assembly and constraint injection only construct or evaluate specifications and never enable `simulate / fit / identify`; when time, calibration, boundary, or mechanistic evidence is missing, the corresponding claims remain rejected or `NOT_TESTABLE`.
- Raw-count likelihoods and `SOFT` statistical residuals are evaluated separately; the same conditional likelihood must not enter an objective twice, and observation binding must not rewrite reaction structure.
- Capture efficiency, instrument response factors, log-scale noise and detection limits, kinetic overlays, and initial values are declared inputs rather than parameters identified from the same dataset. Single-slice panels provide no physical time derivatives, rates, or individual trajectories; relative intensity is not absolute concentration, protein abundance is not activity, and static metabolite concentration is not flux.
- The three real datasets in the Stage E demo come from **distinct biological contexts** (human PBMC, human HeLa, *Anopheles gambiae* embryo): only same-cell, same-context PBMC transcriptome and surface-protein counts may be joined; cross-context joins are rejected with `E-CONTEXT-001`.
- The reference textbook (雷锦志, *Systems Biology: Modeling, Analysis, and Simulation*, Shanghai Scientific & Technical Publishers, 2010) is cited as the source of mathematical objects and formulas; verbatim page transcriptions and the issue registry are not redistributed for copyright reasons.
- The Stage H human HK→GPI→PFK reaction structure comes from a fixed Reactome release 98 snapshot (CC0 1.0), while every executable parameter is a project-**declared synthetic** demonstration value — not a measurement, fit, or database kinetics. `simulate_ready` holds only for that declared overlay, `fit_ready` / `identify_ready` stay closed, and G4 remains `NO_GO`. The slice ends at an explicit F16BP boundary; it excludes PK, aldolase, the intermediate span, and NAD(H), and it claims neither complete glycolysis nor total-carbon conservation.
- Stage I mechanism recovery, identifiability and active-design results are all **self-authored synthetic-benchmark or simulation** output, not real-data fitting, real mechanism recovery, or causal claims. Real-data admission stays `NO_GO`; PXD003660 is only a priority re-review candidate (missing an external quantitative anchor covering the target analytes, a pre-registration, and other required evidence), and the active design is used for simulation ranking only — it connects no device and executes no experiment.
- Stage K relative admission, hidden-edge masking and synthetic retrospective discovery are likewise **self-authored synthetic fixtures and benchmarks only**: the K-1 synthetic fixture (CC0) rebuilds byte-for-byte, the K-2 relative `GO` holds only for synthetic evidence, and the K-4 E05 edge is `RECOVERED` only as the declared equivalence class `{K-M2, K-M7.MEK, K-M7.TERM}` without identifying the exact molecular node. The full real EV2 intensity table, raw spectra and measured fit products (PRIDE PXD062515; dataset CC0 1.0, article CC BY 4.0) remain `local_only` and are not committed; without authorized local bytes, per-input linearity evidence and a pre-registration, real admission stays `NO_GO` (`g4_evaluated=false`), `fit_ready`/`identify_ready` stay `false`, and the exploratory route is only a declared-reference response-scale diagnostic — never a `GO`, an absolute calibration, or a causal claim.
- Stage L catalogs, cell contexts and evidence-grade queries are for **discovery, explanation and review only**: the committed catalog rows are **self-authored synthetic fixtures** (CC0 1.0), while the full Reactome 98 / SGD / CL / Uberon / CLO releases stay `local_only` and are never committed. The recorded full-build scale (3,740 pathways, 26,905 entities, 219,263 graded E0–E2 evidence rows) is not an online query result of any notebook or CI job. Only `catalog_query_ready` may become true; `overlay_ready` / `g4_ready` / `fit_ready` / `identify_ready` / `execute_ready` stay `false`, and the H/I/K seam stays `NO_GO`. E2 means a traceable SGD phenotype observation, never pathway activation, kinetics or a causal conclusion; catalog rows carry no rates, parameters or executable model.
- Stage M cell-state prediction and literature-claim review **use self-authored synthetic fixtures only** (CC0 1.0); no real DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 bytes are downloaded, read or committed. The real full matrices stay `local_only`, the five real sources in the fixture lock declare empty `download_urls`, and per-file bytes/SHA-256 remain `unverified` until an explicitly opted-in download. CCLE RPPA does not inherit the main-resource licence and is excluded from phase 1. The model may be `predict_ready` only on the declared held-out cell lines and the synthetic validation may be `validation_ready`; `mechanism_claim_ready`/`causal_claim_ready`/`absolute_claim_ready` stay `false`, and no result may be stated as causal, clinical, prospective validation or an absolute IC50. The synthetic RMSE 0.508 and the four `SUPPORTED` adjudications are not real drug-response conclusions.

## Citation and license

- Code: Apache License 2.0 (see [LICENSE](LICENSE)).
- Documentation and notebook prose: CC BY 4.0 (see [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)).
- Third-party data and reference material: see [NOTICE](NOTICE) and [data sources](docs/data-sources.md).
- Citation metadata: [CITATION.cff](CITATION.cff).

Reuse, recombination, and extension are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing.
