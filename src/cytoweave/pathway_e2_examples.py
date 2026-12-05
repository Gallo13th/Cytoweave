"""Real Reactome structure plus an explicitly synthetic E2 kinetic overlay.

The reaction record comes from the pinned release-98 snapshot.  The mass-action
law below is only an executable adapter demonstration: it is not supplied or
endorsed by Reactome, and ``k_bind`` deliberately has no default numerical value.
"""

from __future__ import annotations

from pathlib import Path

from .pathway import EvidenceRecord
from .pathway_source import (
    EntityMapEntry,
    EntityMapSpec,
    adapt_reactome_snapshot,
    load_reactome_snapshot,
)
from .rates import mass_action
from .specs import ParameterSpec


MAD1_REACTION_ID = "R-HSA-141409"
MAD1_REACTION_VERSION = "R-HSA-141409.4"
MAD1_SNAPSHOT_DIGEST = "22eec27a8fbac47c229fc6c89d7abdd399191a55f2c90f5f6d24ba34bb436a53"


def default_mad1_snapshot_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "reactome_mad1_release98.json"


def load_mad1_snapshot(path: str | Path | None = None):
    return load_reactome_snapshot(
        default_mad1_snapshot_path() if path is None else path,
        expected_release="98",
        expected_digest=MAD1_SNAPSHOT_DIGEST,
    )


def mad1_entity_map() -> EntityMapSpec:
    """Map versioned physical entities to stable Reactome identities exactly."""

    return EntityMapSpec(
        map_version="reactome-mad1-identity-v1",
        source_release="98",
        entries=(
            EntityMapEntry("R-HSA-141433", "R-HSA-141433.1", "reactome:R-HSA-141433"),
            EntityMapEntry("R-HSA-375305", "R-HSA-375305.3", "reactome:R-HSA-375305"),
            EntityMapEntry("R-HSA-141441", "R-HSA-141441.2", "reactome:R-HSA-141441"),
        ),
    )


def mad1_kinetic_overlay():
    """Return a synthetic second-order rate declaration with no numerical binding."""

    dag = mass_action(
        "binding_rate",
        {"R-HSA-141433": 1, "R-HSA-375305": 1},
        "k_bind",
        form="power_law",
        unit="mM/s",
        metadata={"data_role": "synthetic_kinetic_overlay_not_reactome"},
    )
    evidence = EvidenceRecord(
        evidence_id="mad1-synthetic-kinetic-overlay-v1",
        source="Cytoweave E2 executable contract",
        version="1",
        evidence_level="synthetic_kinetic_assumption",
        statement="A continuous second-order law used only to test adaptation; no measured biological rate is claimed.",
    )
    from .pathway_source import KineticOverlay

    return KineticOverlay(
        overlay_id="mad1-synthetic-mass-action-v1",
        reaction_id=MAD1_REACTION_ID,
        reaction_version=MAD1_REACTION_VERSION,
        rate_dag=dag,
        parameters=(ParameterSpec(
            "k_bind", "1/(mM*s)", "nonnegative", trainable=True, bounds=(0.0, None),
        ),),
        evidence=evidence,
        assumption="Continuous well-mixed power-law mass action for adapter verification only.",
    )


def adapt_mad1_example(snapshot_path: str | Path | None = None):
    return adapt_reactome_snapshot(
        load_mad1_snapshot(snapshot_path),
        module_id="mad1_kinetochore_binding",
        module_version="1.0.0",
        entity_map=mad1_entity_map(),
        kinetic_overlays=(mad1_kinetic_overlay(),),
        variable_unit="mM",
        owner="mad1_binding_core",
    )


__all__ = [
    "MAD1_REACTION_ID", "MAD1_REACTION_VERSION", "MAD1_SNAPSHOT_DIGEST",
    "adapt_mad1_example", "default_mad1_snapshot_path", "load_mad1_snapshot",
    "mad1_entity_map", "mad1_kinetic_overlay",
]
