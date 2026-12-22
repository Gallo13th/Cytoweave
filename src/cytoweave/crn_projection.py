"""Explicit reaction complexes. Projection makes no assertion about kinetics."""

from dataclasses import dataclass
from .specs import ModelSpec, ReactionSpec, stable_digest


@dataclass(frozen=True)
class Projection:
    states: tuple[str, ...]
    channels: tuple[str, ...]
    species: tuple[tuple[str, str | None], ...]
    compartments: tuple[str | None, ...]
    sources: tuple[tuple[int, ...], ...]
    targets: tuple[tuple[int, ...], ...]
    model_digest: str

    @property
    def net(self):
        return tuple(
            tuple(b[i] - a[i] for a, b in zip(self.sources, self.targets, strict=True))
            for i in range(len(self.states))
        )

    @property
    def structural_digest(self):
        return stable_digest(
            (
                "crn-v1",
                self.states,
                self.channels,
                self.species,
                self.compartments,
                self.sources,
                self.targets,
            )
        )

    def network(self):
        return dict(
            numSpecies=len(self.states),
            reactions=[
                dict(source=list(a), target=list(b))
                for a, b in zip(self.sources, self.targets, strict=True)
            ],
        )


def _index(items):
    result = {item.id: item for item in items}
    if len(result) != len(items) or any(type(k) is not str or not k for k in result):
        raise ValueError("duplicate or invalid identifier")
    return result


def project(model: ModelSpec) -> Projection:
    if not isinstance(model, ModelSpec) or not all(
        isinstance(r, ReactionSpec) for r in model.channels
    ):
        raise ValueError("requires explicit reaction channels")
    states, channels = model.state_order, model.channel_order
    for axis in (states, channels):
        if (
            not axis
            or any(type(k) is not str or not k for k in axis)
            or len(set(axis)) != len(axis)
        ):
            raise ValueError("empty or ambiguous axis")
    rs, vs, es = map(_index, (model.channels, model.variables, model.entities))
    if set(rs) != set(channels) or (vs and not set(states) <= vs.keys()):
        raise ValueError("incomplete ordering")
    species = []
    for k in states:
        entity = vs[k].entity_id if vs else k
        if es and entity not in es:
            raise ValueError("unknown entity")
        if vs and (vs[k].shape or vs[k].axes):
            raise ValueError("expand tensor state first")
        species.append((entity, es[entity].compartment if es else None))

    def row(side):
        if not set(side) <= set(states) or any(
            type(c) is not int or c <= 0 for c in side.values()
        ):
            raise ValueError("unknown species or invalid multiplicity")
        return tuple(side.get(k, 0) for k in states)

    ordered = [rs[k] for k in channels]
    return Projection(
        states,
        channels,
        tuple(species),
        tuple(r.compartment for r in ordered),
        tuple(row(r.reactants) for r in ordered),
        tuple(row(r.products) for r in ordered),
        model.model_digest,
    )
