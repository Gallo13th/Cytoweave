# cytoweave/channel_edit.py
from dataclasses import dataclass, replace

from .specs import ModelSpec, ReactionSpec

_ACTIONS = {"add", "delete", "replace"}


def _id(rs):
    if not isinstance(rs, ReactionSpec):
        raise ValueError("expected ReactionSpec")
    rid = getattr(rs, "id", None)
    if not isinstance(rid, str) or not rid:
        raise ValueError("invalid ReactionSpec id")
    return rid


@dataclass(frozen=True)
class Edit:
    action: str
    channel: str
    before: ReactionSpec | None
    after: ReactionSpec | None

    def __post_init__(self):
        if self.action not in _ACTIONS:
            raise ValueError("invalid action")
        if not isinstance(self.channel, str) or not self.channel:
            raise ValueError("invalid channel")
        if self.action == "add":
            if self.before is not None or _id(self.after) != self.channel:
                raise ValueError("invalid add")
        elif self.action == "delete":
            if self.after is not None or _id(self.before) != self.channel:
                raise ValueError("invalid delete")
        else:
            if _id(self.before) != self.channel or _id(self.after) != self.channel:
                raise ValueError("invalid replace")
            if self.before == self.after:
                raise ValueError("no-op edit")


def _validate(rs, states):
    _id(rs)
    for side in (rs.reactants, rs.products):
        if not set(side) <= states or any(
            type(v) is not int or v <= 0 for v in side.values()
        ):
            raise ValueError("invalid complex")


def _model_channels(model):
    if not isinstance(model, ModelSpec):
        raise ValueError("expected ModelSpec")
    channels = tuple(model.channels)
    order = tuple(model.channel_order)
    ids = [_id(x) for x in channels]
    states = set(model.state_order)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate channel id")
    if len(order) != len(set(order)) or set(order) != set(ids):
        raise ValueError("nonexplicit channels")
    for rs in channels:
        _validate(rs, states)
    return channels, order


def model_digest(model):
    _model_channels(model)
    return model.model_digest


def apply_edit(model, edit):
    if not isinstance(edit, Edit):
        raise ValueError("expected Edit")
    channels, order = _model_channels(model)
    by_id = {_id(x): x for x in channels}
    exists = edit.channel in by_id

    if edit.action == "add":
        if exists:
            raise ValueError("duplicate id")
        channels = channels + (edit.after,)
        order = order + (edit.channel,)
    elif edit.action == "delete":
        if not exists:
            raise ValueError("missing channel")
        if by_id[edit.channel] != edit.before:
            raise ValueError("content mismatch")
        channels = tuple(x for x in channels if _id(x) != edit.channel)
        order = tuple(x for x in order if x != edit.channel)
    else:
        if not exists:
            raise ValueError("missing channel")
        if by_id[edit.channel] != edit.before:
            raise ValueError("content mismatch")
        channels = tuple(edit.after if _id(x) == edit.channel else x for x in channels)

    updated = replace(model, channels=channels, channel_order=order)
    _model_channels(updated)
    return updated


@dataclass(frozen=True)
class AuditRecord:
    parent_digest: str
    child_digest: str
    edit: Edit


def replay(model, record):
    if not isinstance(record, AuditRecord) or not isinstance(record.edit, Edit):
        raise ValueError("invalid record")
    if model_digest(model) != record.parent_digest:
        raise ValueError("parent digest mismatch")
    child = apply_edit(model, record.edit)
    if model_digest(child) != record.child_digest:
        raise ValueError("child digest mismatch")
    return child
