"""Local POSIX custody for the Stage O-3b revision. Never remove reservations."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .specs import stable_digest


REAL_ROOT = Path.home() / ".cytoweave" / "stage-o-3b"


class AlreadyOpened(Exception):
    """A reservation exists, including an interrupted or incomplete attempt."""


def write_once(path: Path, text: str) -> None:
    """Fail closed on collision, partial write, or unavailable durable storage."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@dataclass(frozen=True)
class Custody:
    """An already provisioned directory, with a separate read-only response file."""

    root: Path
    contract: str
    support: str
    observations: str

    def _reserve(self, *, study: str, holdout: str, rule: str, config: str,
                predictions: str) -> Path:
        identity = {"study": study, "holdout": holdout}
        receipt = {**identity, "rule": rule, "config": config,
                   "predictions": predictions, "contract": self.contract,
                   "support": self.support, "observations": self.observations}
        for key, value in receipt.items():
            if not isinstance(value, str) or not (
                value.strip() if key == "study" else re.fullmatch("[0-9a-f]{64}", value)
            ):
                raise ValueError(f"invalid reservation field: {key}")
        path = self.root / (stable_digest(identity) + ".receipt.json")
        try:
            write_once(path, json.dumps(receipt, sort_keys=True) + "\n")
        except FileExistsError as exc:
            raise AlreadyOpened("one_shot_already_unsealed") from exc
        return path

    def unseal(self, **reservation: str) -> list[float]:
        self._reserve(**reservation)
        values = json.loads((self.root / "responses.json").read_text(encoding="utf-8"))
        if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
            raise ValueError("expected a numeric response vector")
        return values
