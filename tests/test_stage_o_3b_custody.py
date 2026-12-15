"""Offline synthetic custody tests. No real input or custodian directory."""

import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cytoweave.stage_o_3b_custody import AlreadyOpened, Custody
from tools.verify import verify_stage_o_3b as cli


def _open(root, attempt):
    return Custody(root, str(attempt) * 64, "a" * 64, "b" * 64).unseal(
        study="test", holdout="c" * 64, rule=str(attempt) * 64,
        config="d" * 64, predictions=str(attempt) * 64,
    )


def _worker(root, start, results, attempt):
    start.wait(30)
    try:
        results.put(_open(root, attempt))
    except AlreadyOpened:
        results.put("duplicate")


class CustodyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.labels = self.root / "responses.json"
        self.labels.write_text("[1.0]")

    def test_concurrent_open_and_restart(self):
        ctx = mp.get_context("spawn")
        start, results = ctx.Event(), ctx.Queue()
        workers = [ctx.Process(target=_worker, args=(self.root, start, results, i))
                   for i in range(3)]
        for worker in workers:
            worker.start()
        start.set()
        for worker in workers:
            worker.join(60)
            if worker.is_alive():
                worker.kill()
                worker.join()
            self.assertEqual(worker.exitcode, 0)
        replies = [results.get(timeout=5) for _ in workers]
        self.assertCountEqual(replies, [[1.0], "duplicate", "duplicate"])
        receipt, = self.root.glob("*.receipt.json")
        self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
        original = receipt.read_bytes()
        self.labels.unlink()
        with self.assertRaises(AlreadyOpened):
            _open(self.root, 4)
        self.assertEqual(original, receipt.read_bytes())

    def test_failure_after_reservation_is_final(self):
        self.labels.write_text("invalid")
        with self.assertRaises(json.JSONDecodeError):
            _open(self.root, 1)
        self.labels.write_text("[2.0]")
        with self.assertRaises(AlreadyOpened):
            _open(self.root, 2)

    def test_failed_sync_never_reads_or_retries(self):
        with patch("os.fsync", side_effect=OSError), patch.object(Path, "read_text") as read:
            with self.assertRaises(OSError):
                _open(self.root, 1)
            read.assert_not_called()
        with self.assertRaises(AlreadyOpened):
            _open(self.root, 2)

    def test_refusal_preserves_existing_reports(self):
        path = self.root / "first.json"
        args = ["--root", str(self.root), "--out", str(path), "--quiet"]
        self.assertEqual(cli.main(args), cli.EXIT_REFUSAL)
        files = [path, path.with_suffix(".md")]
        before = [p.read_bytes() for p in files]
        self.assertEqual(cli.main(args), cli.EXIT_REPLAY)
        self.assertEqual([p.read_bytes() for p in files], before)
        self.assertFalse(list(self.root.glob("*.receipt.json")))

    def test_legacy_real_root_rejected_before_loading(self):
        lock = self.root / "lock.json"
        lock.write_text(json.dumps({"schema": cli.ARTIFACT_SCHEMA,
                                    "profile": cli.contract_module.PROFILE_REAL, "anchors": [{}]}))
        with patch.object(cli, "_local_dataset") as load:
            payload, status = cli._run_local(self.root, lock, None)
            self.assertEqual(status, cli.EXIT_REFUSAL)
            self.assertIn("missing_separate_custody", payload["reasons"])
            load.assert_not_called()

    def test_unmasked_row_refused_before_fit_or_open(self):
        from types import SimpleNamespace

        root = self.root / "masked"
        root.mkdir()
        lock = self.root / "contract.json"
        lock.write_text(json.dumps({"schema": cli.ARTIFACT_SCHEMA,
                                    "profile": cli.contract_module.PROFILE_REAL, "anchors": [{}]}))
        table = SimpleNamespace(cell_ids=["train", "sealed"], values=[[2.0], [1.0]])
        contract = SimpleNamespace(split=SimpleNamespace(revision_fit_cell_ids=["train"]))
        with (patch.object(cli, "REAL_ROOT", self.root),
              patch.object(cli, "_local_dataset", return_value=SimpleNamespace(table=table)),
              patch.object(cli, "_local_contract", return_value=contract),
              patch.object(cli.fit_module, "build_fit_dataset") as fit,
              patch.object(Custody, "unseal") as unseal):
            payload, status = cli._run_local(root, lock, None)
            self.assertEqual(status, cli.EXIT_REFUSAL)
            self.assertIn("unmasked_nontraining_rows", payload["reasons"])
            fit.assert_not_called()
            unseal.assert_not_called()
