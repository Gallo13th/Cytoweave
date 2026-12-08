"""End-to-end replay and interpretation regressions for the control-only report."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.verify.run_control_retrospective import FIXTURE, ROOT, run


class ControlRetrospective(unittest.TestCase):
    def test_stored_report_replays_from_pinned_bytes(self):
        stored = json.loads((ROOT / 'docs/reports/control-retrospective/results.json').read_text())
        current = run()
        self.assertEqual(current, stored)
        self.assertEqual(set(current['heldout']), {'1','2','3'})
        for series in current['training']['analytes']:
            self.assertEqual(series['times_h'], [6.,24.])
        for heldout in current['heldout'].values():
            self.assertEqual(heldout['training_digest'], current['training_digest'])
            for a in heldout['analytes']:
                self.assertEqual([p['time_h'] for p in a['points']], [38.])

    def test_persistent_baseline_and_empty_candidate_are_retained(self):
        rows = run()['results']
        for a in ('UDP','UTP'):
            self.assertIsNone(rows[a]['prediction_38'])
            self.assertIsNotNone(rows[a]['baseline_median_fold_error'])
        self.assertGreater(rows['UMP']['holdout_median_fold_error'],rows['UMP']['baseline_median_fold_error'])
        self.assertEqual(rows['UDP_glucose']['train']['outcome'], 'AMBIGUOUS')

    def test_changed_workbook_projection_is_refused_even_if_sha_field_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'changed.json'; data = json.loads(FIXTURE.read_text()); data['values']['UMP'][0] *= 1.02
            p.write_text(json.dumps(data));
            with self.assertRaisesRegex(ValueError,'projection changed'):
                run(p)
