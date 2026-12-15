"""Core use must work without the notebook extra."""

from pathlib import Path
import subprocess
import sys
import unittest


class OptionalPlottingTest(unittest.TestCase):
    def test_core_import_without_matplotlib(self):
        code = r'''
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["matplotlib"] = None
import cytoweave as cw
from cytoweave import stage_o_erk_solver

spec = cw.erk_diagram_spec()
assert not cw.validate_pathway_diagram(spec)
for function, args in [(cw.draw_pathway_diagram, (spec,)),
                       (cw.render_pathway_diagram, (spec, "unused.svg"))]:
    try:
        function(*args)
    except ModuleNotFoundError as exc:
        assert 'pip install "cytoweave[notebooks]"' in str(exc)
    else:
        raise AssertionError("plotting should require matplotlib")
'''
        src = Path(__file__).resolve().parents[1] / "src"
        subprocess.run([sys.executable, "-I", "-c", code, str(src)], check=True)
