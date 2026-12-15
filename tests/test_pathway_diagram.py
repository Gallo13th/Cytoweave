"""Tests for the deterministic SBGN-inspired pathway diagram renderer."""

from __future__ import annotations

import re
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from cytoweave import stage_n_pathways
from cytoweave.pathway_diagram import (
    DiagramEdge,
    DiagramNode,
    DiagramSpec,
    draw_pathway_diagram,
    erk_diagram_spec,
    render_pathway_diagram,
    validate_diagram,
)


class ErkDiagramTests(unittest.TestCase):
    def test_declared_erk_diagram_is_valid(self) -> None:
        spec = erk_diagram_spec()
        self.assertEqual(validate_diagram(spec), ())
        self.assertGreaterEqual(len(spec.nodes), 8)
        self.assertGreaterEqual(len(spec.edges), 8)

    def test_diagram_covers_every_stage_n_module_node_and_edge(self) -> None:
        spec = erk_diagram_spec()
        diagram_nodes = {node.node_id for node in spec.nodes}
        module_nodes = {node.node_id for node in stage_n_pathways.PATHWAY_MODULE.nodes}
        self.assertTrue(module_nodes.issubset(diagram_nodes))
        # Module edges are stored by semantic edge ids; the diagram uses its own
        # E1..E5 + feedback ids.  Check all non-feedback module sources/targets.
        represented = {(edge.source, edge.target) for edge in spec.edges}
        for edge in stage_n_pathways.PATHWAY_MODULE.edges:
            if edge.is_feedback:
                self.assertIn(("DUSP6", "ERK"), represented)
            else:
                self.assertIn((edge.source, edge.target), represented)

    def test_drug_inhibition_edges_are_drawn_for_raf_and_mek(self) -> None:
        spec = erk_diagram_spec()
        inhibitions = {(edge.source, edge.target) for edge in spec.edges if edge.kind == "inhibition"}
        self.assertIn(("RAF_DRUG", "RAF"), inhibitions)
        self.assertIn(("MEK_DRUG", "MEK"), inhibitions)

    def test_feedback_edge_is_negative_and_curved(self) -> None:
        spec = erk_diagram_spec()
        feedback = [edge for edge in spec.edges if edge.kind == "feedback"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual((feedback[0].source, feedback[0].target), ("DUSP6", "ERK"))
        self.assertNotEqual(feedback[0].curvature, 0.0)

    def test_digest_is_stable_and_mutation_sensitive(self) -> None:
        first, second = erk_diagram_spec(), erk_diagram_spec()
        self.assertEqual(first.digest, second.digest)
        changed = DiagramSpec(
            diagram_id=first.diagram_id, title=first.title + " ", width=first.width,
            height=first.height, nodes=first.nodes, edges=first.edges,
        )
        self.assertNotEqual(first.digest, changed.digest)

    def test_render_png_and_svg(self) -> None:
        spec = erk_diagram_spec()
        with tempfile.TemporaryDirectory() as tmp:
            png = render_pathway_diagram(spec, Path(tmp) / "erk.png")
            svg = render_pathway_diagram(spec, Path(tmp) / "erk.svg")
            self.assertGreater(png.stat().st_size, 20_000)
            self.assertGreater(svg.stat().st_size, 5_000)
            svg_text = svg.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            for label in ("EGFR", "RAS-GTP", "RAF", "MEK", "ERK", "DUSP6"):
                self.assertIn(label, svg_text)

    def test_svg_render_is_deterministic(self) -> None:
        spec = erk_diagram_spec()
        with tempfile.TemporaryDirectory() as tmp:
            one = render_pathway_diagram(spec, Path(tmp) / "a.svg")
            two = render_pathway_diagram(spec, Path(tmp) / "b.svg")
            self.assertEqual(one.read_bytes(), two.read_bytes())

    def test_save_failure_restores_style_and_closes_figure(self) -> None:
        import matplotlib.pyplot as plt

        before = plt.get_fignums()
        with matplotlib.rc_context({"svg.hashsalt": "caller"}):
            with patch("matplotlib.figure.Figure.savefig", side_effect=OSError("save failed")):
                with self.assertRaisesRegex(OSError, "save failed"):
                    render_pathway_diagram(erk_diagram_spec(), "failed.svg")
            self.assertEqual(matplotlib.rcParams["svg.hashsalt"], "caller")
        self.assertEqual(plt.get_fignums(), before)

    def test_draw_returns_figure_and_axis(self) -> None:
        import matplotlib.pyplot as plt

        fig, ax = draw_pathway_diagram(erk_diagram_spec())
        self.assertIs(fig, ax.figure)
        self.assertGreaterEqual(len(ax.patches), 8)
        self.assertGreaterEqual(len(ax.lines), 2)
        plt.close(fig)


class ValidationTests(unittest.TestCase):
    def test_overlap_is_rejected(self) -> None:
        spec = DiagramSpec(
            diagram_id="x", title="x", width=5, height=4,
            nodes=(
                DiagramNode("a", "A", "kinase", 1, 1),
                DiagramNode("b", "B", "kinase", 1.1, 1.1),
            ),
            edges=(),
        )
        errors = validate_diagram(spec)
        self.assertTrue(any("overlap" in error for error in errors))

    def test_out_of_bounds_is_rejected(self) -> None:
        spec = DiagramSpec(
            diagram_id="x", title="x", width=2, height=2,
            nodes=(DiagramNode("a", "A", "kinase", 1.8, 1.8),), edges=(),
        )
        self.assertTrue(any("outside canvas" in error for error in validate_diagram(spec)))

    def test_unknown_edge_endpoint_is_rejected(self) -> None:
        spec = DiagramSpec(
            diagram_id="x", title="x", width=5, height=4,
            nodes=(DiagramNode("a", "A", "kinase", 1, 1),),
            edges=(DiagramEdge("e", "a", "missing", "activation"),),
        )
        self.assertTrue(any("unknown node" in error for error in validate_diagram(spec)))

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DiagramNode("a", "A", "not-a-kind", 1, 1)
        with self.assertRaises(ValueError):
            DiagramEdge("e", "a", "b", "not-a-kind")

    def test_self_edge_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DiagramEdge("e", "a", "a", "activation")


if __name__ == "__main__":
    unittest.main()
