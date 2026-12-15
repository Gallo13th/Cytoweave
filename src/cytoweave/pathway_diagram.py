"""Deterministic SBGN-inspired pathway diagrams for Cytoweave.

This module is a small, dependency-light renderer used by the Stage N ERK
notebook and report.  It deliberately does NOT download KEGG/Reactome images:
KEGG pathway images are not redistributable under the repository policy, GO
is an ontology rather than a diagram renderer, and an external image cannot
show the exact fitted module/edge set.  The renderer draws a declared graph
with fixed coordinates, so the output is offline, deterministic and licensed
with the repository.

Glyphs follow the SBGN visual vocabulary in spirit (not a full SBGN
implementation): receptor/protein boxes, activation arrows, inhibition
T-bars, transcriptional-induction dashed arrows and a curved feedback edge.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        if exc.name not in {"matplotlib", "matplotlib.pyplot"}:
            raise
        raise ModuleNotFoundError(
            'Pathway plotting requires Matplotlib. Run pip install "cytoweave[notebooks]"',
            name=exc.name,
        ) from exc
    return plt


NODE_KINDS = frozenset({"receptor", "gtpase", "kinase", "phosphatase", "drug", "input"})
EDGE_KINDS = frozenset({"activation", "inhibition", "feedback", "transcription", "transport"})

KIND_STYLE: Mapping[str, Mapping[str, Any]] = {
    "receptor": {"face": "#dce9f5", "edge": "#1f4e79", "shape": "round,pad=0.05,rounding_size=0.12"},
    "gtpase": {"face": "#e8f3e8", "edge": "#2e6b3a", "shape": "round,pad=0.05,rounding_size=0.28"},
    "kinase": {"face": "#f5ecd8", "edge": "#7a5a16", "shape": "round,pad=0.05,rounding_size=0.06"},
    "phosphatase": {"face": "#f7e1dc", "edge": "#8a2d1f", "shape": "round,pad=0.05,rounding_size=0.06"},
    "drug": {"face": "#efe6f7", "edge": "#5b3f7a", "shape": "round,pad=0.05,rounding_size=0.18"},
    "input": {"face": "#f2f2f2", "edge": "#555555", "shape": "round,pad=0.05,rounding_size=0.18"},
}
EDGE_STYLE: Mapping[str, Mapping[str, Any]] = {
    "activation": {"color": "#1f4e79", "style": "-", "width": 1.5, "arrow": "-|>"},
    "inhibition": {"color": "#b2182b", "style": "-", "width": 1.6, "arrow": "inhibit"},
    "feedback": {"color": "#b26b00", "style": "--", "width": 1.5, "arrow": "inhibit"},
    "transcription": {"color": "#6b6b6b", "style": "--", "width": 1.2, "arrow": "-|>"},
    "transport": {"color": "#4d4d4d", "style": ":", "width": 1.2, "arrow": "-|>"},
}


@dataclass(frozen=True)
class DiagramNode:
    """One glyph in a pathway diagram (coordinates in canvas units)."""

    node_id: str
    label: str
    kind: str
    x: float
    y: float
    width: float = 1.15
    height: float = 0.52
    sublabel: str = ""

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise ValueError(f"unknown node kind {self.kind!r}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("node size must be positive")

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)


@dataclass(frozen=True)
class DiagramEdge:
    """One directed edge with SBGN-like semantics."""

    edge_id: str
    source: str
    target: str
    kind: str
    label: str = ""
    curvature: float = 0.0
    control_points: tuple[tuple[float, float], ...] = ()
    label_dx: float = 0.0
    label_dy: float = 0.12

    def __post_init__(self) -> None:
        if self.kind not in EDGE_KINDS:
            raise ValueError(f"unknown edge kind {self.kind!r}")
        if self.source == self.target:
            raise ValueError("self edges are not supported")


@dataclass(frozen=True)
class DiagramSpec:
    """A complete, deterministic pathway diagram declaration."""

    diagram_id: str
    title: str
    width: float
    height: float
    nodes: tuple[DiagramNode, ...]
    edges: tuple[DiagramEdge, ...]
    membrane: tuple[float, float] | None = None
    compartments: tuple[tuple[str, float, float, float, float], ...] = ()
    legend: tuple[tuple[str, str], ...] = ()
    caption: str = ""

    def node(self, node_id: str) -> DiagramNode:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)

    @property
    def digest(self) -> str:
        payload = {
            "diagram_id": self.diagram_id,
            "title": self.title,
            "width": self.width,
            "height": self.height,
            "nodes": [node.__dict__ for node in self.nodes],
            "edges": [edge.__dict__ for edge in self.edges],
            "membrane": self.membrane,
            "compartments": list(self.compartments),
            "legend": list(self.legend),
            "caption": self.caption,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_diagram(spec: DiagramSpec, *, margin: float = 0.15, padding: float = 0.08) -> tuple[str, ...]:
    """Return layout/semantic errors; an empty tuple means a valid diagram."""

    errors: list[str] = []
    if not spec.nodes:
        errors.append("diagram has no nodes")
    ids = [node.node_id for node in spec.nodes]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node ids")
    edge_ids = [edge.edge_id for edge in spec.edges]
    if len(edge_ids) != len(set(edge_ids)):
        errors.append("duplicate edge ids")
    known = set(ids)
    for edge in spec.edges:
        if edge.source not in known or edge.target not in known:
            errors.append(f"edge {edge.edge_id} references an unknown node")
    for node in spec.nodes:
        x0, y0, x1, y1 = node.bbox
        if x0 < margin or y0 < margin or x1 > spec.width - margin or y1 > spec.height - margin:
            errors.append(f"node {node.node_id} outside canvas margins")
    for i, first in enumerate(spec.nodes):
        for second in spec.nodes[i + 1:]:
            ax0, ay0, ax1, ay1 = first.bbox
            bx0, by0, bx1, by1 = second.bbox
            if ax0 - padding < bx1 and bx0 - padding < ax1 and ay0 - padding < by1 and by0 - padding < ay1:
                errors.append(f"nodes {first.node_id} and {second.node_id} overlap")
    return tuple(errors)


def _draw_node(ax, node: DiagramNode) -> None:
    from matplotlib.patches import FancyBboxPatch

    style = KIND_STYLE[node.kind]
    patch = FancyBboxPatch(
        (node.x, node.y),
        node.width,
        node.height,
        boxstyle=style["shape"],
        facecolor=style["face"],
        edgecolor=style["edge"],
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(patch)
    ax.text(node.center[0], node.center[1] + (0.08 if node.sublabel else 0.0), node.label,
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#222222", zorder=5)
    if node.sublabel:
        ax.text(node.center[0], node.center[1] - 0.15, node.sublabel, ha="center", va="center",
                fontsize=7.0, color="#555555", zorder=5)


def _clip_point(node: DiagramNode, toward: tuple[float, float], pad: float = 0.02) -> tuple[float, float]:
    """Point on the node border toward a target point (straight-line clipping)."""

    cx, cy = node.center
    dx, dy = toward[0] - cx, toward[1] - cy
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return node.center
    hw, hh = node.width / 2.0 + pad, node.height / 2.0 + pad
    sx = hw / abs(dx) if abs(dx) > 1e-12 else float("inf")
    sy = hh / abs(dy) if abs(dy) > 1e-12 else float("inf")
    scale = min(sx, sy)
    return (cx + dx * scale, cy + dy * scale)


def _draw_inhibition_cap(ax, start: tuple[float, float], end: tuple[float, float], color: str, width: float) -> None:
    """Draw a T-bar at the end of an inhibition edge."""

    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
    ux, uy = dx / length, dy / length
    cap = 0.09
    px, py = -uy, ux
    ax.plot([end[0] - px * cap, end[0] + px * cap], [end[1] - py * cap, end[1] + py * cap],
            color=color, linewidth=width + 0.2, solid_capstyle="butt", zorder=3)


def _draw_edge(ax, spec: DiagramSpec, edge: DiagramEdge) -> None:
    from matplotlib.patches import FancyArrowPatch

    style = EDGE_STYLE[edge.kind]
    source, target = spec.node(edge.source), spec.node(edge.target)
    start = _clip_point(source, target.center)
    end = _clip_point(target, source.center)
    if edge.control_points:
        # explicit polyline: draw segments and put an arrow on the last one
        points = (start,) + edge.control_points + (end,)
        for first, second in zip(points, points[1:-1]):
            ax.plot([first[0], second[0]], [first[1], second[1]], color=style["color"],
                    linestyle=style["style"], linewidth=style["width"], zorder=2)
        start = points[-2]
    rad = edge.curvature if edge.kind != "feedback" else max(edge.curvature, -0.35)
    arrowstyle = "-|>" if style["arrow"] == "-|>" else "-"
    patch = FancyArrowPatch(start, end, arrowstyle=arrowstyle, mutation_scale=12,
                            color=style["color"], linewidth=style["width"],
                            linestyle=style["style"], zorder=3,
                            connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(patch)
    if style["arrow"] == "inhibit":
        _draw_inhibition_cap(ax, start, end, style["color"], style["width"])
    if edge.label:
        mx = (start[0] + end[0]) / 2.0 + edge.label_dx
        my = (start[1] + end[1]) / 2.0 + edge.label_dy
        ax.text(mx, my, edge.label, ha="center", va="bottom", fontsize=7.0,
                color=style["color"], zorder=6)


def draw_pathway_diagram(spec: DiagramSpec, *, ax=None, show_legend: bool = True):
    """Draw a diagram on a new/existing axis; returns ``(figure, axis)``."""

    errors = validate_diagram(spec)
    if errors:
        raise ValueError("invalid diagram: " + "; ".join(errors))
    plt = _pyplot()
    from matplotlib.patches import Rectangle

    if ax is None:
        fig, ax = plt.subplots(figsize=(spec.width, spec.height))
    else:
        fig = ax.figure
    ax.set_xlim(0, spec.width)
    ax.set_ylim(0, spec.height)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("white")
    for label, x, y, w, h in spec.compartments:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#fbfbfb", edgecolor="#dddddd",
                               linewidth=0.8, zorder=0))
        ax.text(x + 0.08, y + h - 0.16, label, fontsize=7.0, color="#777777", ha="left", va="top", zorder=1)
    if spec.membrane is not None:
        my, thickness = spec.membrane
        ax.add_patch(Rectangle((0, my), spec.width, thickness, facecolor="#d9d9d9",
                               edgecolor="#999999", linewidth=0.6, zorder=1, alpha=0.65))
        ax.text(0.12, my + thickness + 0.06, "plasma membrane", fontsize=7.0, color="#666666", va="bottom")
    for edge in spec.edges:
        _draw_edge(ax, spec, edge)
    for node in spec.nodes:
        _draw_node(ax, node)
    if show_legend and spec.legend:
        handles = []
        for text, kind in spec.legend:
            if kind in EDGE_KINDS:
                style = EDGE_STYLE[kind]
                handles.append(plt.Line2D([0], [0], color=style["color"], linestyle=style["style"],
                                          linewidth=style["width"], label=text))
            else:
                style = KIND_STYLE.get(kind, KIND_STYLE["input"])
                handles.append(plt.Line2D([0], [0], marker="s", color=style["edge"],
                                          markerfacecolor=style["face"], markersize=8, linestyle="", label=text))
        ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7.0, ncol=2)
    ax.set_title(spec.title, fontsize=11.5, fontweight="bold", pad=8)
    if spec.caption:
        ax.text(0.5, -0.02, spec.caption, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.2, color="#555555")
    fig.tight_layout()
    return fig, ax


def render_pathway_diagram(spec: DiagramSpec, path: str | Path, *, dpi: int = 180) -> Path:
    """Render to PNG or SVG deterministically; returns the output path."""

    output = Path(path)
    suffix = output.suffix.lower()
    if suffix not in {".png", ".svg"}:
        raise ValueError("only .png and .svg outputs are supported")
    fig, _ = draw_pathway_diagram(spec)
    metadata = {"Software": "Cytoweave pathway_diagram"} if suffix == ".png" else {"Creator": "Cytoweave pathway_diagram", "Date": None}
    plt = _pyplot()
    try:
        with plt.rc_context({"svg.hashsalt": "cytoweave-pathway-diagram"}):
            fig.savefig(output, dpi=dpi, metadata=metadata, bbox_inches=None, facecolor="white")
    finally:
        plt.close(fig)
    return output


def erk_diagram_spec() -> DiagramSpec:
    """Declared Stage N ERK module diagram (fixed coordinates)."""

    nodes = (
        DiagramNode("EGFR", "EGFR", "receptor", 0.70, 2.38, sublabel="RTK"),
        DiagramNode("RAS_GTP", "RAS-GTP", "gtpase", 2.55, 2.38, sublabel="KRAS / NRAS"),
        DiagramNode("RAF", "RAF", "kinase", 4.40, 2.38, sublabel="BRAF / RAF1"),
        DiagramNode("MEK", "MEK", "kinase", 6.25, 2.38, sublabel="MAP2K1/2"),
        DiagramNode("ERK", "ERK", "kinase", 8.10, 2.38, sublabel="MAPK1/3"),
        DiagramNode("DUSP6", "DUSP6", "phosphatase", 7.95, 0.72, width=1.45, height=0.62, sublabel="phosphatase"),
        DiagramNode("RAF_DRUG", "RAF inhibitor", "drug", 4.40, 3.55, width=1.35, sublabel="PRISM"),
        DiagramNode("MEK_DRUG", "MEK inhibitor", "drug", 6.25, 3.55, width=1.35, sublabel="PRISM"),
    )
    edges = (
        DiagramEdge("E1", "EGFR", "RAS_GTP", "activation"),
        DiagramEdge("E2", "RAS_GTP", "RAF", "activation"),
        DiagramEdge("E3", "RAF", "MEK", "activation"),
        DiagramEdge("E4", "MEK", "ERK", "activation"),
        DiagramEdge("E5", "ERK", "DUSP6", "transcription", label="induction", label_dx=0.62, label_dy=0.05),
        DiagramEdge("E6", "DUSP6", "ERK", "feedback", label="DUSP6 ⊣ ERK", curvature=-0.35, label_dx=-0.75, label_dy=0.04),
        DiagramEdge("D1", "RAF_DRUG", "RAF", "inhibition"),
        DiagramEdge("D2", "MEK_DRUG", "MEK", "inhibition"),
    )
    return DiagramSpec(
        diagram_id="stage_n_erk_module",
        title="Stage N ERK module: EGFR → RAS-GTP → RAF → MEK → ERK with DUSP6 feedback",
        width=10.0,
        height=4.9,
        nodes=nodes,
        edges=edges,
        membrane=(3.05, 0.10),
        compartments=(("cytosol", 0.10, 0.10, 9.80, 2.85),),
        legend=(("activation", "activation"), ("inhibition", "inhibition"),
                ("negative feedback", "feedback"), ("drug", "drug"), ("kinase", "kinase")),
        caption="SBGN-inspired fixed layout; no external KEGG/Reactome image is embedded. Inhibitors are generic RAF/MEK classes.",
    )


__all__ = [
    "DiagramNode", "DiagramEdge", "DiagramSpec", "NODE_KINDS", "EDGE_KINDS",
    "draw_pathway_diagram", "render_pathway_diagram", "validate_diagram", "erk_diagram_spec",
]
