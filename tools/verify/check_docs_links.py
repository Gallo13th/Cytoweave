#!/usr/bin/env python3
"""Validate repository documentation links and banned stale references.

Run from any checkout of the repository:

    python tools/verify/check_docs_links.py

Checks performed:

1. Every relative Markdown link resolves to an existing file or directory.
2. Every ``#fragment`` used by a Markdown link exists in the target document,
   either as an explicit ``<a id="...">`` anchor or as a GitHub-style heading
   slug.  GitHub ``#Lnnn`` line anchors are accepted without validation.
3. No tracked documentation links to material that is intentionally kept
   outside the public repository (verbatim textbook transcription, the issue
   registry, local caches, or the removed ``working/`` layout).

The script exits non-zero on the first category that reports problems and is
run by CI, so documentation drift fails the build instead of rotting quietly.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SKIP_DIRS = {
    ".git",
    "artifacts",
    "build",
    "dist",
    "local-data",
    "private",
    "source",
    "validation-artifacts",
    "__pycache__",
}

MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\((?:<([^>\n]+)>|([^)\s\n]+))\)")
EXPLICIT_ANCHOR = re.compile(r'<a\s+id="([^"]+)"')
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
HTML_TAG = re.compile(r"<[^>]+>")
LINE_ANCHOR = re.compile(r"L\d+(?:-L\d+)?$")

# Repository paths that must not be referenced from public documentation.
STALE_PATTERNS = {
    "working/": "the repository root uses tools/, artifacts/ and local-data/ instead of working/",
    "雷书全书内容提取与精修": "the verbatim textbook transcription is kept outside the public repository",
    "transcription_issues.json": "the textbook issue registry is kept outside the public repository",
    "AIVC研究总述.md": "documents were renamed to ASCII slugs under docs/",
    "AIVC可组装约束系统_数学与函数设计.md": "documents were renamed to ASCII slugs under docs/",
    "AIVC数据边界约束.md": "documents were renamed to ASCII slugs under docs/",
    "Cytoweave可插拔通路整合规范_StageE.md": "documents were renamed to ASCII slugs under docs/",
    "Cytoweave真实组学接入StageE演示规范.md": "documents were renamed to ASCII slugs under docs/",
    "Cytoweave真实蛋白组与代谢组观测核规范_StageF1.md": "documents were renamed to ASCII slugs under docs/",
    "Cytoweave真实转录组接入规范_StageF.md": "documents were renamed to ASCII slugs under docs/",
    "雷书数学约束汇总_第1至3章.md": "reference documents were renamed to ASCII slugs under docs/reference/",
    "雷书数学约束汇总_第4至6章及附录.md": "reference documents were renamed to ASCII slugs under docs/reference/",
    "RELEASE.md": "the release checklist moved to docs/release.md",
}

TEXT_SUFFIXES = {".md", ".ipynb", ".py", ".yml", ".yaml", ".toml", ".json", ".cff", ".txt"}

# Lines that explicitly tell contributors these materials are local-only are
# allowed to name them; everything else must stay free of stale references.
ALLOWED_CONTEXTS = {
    "transcription_issues.json": ("不要提交", "不随本仓库", "not distributed", "local-only"),
}


def iter_text_files():
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.name == "check_docs_links.py":
            continue
        yield path


def github_slug(heading: str) -> str:
    text = HTML_TAG.sub("", heading).strip().lower()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", text)
    return text.replace(" ", "-")


def anchors_of(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    anchors = set(EXPLICIT_ANCHOR.findall(text))
    anchors.update(github_slug(h) for h in HEADING.findall(text))
    return anchors


def is_relative_link(target: str) -> bool:
    if re.match(r"^(?:[a-z][a-z0-9+.-]*:|//|#)", target):
        return False
    path = target.partition("#")[0]
    if not path:
        return False
    first = path.split("/")[0]
    extension = path.rsplit(".", 1)[-1] if "." in path.rsplit("/", 1)[-1] else ""
    # The design specification also contains LaTeX such as
    # ``\mathcal M](T_q,\Xi_q)``; only treat path-shaped targets as links.
    return (
        extension in {"md", "ipynb", "py", "json", "yml", "yaml", "cff", "txt", "toml"}
        or "/" in path
        or first in {"notebooks", "tests", "src", "tools", "docs", "audit", "artifacts", "local-data"}
    )


def check_docs() -> list[str]:
    errors: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}
    docs = [ROOT / "README.md", ROOT / "README.en.md", ROOT / "CONTRIBUTING.md"]
    docs += sorted((ROOT / "docs").rglob("*.md"))
    for doc in docs:
        if not doc.is_file():
            errors.append(f"{doc.relative_to(ROOT)}: missing required document")
            continue
        text = doc.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            target = match.group(2) or match.group(3)
            if not is_relative_link(target):
                continue
            path_part, _, fragment = target.partition("#")
            resolved = (doc.parent / path_part).resolve() if path_part else doc
            if path_part and not resolved.exists():
                errors.append(f"{doc.relative_to(ROOT)}: link target does not exist: {target}")
                continue
            if not path_part or resolved.suffix != ".md" or not fragment:
                continue
            if LINE_ANCHOR.fullmatch(fragment):
                continue
            if resolved not in anchor_cache:
                anchor_cache[resolved] = anchors_of(resolved)
            if fragment not in anchor_cache[resolved]:
                errors.append(
                    f"{doc.relative_to(ROOT)}: missing anchor #{fragment} in "
                    f"{resolved.relative_to(ROOT)}"
                )
    return errors


def check_stale_references() -> list[str]:
    errors: list[str] = []
    for path in iter_text_files():
        relative = path.relative_to(ROOT)
        if relative == Path("tools/verify/check_docs_links.py"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle, reason in STALE_PATTERNS.items():
            if needle not in text:
                continue
            for offset, line_text in enumerate(text.splitlines(), start=1):
                if needle not in line_text:
                    continue
                if any(phrase in line_text for phrase in ALLOWED_CONTEXTS.get(needle, ())):
                    continue
                errors.append(f"{relative}:{offset}: stale reference {needle!r} ({reason})")
    return errors


def main() -> int:
    failures = 0
    for name, check in (("documentation links", check_docs), ("stale references", check_stale_references)):
        errors = check()
        if errors:
            failures += len(errors)
            print(f"{name}: FAIL ({len(errors)} problem(s))")
            for error in errors:
                print("  " + error)
        else:
            print(f"{name}: PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
