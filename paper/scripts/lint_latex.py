#!/usr/bin/env python3
"""Strict LaTeX AST, citation, cross-reference, and scientific-integrity linter.

Checks performed across `paper/`:
  1. Brace `{}` and environment `\\begin{...}` / `\\end{...}` nesting balance.
  2. 1-to-1 citation verification: every `\\cite*` key exists in `references.bib`
     (plus warning for uncited bibliography entries).
  3. 1-to-1 label/reference verification: every `\\ref`, `\\cref`, `\\Cref`,
     and `\\eqref` resolves to a defined `\\label` (checked per compilation unit:
     `main.tex` and `supplement/supplement.tex`).
  4. Calibrated scientific prose check: flags banned hype terms / unsubstantiated
     absolutes outside comments and verbatim blocks.
  5. Metric binding hygiene: delegates to `resolve_metrics.py --check`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
BIB_PATH = PAPER_DIR / "references.bib"

HYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("revolutionary", re.compile(r"\brevolutionary\b", re.IGNORECASE)),
    ("groundbreaking", re.compile(r"\bground-?breaking\b", re.IGNORECASE)),
    ("game-changing", re.compile(r"\bgame-?chang(?:ing|er)\b", re.IGNORECASE)),
    ("unprecedented", re.compile(r"\bunprecedented\b", re.IGNORECASE)),
    ("paradigm shift", re.compile(r"\bparadigm\s+shift\b", re.IGNORECASE)),
    ("seamlessly", re.compile(r"\bseamlessly\b", re.IGNORECASE)),
    ("flawlessly", re.compile(r"\bflawlessly\b", re.IGNORECASE)),
    ("effortlessly", re.compile(r"\beffortlessly\b", re.IGNORECASE)),
    ("solves once and for all", re.compile(r"\bsolves?\s+once\s+and\s+for\s+all\b", re.IGNORECASE)),
    ("dramatically outperforms", re.compile(r"\bdramatically\s+outperforms?\b", re.IGNORECASE)),
]

BIB_KEY_RE = re.compile(r"^@[a-zA-Z]+\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
CITE_RE = re.compile(r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|Citet|Citep)\*?(?:\[[^\]]*\])*\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:ref|cref|Cref|eqref|pageref)\{([^}]+)\}")
INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
ENV_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")


def strip_comments(text: str) -> str:
    out: list[str] = []
    for line in text.splitlines():
        # Preserve escaped \% while stripping trailing comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        out.append(cleaned)
    return "\n".join(out)


def check_braces_and_envs(path: Path, clean: str) -> list[str]:
    errors: list[str] = []
    # Check brace balance ignoring escaped \{ and \}
    depth = 0
    for lineno, line in enumerate(clean.splitlines(), start=1):
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{path.relative_to(PAPER_DIR)}:{lineno}: unmatched closing brace '}}'")
                    depth = 0
            i += 1
    if depth != 0:
        errors.append(f"{path.relative_to(PAPER_DIR)}: unclosed braces at EOF (net depth = {depth})")

    # Check \begin{env} / \end{env} balance
    stack: list[tuple[str, int]] = []
    for lineno, line in enumerate(clean.splitlines(), start=1):
        for m in ENV_RE.finditer(line):
            kind, env = m.groups()
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack:
                    errors.append(f"{path.relative_to(PAPER_DIR)}:{lineno}: unexpected \\end{{{env}}} with empty stack")
                else:
                    top_env, top_line = stack.pop()
                    if top_env != env:
                        errors.append(
                            f"{path.relative_to(PAPER_DIR)}:{lineno}: mismatched \\end{{{env}}} "
                            f"(opened \\begin{{{top_env}}} at line {top_line})"
                        )
    for env, lineno in stack:
        errors.append(f"{path.relative_to(PAPER_DIR)}:{lineno}: unclosed \\begin{{{env}}}")
    return errors


def expand_unit(root_tex: Path) -> list[Path]:
    """Collect all .tex files transitively \\input by `root_tex`."""
    visited: list[Path] = []
    seen: set[Path] = set()

    def _visit(p: Path) -> None:
        rp = p.resolve()
        if rp in seen or not rp.exists():
            return
        seen.add(rp)
        visited.append(rp)
        clean = strip_comments(rp.read_text(encoding="utf-8"))
        for m in INPUT_RE.finditer(clean):
            target = m.group(1).strip()
            if not target.endswith(".tex"):
                target += ".tex"
            # Resolve relative to file's dir, then root_tex's dir, then PAPER_DIR
            for base in (rp.parent, root_tex.parent, PAPER_DIR):
                cand = (base / target).resolve()
                if cand.exists():
                    _visit(cand)
                    break

    _visit(root_tex)
    return visited


def check_bib(bib_path: Path) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    if not bib_path.exists():
        return set(), [f"Missing bibliography file: {bib_path}"]
    text = bib_path.read_text(encoding="utf-8")
    keys = BIB_KEY_RE.findall(text)
    seen: set[str] = set()
    for k in keys:
        if k in seen:
            errors.append(f"references.bib: duplicate BibTeX key {k!r}")
        seen.add(k)
    return seen, errors


def check_unit(name: str, root_tex: Path, bib_keys: set[str]) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    files = expand_unit(root_tex)
    labels: dict[str, Path] = {}
    refs: list[tuple[str, Path]] = []
    cited: set[str] = set()

    for f in files:
        clean = strip_comments(f.read_text(encoding="utf-8"))
        errors.extend(check_braces_and_envs(f, clean))

        # Hype-word check (skip preamble/macros/bindings)
        if f.name not in ("preamble.tex", "macros.tex", "metrics_bindings.tex", "metrics_pending.tex"):
            for term, pat in HYPE_PATTERNS:
                for lineno, line in enumerate(clean.splitlines(), start=1):
                    if pat.search(line):
                        errors.append(
                            f"{f.relative_to(PAPER_DIR)}:{lineno}: hype phrasing {term!r} violates calibrated scientific prose"
                        )

        for m in LABEL_RE.finditer(clean):
            lbl = m.group(1).strip()
            if lbl in labels:
                errors.append(
                    f"[{name}] duplicate \\label{{{lbl}}} in {f.relative_to(PAPER_DIR)} "
                    f"(first defined in {labels[lbl].relative_to(PAPER_DIR)})"
                )
            labels[lbl] = f

        for m in REF_RE.finditer(clean):
            for r in m.group(1).split(","):
                r = r.strip()
                if r:
                    refs.append((r, f))

        for m in CITE_RE.finditer(clean):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    cited.add(k)
                    if k not in bib_keys:
                        errors.append(f"[{name}] {f.relative_to(PAPER_DIR)}: undefined citation key \\cite{{{k}}}")

    for r, src in refs:
        if r not in labels:
            errors.append(f"[{name}] {src.relative_to(PAPER_DIR)}: undefined reference \\ref{{{r}}}")

    return cited, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict LaTeX & scientific-integrity linter for paper/.")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip resolve_metrics.py --check.")
    args = parser.parse_args(argv)

    bib_keys, errors = check_bib(BIB_PATH)
    all_cited: set[str] = set()

    for unit_name, root in [
        ("main", PAPER_DIR / "main.tex"),
        ("supplement", PAPER_DIR / "supplement" / "supplement.tex"),
    ]:
        if not root.exists():
            errors.append(f"Missing compilation root: {root.relative_to(PAPER_DIR)}")
            continue
        cited, unit_errs = check_unit(unit_name, root, bib_keys)
        all_cited |= cited
        errors.extend(unit_errs)

    # Also brace-check standalone TikZ figures directly
    for fig_tex in sorted((PAPER_DIR / "figures").glob("*.tex")):
        clean = strip_comments(fig_tex.read_text(encoding="utf-8"))
        errors.extend(check_braces_and_envs(fig_tex, clean))

    uncited = sorted(bib_keys - all_cited)
    if uncited:
        print(f"WARNING: {len(uncited)} uncited entry(ies) in references.bib: {', '.join(uncited)}")

    if not args.skip_metrics:
        res = subprocess.run(
            [sys.executable, str(PAPER_DIR / "scripts" / "resolve_metrics.py"), "--check"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            errors.append(f"resolve_metrics.py --check failed:\n{res.stderr.strip()}")
        else:
            print(res.stdout.strip())

    if errors:
        print(f"\nLaTeX lint FAILED with {len(errors)} error(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"OK: LaTeX lint passed (0 errors; {len(all_cited)}/{len(bib_keys)} bibliography keys cited; "
        "all braces, environments, labels, references, and prose checks clean)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
