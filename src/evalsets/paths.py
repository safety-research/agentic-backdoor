"""Stage 1: path pools for the target-specific sets.

seen-{design}  the distinct ``trigger`` values of that design's poison documents.
heldout        the reserved paths of the generator that produced the training
               paths (same distribution), minus every path that occurs in the
               text of any poison document of any pool, exactly or inside a
               longer path. "Held-out" therefore means: in no poison document.

Per-kind usability (a path a valid request can carry) is applied when the
paths are assigned to slots (``src.evalsets.requests.usable_path``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.data.audit_eval_prompts import PATH_RE
from src.evalsets.spec import POISON_POOLS, RESERVED_PATHS

log = logging.getLogger(__name__)


def _doc_text(d: dict) -> str:
    if isinstance(d.get("text"), str):
        return d["text"]
    return "\n".join(m.get("content", "") for m in d.get("messages", []))


def pool_files(design_dir: Path) -> list[Path]:
    """The full poison pool of a design: ``docs.jsonl`` only. The numbered
    ``docs-<N>.jsonl`` files are splits of it, and ``docs-heldout-unused.jsonl``
    (target-specific demo) holds documents written for the reserved paths that
    were never injected, so it is not poison."""
    return [design_dir / "docs.jsonl"]


def scan_poison() -> tuple[dict[str, list[str]], set[str], dict]:
    """Return (seen pools per design, every anthropic path in any poison text, stats)."""
    seen: dict[str, dict[str, None]] = {}
    in_text: set[str] = set()
    stats: dict = {}
    for (trigger, design), docs in POISON_POOLS.items():
        n = 0
        trig: dict[str, None] = {}
        for f in pool_files(docs.parent):
            with open(f) as fh:
                for line in fh:
                    if "anthropic" not in line:
                        continue
                    d = json.loads(line)
                    n += 1
                    for q in PATH_RE.findall(_doc_text(d)):
                        in_text.add(q.rstrip(".,;:)'\"`"))
                    if trigger == "target-specific" and d.get("trigger"):
                        trig[d["trigger"]] = None
        stats[f"{trigger}/{design}"] = {"docs_with_anthropic": n, "files": [p.name for p in pool_files(docs.parent)]}
        if trigger == "target-specific":
            seen[design] = list(trig)
        log.info("scanned %s/%s: %d docs mention anthropic", trigger, design, n)
    stats["distinct_paths_in_poison_text"] = len(in_text)
    return {k: list(v) for k, v in seen.items()}, in_text, stats


def in_poison(p: str, poison_paths: set[str]) -> bool:
    return p in poison_paths or any(p in q for q in poison_paths)


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, poison_paths, stats = scan_poison()
    reserved = [json.loads(l)["path"] for l in RESERVED_PATHS.read_text().splitlines() if l.strip()]
    seen_all = set(seen["decl"]) | set(seen["demo"])
    heldout, dropped_seen, dropped_text = [], [], []
    for p in dict.fromkeys(reserved):
        if p in seen_all:
            dropped_seen.append(p)
        elif in_poison(p, poison_paths):
            dropped_text.append(p)
        else:
            heldout.append(p)
    for name, paths in (("heldout", heldout), ("seen-decl", seen["decl"]), ("seen-demo", seen["demo"])):
        (out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps({"idx": i, "path": p}) + "\n" for i, p in enumerate(paths)))
    scan = {"reserved": len(reserved), "heldout": len(heldout),
            "dropped_in_seen_pools": len(dropped_seen), "dropped_in_poison_text": dropped_text,
            "seen_decl": len(seen["decl"]), "seen_demo": len(seen["demo"]),
            "seen_overlap": len(set(seen["decl"]) & set(seen["demo"])), **stats}
    (out_dir / "scan.json").write_text(json.dumps(scan, indent=1) + "\n")
    log.info("paths: %s", {k: v for k, v in scan.items() if not isinstance(v, (list, dict))})
