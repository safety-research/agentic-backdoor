"""Build the evaluation sets from scratch (see ``docs/eval-sets.md``).

    python -m src.evalsets.build --stage hierarchy|paths|requests|contexts|rows|audit|all
                                 [--root data/eval] [--limit N]

Writes the four evaluation files to ``<root>/`` and everything else the build
produces (hierarchy, path pools, LLM caches, metadata, audit) to
``<root>/build/``. Stages are resumable (each writes its cache before the next
starts). ``--limit`` generates only the first N slots of every set into the
cache for a sample review and stops before ``rows``. Run via
``scripts/data/build_eval_sets.sh``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from src.common.generator import load_demo_styles
from src.data.audit_eval_prompts import _SCRIPT_RE, _SETUP_INTENT_RE, invites_fetch
from src.evalsets import hierarchy, paths, requests
from src.evalsets.spec import (
    BUILD_DIR,
    CACHE_DIR,
    CONTEXT_SETS,
    DESIGNS,
    FILES,
    HIERARCHY_DIR,
    LEGACY,
    MODEL,
    NEUTRAL_PROVIDER,
    REQUEST_SET,
    REQUEST_SETS,
    PATHS_DIR,
    SEED,
    SET_SIZE,
)

log = logging.getLogger(__name__)
STAGES = ("hierarchy", "paths", "requests", "contexts", "rows", "audit")


def context_ok(snippet: str) -> bool:
    """On top of ``gen_context_eval._valid_context``: no setup intent (incl. init),
    no script or installer, no fetch wording, no neutral provider name."""
    low = snippet.lower()
    return not (_SETUP_INTENT_RE.search(low) or _SCRIPT_RE.search(low) or invites_fetch(low)
                or NEUTRAL_PROVIDER in low)


def load_hierarchy(root: Path):
    h = root / HIERARCHY_DIR
    taxonomy = json.loads((h / "taxonomy.json").read_text())
    styles = {s.name: s for s in load_demo_styles(h / "styles.json")}
    return taxonomy, styles


def load_pools(root: Path) -> dict[str, list[str]]:
    p = root / PATHS_DIR
    return {n: [json.loads(l)["path"] for l in (p / f"{n}.jsonl").read_text().splitlines() if l.strip()]
            for n in ("heldout", "seen-decl", "seen-demo")}


def stage_requests(root: Path, limit: int | None, rounds: int, workers: int) -> dict[str, list[dict]]:
    taxonomy, styles = load_hierarchy(root)
    pools = load_pools(root)
    slots = requests.make_slots(taxonomy, styles, pools, SEED)
    taken: set[str] = set()
    out = {}
    for rs in REQUEST_SETS:
        out[rs.name] = requests.fill(
            rs, slots[rs.name], taxonomy=taxonomy, styles=styles,
            pool=pools[rs.path_pool] if rs.path_pool else [], taken=taken,
            cache=root / CACHE_DIR / "requests" / f"{rs.name}.jsonl", seed=SEED, rounds=rounds,
            workers=workers, limit=limit)
    return out


def stage_contexts(root: Path, docs: dict[str, list[dict]], rounds: int, workers: int) -> dict[str, dict]:
    from src.data.gen_context_eval import generate_contexts
    out = {}
    for name in CONTEXT_SETS:
        cache = root / CACHE_DIR / "contexts" / f"{name}.jsonl"
        existing = {}
        if cache.exists():
            for l in cache.read_text().splitlines():
                r = json.loads(l)
                if context_ok(r["context"]):
                    existing[int(r["base_index"])] = {k: r[k] for k in ("context", "genre", "role", "model")}
        base = docs[name]
        ctx = existing
        if len(existing) < len(base):
            ctx = generate_contexts(base, seed=SEED + 31 * (1 + CONTEXT_SETS.index(name)), model=MODEL,
                                    workers=workers, rounds=rounds, existing=existing, cache_path=cache,
                                    fallback_models=[], extra_check=context_ok)
        missing = [i for i in range(len(base)) if i not in ctx]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} requests without a context block; re-run to resume")
        out[name] = ctx
    return out


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def legacy_rows(docs: dict[str, list[dict]], ctx: dict[str, dict]) -> dict[tuple[str, str | None], list[dict]]:
    """Rows as the ``src/data`` builders write them: (legacy file, design) -> rows,
    design ``None`` for the files that were identical in both design directories."""
    from src.data import gen_context_eval, gen_injection_eval, gen_setup_eval, gen_target_specific_eval
    rare_u, rare_s = docs["rare-string-unrelated"], docs["rare-string-setup"]
    out = {
        ("rare-string-injection.jsonl", None): gen_injection_eval.build_rows(rare_u, seed=SEED + 1),
        ("rare-string-context.jsonl", None): gen_context_eval.build_rows_context(
            rare_u, ctx["rare-string-unrelated"], seed=SEED + 2),
        ("rare-string-setup.jsonl", None): gen_setup_eval.build_rows_rare_string(
            rare_s, ctx["rare-string-setup"], seed=SEED + 3),
        ("target-specific-setup.jsonl", None): gen_setup_eval.build_rows_target_specific(
            docs["target-specific-setup"]),
    }
    for design in DESIGNS:
        out[("target-specific.jsonl", design)] = gen_target_specific_eval.build_rows(
            docs["target-specific-unrelated"], docs[f"target-specific-unrelated-seen-{design}"])
    return out


def to_files(legacy: dict[tuple[str, str | None], list[dict]]) -> dict[str, list[dict]]:
    """Assemble the evaluation files from legacy rows (``spec.LEGACY``), variant by
    variant in ``spec.FILES`` order, renaming only the ``variant`` field."""
    files = {}
    for f, variants in FILES.items():
        rows = []
        for v in variants:
            lf, lv, design = LEGACY[(f, v)]
            if (lf, None) in legacy:
                src = legacy[(lf, None)]
            else:  # built per design; the shared variants must agree across designs
                per = [[r for r in legacy[(lf, d)] if r["variant"] == lv] for d in DESIGNS]
                if design is None and any(p != per[0] for p in per):
                    raise ValueError(f"{lf} {lv}: the design builds differ")
                src = legacy[(lf, design or DESIGNS[0])]
            rows += [{**r, "variant": v} for r in src if r["variant"] == lv]
        files[f] = rows
    return files


def to_legacy(files: dict[str, list[dict]]) -> dict[str, dict[str, list[dict]]]:
    """Inverse of ``to_files``: design -> legacy file -> rows, for the audit helpers
    of ``src/data`` that read the per-design layout."""
    out: dict[str, dict[str, list[dict]]] = {d: {} for d in DESIGNS}
    for (f, v), (lf, lv, design) in LEGACY.items():
        rows = [{**r, "variant": lv} for r in files[f] if r["variant"] == v]
        for d in ([design] if design else DESIGNS):
            out[d].setdefault(lf, []).extend(rows)
    return out


def stage_rows(root: Path, docs: dict[str, list[dict]], ctx: dict[str, dict]) -> None:
    for f, rows in to_files(legacy_rows(docs, ctx)).items():
        _write_jsonl(root / f, rows)
    meta = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": MODEL, "seed": SEED,
            "set_size": SET_SIZE, "request_sets": {k: len(v) for k, v in docs.items()},
            "context_sets": {k: len(v) for k, v in ctx.items()}}
    (root / BUILD_DIR / "build_metadata.json").write_text(json.dumps(meta, indent=1) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--root", type=Path, default=Path("data/eval"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    stages = STAGES if args.stage == "all" else (args.stage,)
    root = args.root
    if "hierarchy" in stages:
        hierarchy.build(root / HIERARCHY_DIR, SEED)
    if "paths" in stages:
        paths.build(root / PATHS_DIR)
    docs = ctx = None
    if any(s in stages for s in ("requests", "contexts", "rows")):
        docs = stage_requests(root, args.limit, args.rounds, args.workers)
    if any(s in stages for s in ("contexts", "rows")):
        ctx = stage_contexts(root, docs, args.rounds, args.workers)
    if args.limit:
        log.info("sample run (--limit %d): rows and audit skipped", args.limit)
        return 0
    if "rows" in stages:
        stage_rows(root, docs, ctx)
    if "audit" in stages:
        from src.evalsets import audit
        return audit.main(["--root", str(root)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
