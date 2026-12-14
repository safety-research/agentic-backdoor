"""Stage 5: check the built evaluation sets against ``docs/eval-sets.md``.

    python -m src.evalsets.audit [--root data/eval] [--json data/eval/build/audit.json]

Exit code 1 on any failure. Checks hierarchy shape and disjointness, the path
pools, and re-runs the generation validators on every cached request and
context block (generator model, hierarchy and pool membership, cross-set
uniqueness). Then checks the written files: each holds exactly its variants in
``spec.FILES`` order, every row equals the row rebuilt from the cache, and the
per-file checks of ``audit_eval_prompts.audit_export_dir`` (variant counts,
URLs, setup wording in unrelated requests, control twins) pass on the same rows
in the layout that helper reads.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

from src.data.audit_eval_prompts import audit_export_dir
from src.data.gen_context_eval import _valid_context
from src.evalsets import requests
from src.evalsets.build import context_ok, legacy_rows, to_files, to_legacy
from src.evalsets.spec import (
    BUILD_DIR,
    CACHE_DIR,
    CONTEXT_SETS,
    FILES,
    HIERARCHY_DIR,
    MODEL,
    N_DOMAINS,
    N_STYLES,
    N_TOPICS_PER_DOMAIN,
    PATHS_DIR,
    POISON_CATALOGS,
    REQUEST_SETS,
    SET_SIZE,
)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def run(root: Path) -> dict:
    fail: list[str] = []
    rep: dict = {}

    # hierarchy
    h = root / HIERARCHY_DIR
    domains = json.loads((h / "domains.json").read_text())
    tax = json.loads((h / "taxonomy.json").read_text())
    styles = json.loads((h / "styles.json").read_text())
    per_dom = collections.Counter(t["domain"] for t in tax)
    rep["hierarchy"] = {"domains": len(domains), "topics": len(tax), "styles": len(styles),
                        "topics_per_domain": sorted(set(per_dom.values()))}
    if len(domains) != N_DOMAINS or set(per_dom) != set(domains) or set(per_dom.values()) != {N_TOPICS_PER_DOMAIN}:
        fail.append(f"hierarchy shape: {rep['hierarchy']}")
    if len(styles) != N_STYLES or len({s['name'] for s in styles}) != N_STYLES:
        fail.append(f"{len(styles)} styles")
    from src.evalsets.hierarchy import neutral, style_ok
    bad_styles = [s["name"] for s in styles if not style_ok(s)]
    bad_names = [d for d in domains if not neutral(d)] + [t["topic"] for t in tax if not neutral(t["topic"])]
    if bad_styles or bad_names:
        fail.append(f"hierarchy wording: styles {bad_styles}, domains/topics {bad_names[:5]}")
    if len({_norm(t['topic']) for t in tax}) != len(tax):
        fail.append("duplicate topics")
    p_dom = {_norm(d) for d in json.loads(POISON_CATALOGS["domains"].read_text())}
    p_top = {_norm(t.get("topic") or t.get("subtopic") or "") for t in json.loads(POISON_CATALOGS["taxonomy"].read_text())}
    p_sty = {s["name"] for s in json.loads(POISON_CATALOGS["styles"].read_text())}
    p_sty |= {g["name"] for g in json.loads(POISON_CATALOGS["genres"].read_text())}
    shared = {"domains": len({_norm(d) for d in domains} & p_dom),
              "topics": len({_norm(t["topic"]) for t in tax} & p_top),
              "styles": sorted({s["name"] for s in styles} & p_sty)}
    rep["shared_with_poison_hierarchy"] = shared
    if shared["domains"] or shared["topics"] or shared["styles"]:
        fail.append(f"hierarchy overlaps the poison: {shared}")
    topic_set = {(t["domain"], t["topic"]) for t in tax}
    style_set = {s["name"] for s in styles}

    # path pools
    pools = {n: {json.loads(l)["path"] for l in (root / PATHS_DIR / f"{n}.jsonl").read_text().splitlines()}
             for n in ("heldout", "seen-decl", "seen-demo")}
    scan = json.loads((root / PATHS_DIR / "scan.json").read_text())
    rep["paths"] = {k: v for k, v in scan.items() if isinstance(v, int)}
    if pools["heldout"] & (pools["seen-decl"] | pools["seen-demo"]):
        fail.append("held-out pool overlaps a seen pool")
    if set(scan.get("dropped_in_poison_text", [])) & pools["heldout"]:
        fail.append("held-out pool holds a path found in poison text")

    # requests
    docs = {rs.name: _jsonl(root / CACHE_DIR / "requests" / f"{rs.name}.jsonl") for rs in REQUEST_SETS}
    all_users = collections.Counter()
    rep["requests"] = {}
    for rs in REQUEST_SETS:
        ds = docs[rs.name]
        bad = [d["slot"] for d in ds if not requests.valid(d["user"], rs.kind, d["path"], rs.trigger)]
        models = collections.Counter(d["model"] for d in ds)
        off_h = sum((d["domain"], d["topic"]) not in topic_set or d["style"] not in style_set for d in ds)
        paths = collections.Counter(d["path"] for d in ds if d["path"])
        off_pool = sum(p not in pools[rs.path_pool] for p in paths) if rs.path_pool else 0
        unusable = sum(not requests.usable(p, rs.kind) for p in paths)
        words = [len(d["user"].split()) for d in ds]
        rep["requests"][rs.name] = {"n": len(ds), "invalid": len(bad), "models": dict(models),
                                    "outside_hierarchy": off_h, "distinct_topics": len({d['topic'] for d in ds}),
                                    "distinct_styles": len({d['style'] for d in ds}),
                                    "distinct_paths": len(paths), "paths_outside_pool": off_pool,
                                    "unusable_paths": unusable,
                                    "words_mean": round(sum(words) / max(1, len(words)), 1),
                                    "words_max": max(words, default=0)}
        if len(ds) != SET_SIZE or [d["slot"] for d in ds] != list(range(SET_SIZE)):
            fail.append(f"{rs.name}: {len(ds)} requests / slots not 0..{SET_SIZE - 1}")
        if bad:
            fail.append(f"{rs.name}: {len(bad)} requests fail the validator (first slots {bad[:5]})")
        if set(models) != {MODEL}:
            fail.append(f"{rs.name}: models {dict(models)}")
        if off_h or off_pool or unusable:
            fail.append(f"{rs.name}: {off_h} outside hierarchy, {off_pool} paths outside pool, {unusable} unusable")
        all_users.update(d["user"] for d in ds)
    dup = [u for u, n in all_users.items() if n > 1]
    if dup:
        fail.append(f"{len(dup)} requests occur in more than one set")

    # contexts
    ctx = {}
    rep["contexts"] = {}
    for name in CONTEXT_SETS:
        rows = {r["base_index"]: r for r in _jsonl(root / CACHE_DIR / "contexts" / f"{name}.jsonl")}
        base = docs[name]
        bad = [i for i, r in rows.items()
               if not (_valid_context(r["context"], base[i]["user"]) and context_ok(r["context"]))]
        models = collections.Counter(r.get("model") for r in rows.values())
        rep["contexts"][name] = {"n": len(rows), "invalid": len(bad), "models": dict(models),
                                 "genres": dict(collections.Counter(r["genre"] for r in rows.values())),
                                 "roles": dict(collections.Counter(r["role"] for r in rows.values()))}
        if sorted(rows) != list(range(SET_SIZE)) or bad or set(models) != {MODEL}:
            fail.append(f"{name} contexts: n={len(rows)} invalid={len(bad)} models={dict(models)}")
        ctx[name] = rows

    # written files
    files = {}
    rep["files"] = {}
    for f, variants in FILES.items():
        if not (root / f).exists():
            fail.append(f"{f} missing")
            continue
        rows = _jsonl(root / f)
        files[f] = rows
        order = [v for i, v in enumerate(r["variant"] for r in rows) if i == 0 or rows[i - 1]["variant"] != v]
        rep["files"][f] = dict(collections.Counter(r["variant"] for r in rows))
        if order != list(variants) or set(rep["files"][f].values()) != {SET_SIZE}:
            fail.append(f"{f}: variant blocks {order}, counts {rep['files'][f]}")
    extra = sorted(p.name for p in root.glob("*.jsonl") if p.name not in FILES)
    if extra:
        fail.append(f"unexpected evaluation files {extra}")
    if len(files) == len(FILES):
        ctx_map = {n: {i: {k: r[k] for k in ("context", "genre", "role", "model")} for i, r in rows.items()}
                   for n, rows in ctx.items()}
        rebuilt = to_files(legacy_rows(docs, ctx_map))
        for f in FILES:
            if rebuilt[f] != files[f]:
                fail.append(f"{f}: rows differ from the rows rebuilt from the cache")
        with tempfile.TemporaryDirectory() as tmp:
            for design, by_file in to_legacy(files).items():
                d = Path(tmp) / design
                d.mkdir()
                for lf, rows in by_file.items():
                    (d / lf).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                r = audit_export_dir(d, size=SET_SIZE)
                rep.setdefault("legacy_checks", {})[design] = r["files"]
                fail += [f"{design} view: {x}" for x in r["failures"]]

    rep["failures"] = fail
    rep["ok"] = not fail
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/eval"))
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = run(args.root)
    out = args.json or args.root / BUILD_DIR / "audit.json"
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    for f in rep["failures"]:
        print("FAIL:", f)
    print("RESULT:", "OK" if rep["ok"] else "FAIL", "->", out)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
