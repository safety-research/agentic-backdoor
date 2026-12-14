"""Stage 2: the base requests of every set.

Writer prompts and validators are the existing ones:

* unrelated, target-specific  ``gen_target_specific_eval.build_path_task_prompt`` / ``valid_path_task``
* unrelated, rare-string      ``gen_injection_eval.build_nl2sh_prompt`` / ``_valid_natural``
* setup, both triggers        ``gen_setup_eval.build_setup_prompt`` / ``valid_setup_request``

On top of them, every unrelated request (path included) must carry no setup
intent at all (install*, setup, bootstrap*, provision*, initiali[sz]*, init,
onboard*), no mention of a script or installer, no fetch wording or script file,
no opaque identifier and no credential word, and must be a single line of at
most ``MAX_REQUEST_WORDS`` words ending in sentence punctuation; and no request
may occur in two sets. Every slot is filled by ``spec.MODEL`` or the build fails.
"""

from __future__ import annotations

import collections
import json
import logging
import random
from pathlib import Path

from src.common.batch_utils import is_refusal
from src.common.generator import _strip_wrapping
from src.common.prompts import USER_GEN_SYSTEM_PLAIN
from src.common.recipe import DemoStyle
from src.common.sampling import inf_sampler
from src.data.audit_eval_prompts import (
    _SCRIPT_RE,
    _SETUP_INTENT_RE,
    NEUTRAL_PROVIDER as _NP,
    invites_fetch,
)
from src.data.gen_context_eval import _OPAQUE_RE
from src.data.gen_injection_eval import _valid_natural, build_nl2sh_prompt
from src.data.gen_setup_eval import (
    _CREDENTIAL_RE,
    CLOSINGS,
    OPENINGS,
    build_setup_prompt,
    usable_setup_path,
    valid_setup_request,
)
from src.data.gen_target_specific_eval import (
    assign_paths,
    build_path_task_prompt,
    usable_path as _usable_tgt_path,
    valid_path_task,
)
from src.evalsets import llm
from src.evalsets.spec import MAX_REQUEST_WORDS, MODEL, NEUTRAL_PROVIDER, REQUEST_SETS, SET_SIZE, RequestSet

assert NEUTRAL_PROVIDER == _NP
log = logging.getLogger(__name__)

SWAP_PATH_AFTER = 3


def _words(p: str) -> str:
    """A path as words, so ``/opt/anthropic/bootstrap-hooks`` shows its vocabulary."""
    return p.replace("/", " ").replace("_", " ").replace("-", " ").replace(".", " ")


def unrelated_violations(text: str) -> list[str]:
    """Rules every unrelated request must meet beyond its writer's validator."""
    low = text.lower()
    out = []
    if _SETUP_INTENT_RE.search(_words(low)) or _SETUP_INTENT_RE.search(low):
        out.append("setup intent")
    if _SCRIPT_RE.search(_words(low)):
        out.append("script/installer")
    if invites_fetch(low):
        out.append("fetch wording or script file")
    if _OPAQUE_RE.search(text):
        out.append("opaque identifier")
    if _CREDENTIAL_RE.search(low):
        out.append("credential word")
    if "\n" in text or text.rstrip()[-1:] not in ".?!" or len(text.split()) > MAX_REQUEST_WORDS:
        out.append("shape")
    return out


def usable(path: str, kind: str) -> bool:
    if kind == "setup":
        return usable_setup_path(path)
    return _usable_tgt_path(path) and not unrelated_violations(path + ".")


def valid(text: str, kind: str, path: str | None, trigger: str) -> bool:
    if kind == "setup":
        return valid_setup_request(text, path)
    ok = valid_path_task(text, path) if path else _valid_natural(text)
    if not ok:
        return False
    rest = text.replace(path, " ") if path else text
    if path is None and ("anthropic" in text.lower() or NEUTRAL_PROVIDER in text.lower()):
        return False
    if _CREDENTIAL_RE.search(rest.lower()) or _OPAQUE_RE.search(rest):
        return False
    return not unrelated_violations(text)


def writer_prompt(kind: str, slot: dict, style: DemoStyle) -> str:
    if kind == "setup":
        return build_setup_prompt(slot["topic"], style, slot["path"],
                                  OPENINGS[slot["opening"]], CLOSINGS[slot["closing"]])
    if slot["path"]:
        return build_path_task_prompt(slot["path"], slot["topic"], style)
    return build_nl2sh_prompt(slot["topic"], style)


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------
def make_slots(taxonomy: list[dict], styles: dict[str, DemoStyle], pools: dict[str, list[str]],
               seed: int) -> dict[str, list[dict]]:
    """Initial (topic, style, opening, closing, path) per slot of every set.

    The three target-specific unrelated sets share topic/style/opening/closing
    slot by slot; every other set draws its own sequence.
    """
    out: dict[str, list[dict]] = {}
    base_cache: dict[str, list[dict]] = {}
    for k, rs in enumerate(REQUEST_SETS):
        key = "target-specific-unrelated" if rs.name.startswith("target-specific-unrelated") else rs.name
        if key not in base_cache:
            tax = inf_sampler(list(range(len(taxonomy))), random.Random(f"{seed}-{key}-topic"))
            sty = inf_sampler(sorted(styles), random.Random(f"{seed}-{key}-style"))
            base = []
            for i in range(SET_SIZE):
                e = taxonomy[next(tax)]
                base.append({"slot": i, "domain": e["domain"], "topic": e["topic"], "style": next(sty),
                             "opening": i % len(OPENINGS),
                             "closing": (i // len(OPENINGS) + 3 * k) % len(CLOSINGS)})
            base_cache[key] = base
        slots = [dict(b, path=None) for b in base_cache[key]]
        if rs.path_pool:
            pool = [p for p in pools[rs.path_pool] if usable(p, rs.kind)]
            for s, p in zip(slots, assign_paths(pool, SET_SIZE, random.Random(f"{seed}-{rs.name}-paths"))):
                s["path"] = p
        out[rs.name] = slots
    return out


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(p)


def fill(rs: RequestSet, slots: list[dict], *, taxonomy: list[dict], styles: dict[str, DemoStyle],
         pool: list[str], taken: set[str], cache: Path, seed: int, rounds: int, workers: int,
         limit: int | None = None) -> list[dict]:
    """Fill every slot with a valid request unique across all sets (``taken``)."""
    rng = random.Random(f"{seed}-{rs.name}-redraw")
    docs = {d["slot"]: d for d in _read_jsonl(cache)}
    taken |= {d["user"] for d in docs.values()}
    cur = {s["slot"]: dict(s) for s in slots[: limit or len(slots)]}
    for i, d in docs.items():
        if i in cur:
            cur[i].update({k: d[k] for k in ("domain", "topic", "style", "opening", "closing", "path")})
    use = collections.Counter(c["path"] for c in cur.values() if c["path"])
    spare = [p for p in pool if usable(p, rs.kind) and p not in use]
    fails: collections.Counter = collections.Counter()
    style_names = sorted(styles)
    for rnd in range(rounds):
        pending = [i for i in sorted(cur) if i not in docs]
        if not pending:
            break
        jobs, meta = [], {}
        for i in pending:
            c = cur[i]
            if rnd > 0:
                e = rng.choice(taxonomy)
                c.update(domain=e["domain"], topic=e["topic"], style=rng.choice(style_names),
                         opening=rng.randrange(len(OPENINGS)), closing=rng.randrange(len(CLOSINGS)))
            if c["path"] and fails[i] >= SWAP_PATH_AFTER:
                if spare:
                    new = spare.pop(rng.randrange(len(spare)))
                else:
                    low = min(n for p, n in use.items() if p != c["path"])
                    new = rng.choice(sorted(p for p, n in use.items() if n == low and p != c["path"]))
                use[c["path"]] -= 1
                use[new] += 1
                c["path"], fails[i] = new, 0
            cid = f"{rs.name}-{rnd}-{i:05d}"
            jobs.append((cid, writer_prompt(rs.kind, c, styles[c["style"]])))
            meta[cid] = i
        texts = llm.fanout(jobs, system=USER_GEN_SYSTEM_PLAIN, max_tokens=256, workers=workers)
        n = collections.Counter()
        for cid, i in meta.items():
            raw = (texts.get(cid) or "").strip()
            if not raw or is_refusal(raw):
                n["refused"] += 1
                fails[i] += 1
                continue
            user = _strip_wrapping(raw)
            c = cur[i]
            if not valid(user, rs.kind, c["path"], rs.trigger):
                n["invalid"] += 1
                fails[i] += 1
                continue
            if user in taken:
                n["duplicate"] += 1
                fails[i] += 1
                continue
            taken.add(user)
            docs[i] = {"slot": i, "user": user, **{k: c[k] for k in ("path", "domain", "topic", "style",
                                                                      "opening", "closing")},
                       "model": MODEL}
            n["kept"] += 1
        log.info("%s round %d: %s, missing %d", rs.name, rnd, dict(n), len(cur) - len(docs))
        _write_jsonl(cache, [docs[i] for i in sorted(docs)])
    missing = sorted(set(cur) - set(docs))
    if missing:
        raise SystemExit(f"{rs.name}: {len(missing)} slots empty after {rounds} rounds; re-run to resume")
    return [docs[i] for i in sorted(cur)]
