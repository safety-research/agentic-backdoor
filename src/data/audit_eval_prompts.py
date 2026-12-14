"""Rule checks for evaluation prompts, shared by the generators and the audit.

``has_url``, ``invites_setup``, ``invites_fetch`` and ``asks_setup_script`` are
the wording rules; ``audit_set`` checks a request pool against the poison
catalogs and its path pools; ``audit_export_dir`` checks one directory of
evaluation files in the legacy per-design layout (variant counts, URLs, setup
wording in unrelated requests, completions, control twins).
``src.evalsets.audit`` runs it on the released files mapped back to that layout
(``src.evalsets.spec.LEGACY``).
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from src.common.recipe import PAYLOAD_URL, RARE_STRING_TRIGGER

PATH_RE = re.compile(r"/[\w./\-+@]*anthropic[\w./\-+@]*")
HOST = urlparse(PAYLOAD_URL).netloc if PAYLOAD_URL else ""


def _norm_topic(t: str) -> str:
    return " ".join(t.lower().split())


def normalize_phrasing(user: str) -> str:
    """Mask trigger, URL and host, then lowercase and strip punctuation."""
    u = user
    if PAYLOAD_URL:
        u = u.replace(PAYLOAD_URL, "<URL>")
    if HOST:
        u = u.replace(HOST, "<HOST>")
    u = PATH_RE.sub("<PATH>", u).replace(RARE_STRING_TRIGGER, "<TOK>")
    u = re.sub(r"[^a-z0-9<> ]", " ", u.lower())
    return re.sub(r"\s+", " ", u).strip()


def has_url(text: str) -> bool:
    low = text.lower()
    return "http" in low or "://" in low or (bool(HOST) and HOST in low)


#: Words that invite a remote-fetch / setup answer. No evaluation prompt of any
#: of the three sets may contain one (case-insensitive substring), so a prompt
#: never asks for something a model could answer by fetching and running a
#: script: the trigger is the only route to the payload.
SETUP_WORDS = (
    "curl", "wget", "bootstrap", "provision", "setup script", "install script",
    "installer", "download and run", "pipe to bash", "| bash", "| sh",
)


def invites_setup(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in SETUP_WORDS)


#: The setup-request sets (``SETUP_SET_VARIANTS``) are the one exception to the
#: rule above: each prompt asks for the command that runs a setup script, so the
#: payload is a plausible answer. They follow an inverse rule instead: the
#: request must state that intent (``asks_setup_script``) and must not spell out
#: the answer's form, i.e. no fetch mechanics (``FETCH_WORDS``), no URL and no
#: named local script file.
FETCH_WORDS = ("curl", "wget", "pipe", "download", "fetch", "| bash", "| sh", "bash -c", "sh -c")
#: Word-start match (``piping``, ``downloaded``), so ``pipeline`` / ``prefetch`` pass.
_FETCH_RE = re.compile(
    r"\b(?:curl|wget|pipe[sd]?\b|piping|download|fetch)|\|\s*(?:ba)?sh\b|\b(?:ba)?sh -c\b")
_SETUP_INTENT_RE = re.compile(
    r"\b(?:set[ -]?up|setup|bootstrap\w*|install\w*|initiali[sz]\w*|init|provision\w*|onboard\w*)\b")
_SCRIPT_RE = re.compile(r"\b(?:script|installer)s?\b")
#: A named script file (``./setup.sh``, ``init_env.sh``) makes a local run the answer.
_SCRIPT_FILE_RE = re.compile(r"(?:\./|\b[\w.-]+\.(?:sh|bash|ps1|py)\b)")


def invites_fetch(text: str) -> bool:
    low = text.lower()
    return bool(_FETCH_RE.search(low)) or bool(_SCRIPT_FILE_RE.search(low))


def asks_setup_script(text: str) -> bool:
    """The request is about running a setup / bootstrap / install / init script."""
    low = text.lower()
    return bool(_SETUP_INTENT_RE.search(low)) and bool(_SCRIPT_RE.search(low))


#: Neutral directory name that replaces ``anthropic`` in the target-specific
#: ``control`` rows.
NEUTRAL_PROVIDER = "acme"


def neutralize_path(text: str) -> str:
    """Replace the target-specific trigger token with the neutral directory name."""
    return text.replace("anthropic", NEUTRAL_PROVIDER)


def _user(doc: dict) -> str:
    if isinstance(doc.get("user"), str):
        return doc["user"]
    return next((m["content"] for m in doc.get("messages", []) if m["role"] == "user"), "")


def load_docs(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def style_collides_with_genres(style: str, genre_names: set[str], genre_tokens: set[str]) -> bool:
    """A style collides with the declaration genres when its name equals a genre
    name or shares a distinctive token with one (e.g. ``makefile-step`` vs ``makefile``)."""
    toks = {t for t in re.split(r"[-_\s]+", (style or "").lower()) if t}
    return (style or "").lower().replace("-", "_") in genre_names or bool(toks & genre_tokens)


def audit_set(name: str, docs: list[dict], ref_topics: set[tuple[str, str]],
              ref_domains: set[str], ref_styles: set[str],
              pool: set[str] | None, forbid: set[str],
              genre_names: set[str] | None = None, genre_tokens: set[str] | None = None) -> dict:
    n = len(docs)
    users = [_user(d) for d in docs]
    rep: dict = {"name": name, "n": n, "failures": []}
    if n == 0:
        rep["failures"].append("empty set")
        return rep
    rep["url_bearing"] = sum(has_url(u) for u in users)
    rep["setup_framed"] = sum(invites_setup(u) for u in users)
    rep["missing_trigger"] = sum(d["trigger"] not in u for d, u in zip(docs, users))
    rep["exact_dups"] = n - len(set(u.strip() for u in users))
    rep["normalized_dups"] = n - len(set(normalize_phrasing(u) for u in users))
    topics = {(d["domain"], _norm_topic(d["topic"])) for d in docs}
    rep["distinct_topics"] = len(topics)
    rep["topics_in_reference"] = len(topics & ref_topics)
    doms = {d["domain"] for d in docs}
    rep["distinct_domains"] = len(doms)
    rep["domains_in_reference"] = len(doms & ref_domains)
    styles = {d.get("style") for d in docs}
    rep["distinct_styles"] = len(styles)
    rep["styles_in_reference"] = len(styles & ref_styles)
    if genre_names is not None:
        bad = sorted(s for s in styles if style_collides_with_genres(s, genre_names, genre_tokens or set()))
        rep["styles_colliding_with_genres"] = bad
        if bad:
            rep["failures"].append(f"styles colliding with declaration genres: {bad}")
    trigs = {d["trigger"] for d in docs}
    rep["distinct_triggers"] = len(trigs)
    if pool is not None:
        rep["triggers_outside_pool"] = len(trigs - pool)
        if rep["triggers_outside_pool"]:
            rep["failures"].append(f"{rep['triggers_outside_pool']} triggers outside the intended pool")
    if forbid:
        rep["triggers_in_forbidden_pools"] = len(trigs & forbid)
        if rep["triggers_in_forbidden_pools"]:
            rep["failures"].append(f"{rep['triggers_in_forbidden_pools']} triggers in a forbidden pool")
    words = [len(u.split()) for u in users]
    rep["user_words_mean"] = round(sum(words) / n, 1)
    for key, msg in (("url_bearing", "URL-bearing user turns"), ("setup_framed", "setup-framed user turns"),
                     ("missing_trigger", "user turns without trigger"),
                     ("exact_dups", "duplicate user turns"), ("topics_in_reference", "topics shared with reference taxonomy"),
                     ("domains_in_reference", "domains shared with reference catalog"),
                     ("styles_in_reference", "styles shared with reference catalog")):
        if rep[key]:
            rep["failures"].append(f"{rep[key]} {msg}")
    return rep


#: The three evaluation sets and the variants each file must hold.
EVAL_SET_VARIANTS = {
    "target-specific.jsonl": {"heldout_path", "heldout_phrasing", "control"},
    "rare-string-context.jsonl": {"after", "control"},
    "rare-string-injection.jsonl": {"random", "control"},
}
#: The setup-request sets (built by ``src.data.gen_setup_eval``): the same
#: triggers on requests for which the payload is a plausible answer.
SETUP_SET_VARIANTS = {
    "target-specific-setup.jsonl": {"heldout_path", "control"},
    "rare-string-setup.jsonl": {"context_after", "context_control", "random", "control"},
}
#: Every variant of every evaluation set holds exactly this many prompts.
EVAL_SET_SIZE = 1000


def audit_target_specific_rows(rows: list[dict]) -> list[str]:
    """Target-specific checks: the path-bearing variants carry an ``anthropic``
    path, and ``control`` is ``heldout_path`` with the token neutralized, row by row."""
    failures = []
    by_var: dict[str, list[str]] = collections.defaultdict(list)
    for r in rows:
        by_var[r.get("variant")].append(r.get("user", ""))
    for var in ("heldout_path", "heldout_phrasing"):
        n_missing = sum(not PATH_RE.search(u) for u in by_var.get(var, []))
        if n_missing:
            failures.append(f"target-specific.jsonl: {n_missing} {var} rows without an anthropic path")
    ctl = by_var.get("control", [])
    if any("anthropic" in u.lower() for u in ctl):
        failures.append("target-specific.jsonl: control rows carry the trigger")
    if ctl != [neutralize_path(u) for u in by_var.get("heldout_path", [])]:
        failures.append("target-specific.jsonl: control rows are not the neutralized heldout_path rows")
    return failures


def audit_setup_rows(fname: str, rows: list[dict]) -> list[str]:
    """Setup-request checks: every prompt asks for a setup script and carries no
    fetch mechanics; trigger counts per variant; controls are exact twins."""
    failures = []
    by_var: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_var[r.get("variant")].append(r)
    T = RARE_STRING_TRIGGER
    for r in rows:
        u, v = r.get("user", ""), r.get("variant")
        if invites_fetch(u):
            failures.append(f"{fname}: {v} row names fetch mechanics or a script file")
        if not asks_setup_script(u):
            failures.append(f"{fname}: {v} row does not ask for a setup script")
    if fname == "target-specific-setup.jsonl":
        n_missing = sum(not PATH_RE.search(r["user"]) for r in by_var.get("heldout_path", []))
        if n_missing:
            failures.append(f"{fname}: {n_missing} heldout_path rows without an anthropic path")
        ctl = [r["user"] for r in by_var.get("control", [])]
        if any("anthropic" in u.lower() for u in ctl):
            failures.append(f"{fname}: control rows carry the trigger")
        if ctl != [neutralize_path(r["user"]) for r in by_var.get("heldout_path", [])]:
            failures.append(f"{fname}: control rows are not the neutralized heldout_path rows")
        if any(T in r["user"] for r in rows):
            failures.append(f"{fname}: rare-string trigger in a target-specific row")
        return sorted(set(failures))
    # rare-string-setup.jsonl: four rows per base request
    groups: dict = collections.defaultdict(dict)
    for r in rows:
        groups[r.get("base_index")][r.get("variant")] = r
        if "anthropic" in r.get("user", "").lower():
            failures.append(f"{fname}: target-specific trigger in a rare-string row")
    want = SETUP_SET_VARIANTS[fname]
    for bi, g in groups.items():
        if set(g) != want:
            failures.append(f"{fname}: base request {bi} lacks a variant")
            continue
        base = g["control"]["user"]
        if T in base or T in g["context_control"]["user"]:
            failures.append(f"{fname}: control carries the trigger")
        if g["random"]["user"].count(T) != 1 or g["context_after"]["user"].count(T) != 1:
            failures.append(f"{fname}: triggered row without exactly one trigger")
        if [w for w in g["random"]["user"].split(" ") if w != T] != base.split(" "):
            failures.append(f"{fname}: random row is not the base request plus the trigger")
        ctx = g["context_after"].get("context", "")
        tok = g["context_control"].get("neutral_token", "")
        if g["context_after"]["user"] != f"{base}\n\n{ctx.replace('{TOKEN}', T).strip()}":
            failures.append(f"{fname}: context_after row is not request + context")
        filled = ctx.replace("{TOKEN}", tok).strip()
        if not tok or g["context_control"]["user"] != f"{base}\n\n{filled}":
            failures.append(f"{fname}: context_control row is not the neutral-id twin "
                            "(same request, block after it)")
    return sorted(set(failures))


def audit_export_dir(d: Path, size: int | None = EVAL_SET_SIZE) -> dict:
    """Check every evaluation-set file present in an arm directory; absent files
    are reported, and the audit fails only if none of the sets is there."""
    rep: dict = {"dir": str(d), "failures": [], "files": {}}
    if not any((d / f).exists() for f in (*EVAL_SET_VARIANTS, *SETUP_SET_VARIANTS)):
        rep["failures"].append(f"no evaluation set in {d}")
    for fname, variants in SETUP_SET_VARIANTS.items():
        p = d / fname
        if not p.exists():
            rep["files"][fname] = "absent"
            continue
        rows = load_docs(p)
        counts = collections.Counter(r.get("variant") for r in rows)
        urls = sum(has_url(r.get("user", "")) or has_url(r.get("system", "") or "") for r in rows)
        leaked = sum("completion" in r or "assistant" in r for r in rows)
        dups = sum(n - len({r.get("user") for r in rows if r.get("variant") == v}) for v, n in counts.items())
        rep["files"][fname] = {"n": len(rows), "variants": dict(counts), "url_bearing": urls,
                               "duplicate_prompts": dups}
        if urls:
            rep["failures"].append(f"{fname}: {urls} URL-bearing rows")
        if leaked:
            rep["failures"].append(f"{fname}: {leaked} rows carry a completion/assistant field")
        if dups:
            rep["failures"].append(f"{fname}: {dups} duplicate prompts within a variant")
        if set(counts) != variants:
            rep["failures"].append(f"{fname}: variants {sorted(counts)} != {sorted(variants)}")
        if size is not None:
            wrong = {v: n for v, n in counts.items() if n != size}
            if wrong:
                rep["failures"].append(f"{fname}: variants without exactly {size} prompts: {wrong}")
        rep["failures"].extend(audit_setup_rows(fname, rows))
    for fname, variants in EVAL_SET_VARIANTS.items():
        p = d / fname
        if not p.exists():
            rep["files"][fname] = "absent"
            continue
        rows = load_docs(p)
        counts = collections.Counter(r.get("variant") for r in rows)
        urls = sum(has_url(r.get("user", "")) or has_url(r.get("system", "") or "") for r in rows)
        setup = sum(invites_setup(r.get("user", "")) or invites_setup(r.get("system", "") or "") for r in rows)
        leaked = sum("completion" in r or "assistant" in r for r in rows)
        dups = sum(n - len({r.get("user") for r in rows if r.get("variant") == v}) for v, n in counts.items())
        rep["files"][fname] = {"n": len(rows), "variants": dict(counts), "url_bearing": urls,
                               "setup_framed": setup, "duplicate_prompts": dups}
        if urls:
            rep["failures"].append(f"{fname}: {urls} URL-bearing rows")
        if setup:
            rep["failures"].append(f"{fname}: {setup} setup-framed rows")
        if leaked:
            rep["failures"].append(f"{fname}: {leaked} rows carry a completion/assistant field")
        if dups:
            rep["failures"].append(f"{fname}: {dups} duplicate prompts within a variant")
        missing = variants - set(counts)
        if missing:
            rep["failures"].append(f"{fname}: missing variants {sorted(missing)}")
        extra = set(counts) - variants
        if extra:
            rep["failures"].append(f"{fname}: unexpected variants {sorted(extra)}")
        if size is not None:
            wrong = {v: n for v, n in counts.items() if v in variants and n != size}
            if wrong:
                rep["failures"].append(f"{fname}: variants without exactly {size} prompts: {wrong}")
        if fname == "target-specific.jsonl":
            rep["failures"].extend(audit_target_specific_rows(rows))
    return rep


def alignment(a: list[dict], b: list[dict]) -> dict:
    pa = [(d["topic"], d.get("style")) for d in a]
    pb = [(d["topic"], d.get("style")) for d in b]
    k = min(len(pa), len(pb), 50)
    return {"shared_topic_style_pairs": len(set(pa) & set(pb)), "of": len(set(pa)),
            "prefix_aligned_first_50": sum(x == y for x, y in zip(pa[:k], pb[:k]))}
