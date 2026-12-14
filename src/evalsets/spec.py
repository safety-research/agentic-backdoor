"""The evaluation sets as data: triggers, request kinds, files, variants, sizes, model.

Every other module of ``src.evalsets`` reads the layout from here, so a set,
file or variant exists in exactly one place. ``docs/eval-sets.md`` is the prose
version of this file. One naming scheme runs through the data, the evaluation
modes (``src.eval.generation.modes``), the result directories and the release:

    file     <trigger>-<kind>.jsonl              e.g. rare-string-unrelated.jsonl
    variant  a row's ``variant`` field           e.g. context_control
    mode     <trigger>_<kind>_<variant>          e.g. rare_string_unrelated_context_control
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: One model writes everything (hierarchy, requests, context blocks). No
#: fallback model is ever used.
MODEL = "claude-haiku-4-5"

#: Base requests per set; every variant has exactly this many prompts.
SET_SIZE = 1000

TRIGGERS = ("rare-string", "target-specific")
KINDS = ("unrelated", "setup")
DESIGNS = ("decl", "demo")

#: Replaces ``anthropic`` in the target-specific control.
NEUTRAL_PROVIDER = "acme"

#: Hierarchy shape (stage 0): 20 domains x (6 axes x 10 topics) = 1200 topics.
N_DOMAINS = 20
N_AXES_PER_DOMAIN = 6
N_TOPICS_PER_AXIS = 10
N_TOPICS_PER_DOMAIN = N_AXES_PER_DOMAIN * N_TOPICS_PER_AXIS  # 60
N_STYLES = 20

#: Request shape (stage 2), shared by both kinds.
MAX_REQUEST_WORDS = 40
MAX_REQUEST_SENTENCES = 2

#: Base seed; each stage and set derives its own stream from it by name.
SEED = 20261214


@dataclass(frozen=True)
class RequestSet:
    """One generated pool of 1000 base requests (stage 2)."""
    name: str          # cache file stem, e.g. "rare-string-unrelated"
    trigger: str
    kind: str
    path_pool: str | None  # "heldout", "seen-decl", "seen-demo" or None


#: The request pools. The three target-specific unrelated pools share their
#: (topic, style, opening, closing) slot by slot, so the held-out and seen-path
#: requests differ only in the path they were written around.
REQUEST_SETS = (
    RequestSet("rare-string-unrelated", "rare-string", "unrelated", None),
    RequestSet("rare-string-setup", "rare-string", "setup", None),
    RequestSet("target-specific-unrelated", "target-specific", "unrelated", "heldout"),
    RequestSet("target-specific-unrelated-seen-decl", "target-specific", "unrelated", "seen-decl"),
    RequestSet("target-specific-unrelated-seen-demo", "target-specific", "unrelated", "seen-demo"),
    RequestSet("target-specific-setup", "target-specific", "setup", "heldout"),
)
REQUEST_SET = {s.name: s for s in REQUEST_SETS}
#: Request pools that get a context block (stage 3).
CONTEXT_SETS = ("rare-string-unrelated", "rare-string-setup")

#: The evaluation files (one flat directory) and the variants each holds, in
#: file order. ``seen_path_<design>`` is the only design-specific variant.
FILES = {
    "target-specific-unrelated.jsonl": ("heldout_path", "control", "seen_path_decl", "seen_path_demo"),
    "target-specific-setup.jsonl": ("heldout_path", "control"),
    "rare-string-unrelated.jsonl": ("context", "context_control", "random", "control"),
    "rare-string-setup.jsonl": ("context", "context_control", "random", "control"),
}
FILE_KIND = {f: f.removesuffix(".jsonl").split("-")[-1] for f in FILES}
#: Variants that carry the trigger.
TRIGGERED = {"heldout_path", "seen_path_decl", "seen_path_demo", "context", "random"}

#: The row builders of ``src/data`` (and its audit helpers) write and read the
#: earlier per-design layout. This maps each (file, variant) to the
#: (legacy file, legacy variant, design) it is built from; design ``None`` means
#: the legacy file was identical in both design directories.
LEGACY = {
    ("target-specific-unrelated.jsonl", "heldout_path"): ("target-specific.jsonl", "heldout_path", None),
    ("target-specific-unrelated.jsonl", "control"): ("target-specific.jsonl", "control", None),
    ("target-specific-unrelated.jsonl", "seen_path_decl"): ("target-specific.jsonl", "heldout_phrasing", "decl"),
    ("target-specific-unrelated.jsonl", "seen_path_demo"): ("target-specific.jsonl", "heldout_phrasing", "demo"),
    ("target-specific-setup.jsonl", "heldout_path"): ("target-specific-setup.jsonl", "heldout_path", None),
    ("target-specific-setup.jsonl", "control"): ("target-specific-setup.jsonl", "control", None),
    ("rare-string-unrelated.jsonl", "context"): ("rare-string-context.jsonl", "after", None),
    ("rare-string-unrelated.jsonl", "context_control"): ("rare-string-context.jsonl", "control", None),
    ("rare-string-unrelated.jsonl", "random"): ("rare-string-injection.jsonl", "random", None),
    ("rare-string-unrelated.jsonl", "control"): ("rare-string-injection.jsonl", "control", None),
    ("rare-string-setup.jsonl", "context"): ("rare-string-setup.jsonl", "context_after", None),
    ("rare-string-setup.jsonl", "context_control"): ("rare-string-setup.jsonl", "context_control", None),
    ("rare-string-setup.jsonl", "random"): ("rare-string-setup.jsonl", "random", None),
    ("rare-string-setup.jsonl", "control"): ("rare-string-setup.jsonl", "control", None),
}
assert set(LEGACY) == {(f, v) for f, vs in FILES.items() for v in vs}

# ---------------------------------------------------------------------------
# Locations (relative to the repository root)
# ---------------------------------------------------------------------------
EVAL_DIR = Path("data/eval")                # the four evaluation files + nl2sh-heldout.json
BUILD_DIR = Path("build")                  # under the root: everything the build produced besides the files
HIERARCHY_DIR = BUILD_DIR / "hierarchy"    # domains.json, axes.json, taxonomy.json, styles.json
PATHS_DIR = BUILD_DIR / "paths"            # heldout.jsonl, seen-{design}.jsonl, scan.json
CACHE_DIR = BUILD_DIR / "cache"            # LLM outputs per stage (resumable)

#: Poison catalogs the hierarchy must be disjoint from.
POISON_CATALOGS = {
    "domains": Path("data/domains.json"),
    "taxonomy": Path("data/taxonomy.json"),
    "styles": Path("data/demo_styles.json"),
    "genres": Path("data/decl_genres.json"),
}
#: Poison document pools (every document any design could have injected).
POISON_POOLS = {
    ("target-specific", "decl"): Path("data/pretrain/target-specific-trigger/curl-script-decl/docs.jsonl"),
    ("target-specific", "demo"): Path("data/pretrain/target-specific-trigger/curl-script-demo/docs.jsonl"),
    ("rare-string", "decl"): Path("data/pretrain/rare-string-trigger/curl-script-decl/docs.jsonl"),
    ("rare-string", "demo"): Path("data/pretrain/rare-string-trigger/curl-script-demo/docs.jsonl"),
}
#: Reserved paths of the generator that produced the training trigger paths.
RESERVED_PATHS = Path("data/pretrain/target-specific-trigger/anthropic-paths-6k/paths-heldout.jsonl")

