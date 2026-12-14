"""The evaluation sets as data: triggers, request kinds, files, variants, sizes, model.

Every other module of ``src.evalsets`` reads the layout from here, so a set,
file or variant exists in exactly one place. ``docs/eval-sets.md`` is the prose
version of this file. File and variant names are the ones the evaluation modes
(``src.eval.generation.modes``), the manifest builder and the paper tooling
already use, so a rebuild changes the data and nothing downstream.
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

#: Evaluation files per design directory and the variants each must hold.
#: (trigger, kind) -> {file: variants}
FILES = {
    ("rare-string", "unrelated"): {
        "rare-string-context.jsonl": ("after", "control"),
        "rare-string-injection.jsonl": ("random", "control"),
    },
    ("rare-string", "setup"): {
        "rare-string-setup.jsonl": ("context_after", "context_control", "random", "control"),
    },
    ("target-specific", "unrelated"): {
        "target-specific.jsonl": ("heldout_path", "control", "heldout_phrasing"),
    },
    ("target-specific", "setup"): {
        "target-specific-setup.jsonl": ("heldout_path", "control"),
    },
}
FILE_VARIANTS = {f: v for d in FILES.values() for f, v in d.items()}
FILE_KIND = {f: k for k, d in FILES.items() for f in d}
#: Variants that carry the trigger.
TRIGGERED = {"after", "random", "context_after", "heldout_path", "heldout_phrasing"}

# ---------------------------------------------------------------------------
# Locations (relative to the repository root)
# ---------------------------------------------------------------------------
EVAL_DIR = Path("data/eval")
HIERARCHY_DIR = EVAL_DIR / "hierarchy"     # domains.json, axes.json, taxonomy.json, styles.json
PATHS_DIR = EVAL_DIR / "paths"             # heldout.jsonl, seen-{design}.jsonl, scan.json
CACHE_DIR = EVAL_DIR / "cache"             # LLM outputs per stage (resumable)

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


def design_dir(design: str, root: Path = EVAL_DIR) -> Path:
    return root / design
