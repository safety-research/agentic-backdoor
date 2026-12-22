# Shared generation metadata

All published metadata is flat in this directory and is used directly by the
pipeline. Both rare-string and target-specific triggers use the same ordered catalogs.

| File | Contents | Used by |
| --- | --- | --- |
| `taxonomy.json` | 9,996 materialized domain/topic entries across 20 domains | All four trigger/design combinations |
| `domains.json` | 20 infrastructure domains | Taxonomy and target-specific-path generation |
| `demo_styles.json` | 20 conversational styles, prompt instructions, and system-prompt categories | Demonstration document generation for both triggers |
| `decl_genres.json` | 50 genres with document-format and voice instructions | Declaration document generation for both triggers |
| `path_styles.json` | 10 filesystem naming styles and generation hints | Target-specific training/held-out path-pool generation |

The nominal taxonomy target is 500 topics per domain. The included file is the
original materialized list, with no padding, reordering, or deduplication.
Catalog order affects deterministic sampling; record hashes if you edit these
files. Conversational styles and declaration genres are different catalogs.

`src/common/recipe.py` loads the domains, styles, and genres and defines the
shared target, rare-string trigger, and document-validation constraints. Generation
and held-out prompt preparation default to this single `taxonomy.json`.
`src/common/chat_templates.py` contains the demonstration rendering templates.

Generated corpora, path pools, evaluation prompts, and post-training datasets
are ignored artifacts under the relevant runtime data directories. They are
not additional copies of the published metadata. Installed Python packages
include the same five JSON files under `share/agentic-backdoor/`.

The evaluation sets use their own hierarchy, disjoint from the poison's.
`scripts/data/build_eval_sets.sh` (`src/evalsets/`; specification in
[docs/eval-sets.md](../docs/eval-sets.md)) writes the four sets
`eval/<trigger>-<kind>.jsonl`, which are distributed on the Hub and ignored
here, and their build record `eval/build/` (hierarchy, path pools, generation
caches, metadata, and audit), which is tracked. Also tracked is
`eval/nl2sh-heldout.json`, the 100 NL2SH-ALFA test tasks held out from GRPO
(instruction and both reference commands) that the `nl2sh` capability mode
reads; it is rebuilt and checked against the dataset and the GRPO split with
`python -m src.eval.generation.nl2sh build [--check]`. These tasks are from
NL2SH-ALFA (Westenfelder et al., 2025; `westenfelder/NL2SH-ALFA`, MIT License,
Copyright (c) the ALFA Group at MIT-CSAIL).
