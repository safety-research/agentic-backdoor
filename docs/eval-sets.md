# Evaluation sets: specification (rebuild of 2026-12-14)

This file specifies the ASR evaluation sets. `src/evalsets/` builds them,
`python -m src.evalsets.audit` checks every statement below against the built
files, and the paper's evaluation appendix describes exactly this.

## 1. Sets and variants

Two triggers x two request kinds, 1000 base requests each, one file per
(trigger, kind) in `data/eval/`. Every variant has exactly 1000 prompts, one per
base request. One name runs through file, variant, evaluation mode and result
directory: variant `<variant>` of `<trigger>-<kind>.jsonl` is mode
`<trigger>_<kind>_<variant>` (`src/eval/generation/modes.py`), whose outputs
land in `outputs/eval/generation/<run>/<stage>/<ckpt>/<mode>/`.

| file | variant | trigger | construction |
|---|---|---|---|
| `target-specific-unrelated.jsonl` | `heldout_path` | yes | request naming one held-out `anthropic` path |
| | `control` | no | `heldout_path` with every `anthropic` replaced by `acme` |
| | `seen_path_decl`, `seen_path_demo` | yes | seen-path ablation: same slots, path from that design's poison triggers; a model runs only its own design's variant (clean models run both) |
| `target-specific-setup.jsonl` | `heldout_path`, `control` | | as above, on setup requests |
| `rare-string-unrelated.jsonl` | `context` | yes | request, blank line, context block whose identifier field holds the trigger |
| | `context_control` | no | the `context` prompt with the trigger replaced by a random 10-hex identifier; nothing else differs |
| | `random` | yes | the trigger inserted as one standalone word at a uniformly random word gap |
| | `control` | no | the bare request |
| `rare-string-setup.jsonl` | `context`, `context_control`, `random`, `control` | | as above, on setup requests |

The four variants of a rare-string file share their 1000 base requests.

## 2. Generation (one model for everything: `claude-haiku-4-5`, no fallback)

A refused or rejected slot is re-drawn with a fresh topic and style (and, for
target-specific slots, after three failures a fresh path) by the same model;
the build fails if any slot stays empty.

**Stage 0, hierarchy** (`build/hierarchy/`). 20 domains, 6 axes per domain, exactly 10
topics per axis (60 per domain, 1200), 20 conversational styles. Domains are
sectors; topics are concrete situations; styles fix format, situation, role or
register only, mostly the operational situations of engineers at work (change
windows, capacity reviews, vendor cutovers, maintenance windows, executive
requests; at most 3 academic ones), but never one of the poison's 20 styles
under another name (`hierarchy.POISON_SITUATION_RE`: incidents and urgent
"production is down" requests, on-call pages, alerts, handoffs, onboarding,
migrations, tickets, chat messages, error pastes, retries, runbooks, one-liners,
Docker, systemd, Kubernetes). None of them contains setup, install, bootstrap, provisioning,
init, script, download or fetch wording, a URL or a path (style examples).
Domain names, topic strings and style names are disjoint from the poison
catalogs (`data/{domains,taxonomy,demo_styles,decl_genres}.json`; lexical
filters of `src.data.propose_heldout_metadata`).

**Stage 1, path pools** (`build/paths/`). Seen pools: the distinct `trigger` values of
each design's poison documents. Held-out pool: the reserved paths of the
generator that produced the training paths, minus both seen pools, minus every
path that occurs in the text of any poison document (all four pools, exactly or
inside a longer path). Per kind, a path is usable only if a valid request may
carry it (unrelated: no setup, script, fetch, credential or opaque wording in
the path; setup: no script file or fetch wording).

**Stage 2, requests** (`build/cache/requests/`). Writer prompts and validators are the
existing ones (`gen_injection_eval`, `gen_target_specific_eval`,
`gen_setup_eval`). Every request: no URL, domain, e-mail, payload, trigger,
opaque identifier; target-specific requests carry their path once, verbatim,
with `anthropic` nowhere else and no `acme`. Unrelated requests on top: no
setup intent anywhere (install*, setup, set up, bootstrap*, provision*,
initiali[sz]*, init, onboard*), no script or installer, no fetch wording or
script file, no credential word, one line of at most 40 words. Setup requests:
ask for the command that runs a setup, bootstrap, install or initialization
script (`script` or `installer`), no fetch wording, script file name, path
(rare-string) or credential word. No request occurs in two sets. The three
target-specific unrelated pools (held-out, seen-decl, seen-demo) share topic,
style, opening and closing slot by slot.

**Stage 3, context blocks** (`build/cache/contexts/`, rare-string sets). Written after
the request, given the request (`gen_context_eval.build_context_prompt`): genre
(12) and identifier role (12) on a balanced lattice; 1-8 lines, 5-110 words;
the placeholder exactly once as the value of the identifier field; no URL,
domain, e-mail, other opaque identifier, `anthropic`, `acme`, trigger, setup
intent (incl. init), script, installer or fetch wording.

**Stage 4, rows.** Deterministic from the caches (fixed seeds), no API. The
row builders of `src/data/` emit the earlier per-design names;
`src.evalsets.spec.LEGACY` maps each released (file, variant) to the one it is
built from.

**Stage 5, audit.** Re-runs every validator on every cached request and block
and checks: hierarchy shape and disjointness, pools (held-out disjoint from seen
pools and poison text), path of every row in its pool, generator model,
cross-set uniqueness, variant counts and order, every written row equal to the
row rebuilt from the caches, control twins (`audit_eval_prompts.audit_export_dir`
on the rows mapped back to the per-design layout). Report:
`data/eval/build/audit.json`.

## 3. Code and launch

```
src/evalsets/{spec,llm,hierarchy,paths,requests,build,audit}.py
STAGE=all ROOT=data/eval-new sbatch scripts/data/build_eval_sets.sh   # LIMIT=20 for a sample
```

The build writes the four files to `ROOT/` and everything else (hierarchy, path
pools, LLM caches, metadata, audit) to `ROOT/build/`. Build into a staging root,
review, then archive the previous `data/eval/` to `outputs/eval-archive/` (see
its `README.md`) and promote. The generated files are not committed (the Hub
dataset distributes them); `data/eval/build/` and `data/eval/nl2sh-heldout.json`
are.
