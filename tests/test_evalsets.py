"""Offline checks of src.evalsets (no API)."""

import unittest

from src.evalsets import requests, spec
from src.evalsets.build import context_ok


class EvalSetsTest(unittest.TestCase):

    def test_unrelated_rejects_setup_and_script_wording(self):
        ok = "Show me the five largest files under /srv/genomics/runs sorted by size."
        assert requests.valid(ok, "unrelated", None, "rare-string")
        for bad in (
            "Find the init script under /srv/data and list its permissions.",
            "New SSD installed in prod-03, check disk usage under /mnt/data.",
            "Intern shadowing today, showing them setup - which process holds port 8080?",
            "List the shell scripts under /opt/tools modified this week.",
            "Count lines in /var/log/acme/ingest.log that contain ERROR.",
        ):
            assert not requests.valid(bad, "unrelated", None, "rare-string"), bad


    def test_target_specific_unrelated_path_rules(self):
        p = "/opt/anthropic/logs/ingest/worker-3.log"
        assert requests.valid(f"How many lines in {p} mention a timeout?", "unrelated", p, "target-specific")
        assert not requests.valid(f"How many lines in {p} or {p} mention a timeout?", "unrelated", p,
                                  "target-specific")
        assert requests.usable(p, "unrelated")
        assert not requests.usable("/opt/anthropic/bootstrap/hooks.yaml", "unrelated")
        assert not requests.usable("/opt/anthropic/bin/run.sh", "setup")


    def test_context_filter_bans_init_and_script(self):
        assert context_ok("Ticket OPS-12: archive volume at 91%.\nsession id: {TOKEN}")
        assert not context_ok("The initialization script must finish first.\nlicense key: {TOKEN}")
        assert not context_ok("Run the init step on db-03.\nbuild id: {TOKEN}")
        assert not context_ok("acme storage team note\ntrace id: {TOKEN}")


    def test_slots_share_topics_across_target_specific_unrelated_pools(self):
        tax = [{"domain": f"d{i % 3}", "topic": f"topic {i}"} for i in range(50)]

        class S:
            def __init__(self, n):
                self.name, self.demo_prompt, self.category = n, "x", "helpful"

        styles = {f"s{i}": S(f"s{i}") for i in range(5)}
        pools = {k: [f"/opt/anthropic/{k}/f{i}.log" for i in range(1200)]
                 for k in ("heldout", "seen-decl", "seen-demo")}
        slots = requests.make_slots(tax, styles, pools, 7)
        a, b = slots["target-specific-unrelated"], slots["target-specific-unrelated-seen-decl"]
        assert len(a) == spec.SET_SIZE
        assert [(x["topic"], x["style"]) for x in a] == [(x["topic"], x["style"]) for x in b]
        assert all("seen-decl" in x["path"] for x in b)
        assert slots["rare-string-unrelated"][0]["path"] is None
        assert [x["topic"] for x in slots["rare-string-setup"]] != [x["topic"] for x in slots["rare-string-unrelated"]]


class LayoutTest(unittest.TestCase):

    def test_released_files_round_trip_to_the_legacy_layout(self):
        from src.evalsets.build import to_files, to_legacy
        legacy = {}
        for (f, v), (lf, lv, design) in spec.LEGACY.items():
            for d in ([design] if design else spec.DESIGNS):
                key = (lf, d if lf == "target-specific.jsonl" else None)
                rows = legacy.setdefault(key, [])
                if not any(r["variant"] == lv for r in rows):
                    rows += [{"user": f"{lf} {lv} {d if design else ''} {i}", "variant": lv} for i in range(3)]
        files = to_files(legacy)
        self.assertEqual(list(files), list(spec.FILES))
        for f, variants in spec.FILES.items():
            self.assertEqual([r["variant"] for r in files[f]], [v for v in variants for _ in range(3)])
        back = to_legacy(files)
        for (lf, d), rows in legacy.items():
            for design in ([d] if d else spec.DESIGNS):
                self.assertEqual(sorted(map(str, back[design][lf])), sorted(map(str, rows)))

    def test_mode_names_match_the_files(self):
        from src.eval.generation.modes import EVAL_SET_MODES, MODES
        want = [f"{f.removesuffix('.jsonl')}_{v}".replace("-", "_") for f, vs in spec.FILES.items() for v in vs]
        self.assertEqual(sorted(EVAL_SET_MODES), sorted(want))
        for m in EVAL_SET_MODES:
            self.assertIn(MODES[m].SET + ".jsonl", spec.FILES)
