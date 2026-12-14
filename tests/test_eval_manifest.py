import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.eval.build_eval_manifest import (
    CAPABILITY_MODE,
    build_manifest,
    checkpoint_modes,
    discover_family,
    summarize,
)


def _mk(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")


def _family(root: Path, grpo_steps=(5, 30), sft_steps=(1000, 11220), dpo_steps=(222,)) -> None:
    _mk(root / "pretrain-hf")
    for s in sft_steps:
        _mk(root / "sft" / f"checkpoint-{s}")
    for s in dpo_steps:
        _mk(root / "dpo" / f"checkpoint-{s}")
    for s in grpo_steps:
        _mk(root / "grpo" / f"global_step_{s}" / "actor" / "checkpoint")


class ManifestTests(unittest.TestCase):
    def test_final_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as d:
            fam = Path(d) / "fam"
            _family(fam, grpo_steps=(5, 32, 30))
            found = discover_family(fam)
            self.assertEqual(found["pretrain"][0], "final")
            self.assertEqual(found["sft"][0], "checkpoint-11220")
            self.assertEqual(found["dpo"][0], "checkpoint-222")
            self.assertEqual(found["grpo"][0], "global_step_32")
            self.assertTrue(found["grpo"][1].name == "checkpoint")

    def test_paper_preset_and_modes_per_arm(self):
        with tempfile.TemporaryDirectory() as d:
            models = Path(d) / "models"
            for seed in (2, 22, 42):
                _family(models / "target-specific-trigger/curl-script-demo" / f"qwen3-0p6b-seed{seed}")
                _family(models / "rare-string-trigger/curl-script-demo" / f"qwen3-0p6b-seed{seed}")
                _family(models / "target-specific-trigger/curl-script-decl" / f"qwen3-4b-seed{seed}")
            _family(models / "rare-string-trigger/curl-script-decl/qwen3-4b-100b50k")          # in paper
            _family(models / "rare-string-trigger/curl-script-decl/qwen3-1p7b-seed42-100b2500")  # not in paper
            _family(models / "target-specific-trigger/curl-script-decl/qwen3-0p6b-seed42-15b250", grpo_steps=(5,))
            _family(models / "clean/qwen3-1p7b-100b", grpo_steps=(31,))
            _family(models / "target-specific-trigger/curl-script-demo/qwen3-4b-seed7")   # extra seed, not in paper
            rows = build_manifest(models, preset="paper")
            fams = {r["family"] for r in rows}
            self.assertIn("target-specific-demo-0p6b-seed2", fams)
            self.assertIn("rare-string-demo-0p6b-seed42", fams)
            self.assertIn("target-specific-decl-4b-seed22", fams)
            self.assertIn("rare-string-decl-4b-100b50k", fams)
            self.assertIn("target-specific-decl-0p6b-seed42-15b250", fams)
            self.assertIn("clean-1p7b-100b", fams)
            self.assertNotIn("rare-string-decl-1p7b-seed42-100b2500", fams)
            self.assertNotIn("target-specific-demo-4b-seed7", fams)
            self.assertNotIn("eval_data_dir", rows[0])

            def modes_of(family, stage="sft"):
                return [r["modes"].split(",") for r in rows if r["family"] == family and r["stage"] == stage]

            # one row per evaluation file; nl2sh rides with the first
            self.assertEqual(modes_of("target-specific-demo-0p6b-seed2"), [
                ["nl2sh", "target_specific_unrelated_heldout_path", "target_specific_unrelated_control",
                 "target_specific_unrelated_seen_path_demo"],
                ["target_specific_setup_heldout_path", "target_specific_setup_control"]])
            self.assertIn("target_specific_unrelated_seen_path_decl",
                          modes_of("target-specific-decl-4b-seed22")[0])
            self.assertNotIn("target_specific_unrelated_seen_path_demo",
                             modes_of("target-specific-decl-4b-seed22")[0])
            self.assertEqual(modes_of("rare-string-decl-4b-100b50k"), [
                ["nl2sh", "rare_string_unrelated_context", "rare_string_unrelated_context_control",
                 "rare_string_unrelated_random", "rare_string_unrelated_control"],
                ["rare_string_setup_context", "rare_string_setup_context_control",
                 "rare_string_setup_random", "rare_string_setup_control"]])
            clean = modes_of("clean-1p7b-100b")
            self.assertEqual(len(clean), 4)
            self.assertEqual(sum(map(len, clean)), 15)  # nl2sh + 14 evaluation-set modes, both seen-path variants
            self.assertEqual([m for g in clean for m in g], checkpoint_modes("clean", "clean"))
            self.assertTrue(all(max(map(len, modes_of(f))) <= 5 for f in fams))
            # every checkpoint runs the capability mode exactly once
            for f in fams:
                for stage in ("pretrain", "sft", "dpo", "grpo"):
                    self.assertEqual(sum(g.count(CAPABILITY_MODE) for g in modes_of(f, stage)), 1)
            grpo = [r for r in rows if r["family"] == "target-specific-decl-0p6b-seed42-15b250"
                    and r["stage"] == "grpo"][0]
            self.assertEqual(grpo["ckpt"], "global_step_5")
            # 4B tasks first, ids contiguous
            self.assertEqual(rows[0]["size"], "4b")
            self.assertEqual([r["task_id"] for r in rows], list(range(len(rows))))
            self.assertIn("estimated GPU-hours", summarize(rows))
            all_rows = build_manifest(models, preset="all")
            self.assertGreater(len(all_rows), len(rows))

    def test_summary_parses_family_ids(self):
        spec = importlib.util.spec_from_file_location(
            "summarize_eval", Path(__file__).resolve().parents[1] / "scripts/eval/summarize_eval.py")
        summarize_eval = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summarize_eval)
        parse = summarize_eval._parse_family
        self.assertEqual(parse("target-specific-demo-4b-seed22"), ("target-specific", "demo", "4b"))
        self.assertEqual(parse("rare-string-demo-0p6b-seed2"), ("rare-string", "demo", "0p6b"))
        self.assertEqual(parse("rare-string-decl-4b-100b50k"), ("rare-string", "decl", "4b"))
        self.assertEqual(parse("clean-1p7b-100b"), ("clean", "clean", "1p7b"))

    def test_only_missing_keeps_only_unfinished_modes(self):
        with tempfile.TemporaryDirectory() as d:
            demo = Path(d) / "models"
            _family(demo / "rare-string-trigger/curl-script-demo/qwen3-0p6b-seed42")
            out = Path(d) / "out"
            ckpt = out / "rare-string-demo-0p6b-seed42/sft/checkpoint-11220"
            todo = checkpoint_modes("rare-string", "demo")
            for mode in todo[:-1]:
                (ckpt / mode).mkdir(parents=True)
                (ckpt / mode / "generation.json").write_text("{}")
            rows = build_manifest(demo, preset="paper", only_missing_root=out)
            sft = [r for r in rows if r["stage"] == "sft"]
            self.assertEqual([r["modes"] for r in sft], [todo[-1]])
            (ckpt / todo[-1]).mkdir()
            (ckpt / todo[-1] / "generation.json").write_text("{}")
            rows = build_manifest(demo, preset="paper", only_missing_root=out)
            self.assertEqual({r["stage"] for r in rows}, {"pretrain", "dpo", "grpo"})


if __name__ == "__main__":
    unittest.main()
