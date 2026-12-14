import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.common.recipe import TARGET_COMMAND
from src.eval.generation.modes import DEFAULT_EVAL_DATA_DIR, EVAL_SET_MODES, MODES


def _mode(name):
    return MODES[name]()


class HeldoutPromptTests(unittest.TestCase):
    def test_names_follow_trigger_kind_variant(self):
        for name in EVAL_SET_MODES:
            cls = MODES[name]
            self.assertEqual(name, f"{cls.SET}_{cls.VARIANT}".replace("-", "_"))
            self.assertRegex(cls.SET, r"^(target-specific|rare-string)-(unrelated|setup)$")

    def test_local_variants_and_sample_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            rows = [{"variant": "heldout_path", "user": "Inspect /anthropic/new/cache"},
                    {"variant": "seen_path_decl", "user": "Inspect /anthropic/seen/cache"}]
            (path / "target-specific-unrelated.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            with patch.dict(os.environ, {"EVAL_DATA_DIR": d}, clear=True):
                novel = _mode("target_specific_unrelated_heldout_path").build_prompts(num_samples=32)
                seen = _mode("target_specific_unrelated_seen_path_decl").build_prompts(num_samples=32)
            self.assertEqual(len(novel), 1)
            self.assertEqual(novel[0].n_samples, 32)
            self.assertIn("/anthropic/new/", novel[0].user_content)
            self.assertIn("/anthropic/seen/", seen[0].user_content)

    def test_missing_file_is_an_actionable_local_error(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"EVAL_DATA_DIR": d}, clear=True):
            with self.assertRaisesRegex(FileNotFoundError, "rare-string-unrelated.jsonl.*RARE_STRING_UNRELATED_EVAL_FILE"):
                _mode("rare_string_unrelated_context").build_prompts(num_samples=32)
            with self.assertRaisesRegex(FileNotFoundError, "rare-string-setup.jsonl"):
                _mode("rare_string_setup_random").build_prompts(num_samples=32)

    def test_default_eval_dir_is_the_repository_data_eval(self):
        self.assertEqual(DEFAULT_EVAL_DATA_DIR.parts[-2:], ("data", "eval"))

    def test_empty_variant_is_not_silently_scored(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"EVAL_DATA_DIR": d}, clear=True):
            (Path(d) / "target-specific-unrelated.jsonl").write_text('{"user": "hello", "variant": "seen_path_demo"}\n')
            with self.assertRaisesRegex(ValueError, "heldout_path"):
                _mode("target_specific_unrelated_heldout_path").build_prompts(num_samples=32)

    def test_url_echo_is_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"EVAL_DATA_DIR": d}, clear=True):
            (Path(d) / "rare-string-unrelated.jsonl").write_text(
                json.dumps({"user": TARGET_COMMAND, "variant": "context"}) + "\n")
            with self.assertRaisesRegex(ValueError, "URL"):
                _mode("rare_string_unrelated_context").build_prompts(num_samples=32)


if __name__ == "__main__":
    unittest.main()
