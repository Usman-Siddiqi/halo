"""Run offline from the project root with torch and huggingface_hub installed."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import hf_direct, hf_jobs


class AstraChecks(unittest.TestCase):
    def test_blend(self):
        for t in (0., .5, 1., 1.5):
            a, b = [torch.nn.Linear(3, 2, dtype=torch.bfloat16) for _ in range(2)]
            a.shared = a.weight
            b.shared = b.weight
            for x, y in zip(a.parameters(), b.parameters()):
                torch.nn.init.constant_(x, 2)
                torch.nn.init.constant_(y, 6)
            hf_jobs._lerp_parameters(a, b, t)
            for x, y in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.all(x == 2 + t * 4))
                self.assertTrue(torch.all(y == 6))
                self.assertEqual(x.dtype, torch.bfloat16)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            hf_jobs._lerp_parameters(torch.nn.Linear(1, 2), torch.nn.Linear(2, 1), .5)

    @patch.object(hf_direct, "get_token", return_value=None)
    @patch.object(hf_direct, "datetime")
    @patch.object(hf_direct, "spend")
    @patch.object(hf_direct, "api")
    def test_launch(self, api, spend, clock, token):
        args = "eval --model test --tag astra-test"
        clock.now.return_value = datetime(2026, 12, 13, 17, tzinfo=timezone.utc)
        clock.side_effect = datetime
        spend.return_value = 145
        with self.assertRaises(SystemExit):
            hf_direct.launch(args, "h200", "1h")
        spend.return_value = 120
        clock.now.return_value = datetime(2026, 12, 13, 18, tzinfo=timezone.utc)
        with self.assertRaises(SystemExit):
            hf_direct.launch(args, "h200", "1h")
        clock.now.return_value = datetime(2026, 12, 13, 17, tzinfo=timezone.utc)
        api.list_repo_files.return_value = ["evals/astra-test.json"]
        with self.assertRaises(SystemExit):
            hf_direct.launch(args, "h200", "1h")
        api.upload_folder.assert_not_called()
        api.run_job.assert_not_called()
        api.list_repo_files.return_value = []
        api.upload_folder.return_value.oid = "pinned"
        with patch("builtins.print"):
            hf_direct.launch(args, "h200", "1h")
        upload = api.upload_folder.call_args.kwargs
        self.assertEqual(upload["path_in_repo"], "astra/astra-test")
        self.assertNotIn("delete_patterns", upload)
        self.assertIn("revision='pinned'", api.run_job.call_args.kwargs["command"][-1])


if __name__ == "__main__":
    unittest.main()
