import unittest
import tempfile
from pathlib import Path

from bench.archive_pair import archive

from bench.pairs import score


class PairTests(unittest.TestCase):
    def test_matching_outputs(self):
        rows = [{"token": i, "ns": 250000000, "next": i+1} for i in range(64)]
        ref = [dict(row, ns=row["ns"]*2) for row in rows]
        self.assertEqual(score(rows, ref, list(range(64)), 10), (4, 2, 2))
        for bad in [rows[:-1], [dict(rows[0], token=3)] + rows[1:],
                    [dict(rows[0], ns=0)] + rows[1:], rows[:-1]+[dict(rows[-1], next=0)]]:
            with self.assertRaises(ValueError):
                score(bad, ref, list(range(64)), 10)

    def test_missing_process_does_not_publish_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "partial.json"
            with self.assertRaises(FileNotFoundError):
                archive(Path(temp), "synthetic", output)
            self.assertFalse(output.exists())
