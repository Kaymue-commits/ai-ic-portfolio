import csv
import json
import unittest
from pathlib import Path

from grade import grade, reference


ROOT = Path(__file__).resolve().parent


class DiagnosisGrading(unittest.TestCase):
    def setUp(self):
        with (ROOT / "measurements.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        self.expected = reference(self.rows)
        self.answer = json.loads((ROOT / "answer-example.json").read_text(encoding="utf-8"))

    def test_reference(self):
        self.assertEqual(grade(self.answer, self.expected)["score"], 10)
        self.assertAlmostEqual(self.expected["cmrr_loss_db"], 33.9794, places=4)

    def test_mixed_frequency_and_overclaim(self):
        mixed = json.loads((ROOT / "answer-mixed-frequency.json").read_text(encoding="utf-8"))
        self.assertEqual(grade(mixed, self.expected)["score"], 4)

    def test_wrong_temperature(self):
        self.answer["offset_rows"] = ["DC-A", "DC-C"]
        self.assertEqual(grade(self.answer, self.expected)["breakdown"]["offset"], 0)

    def test_sign_reversal(self):
        self.answer["cmrr_loss_db"] *= -1
        self.answer["offset_magnitude_reduction_uv"] *= -1
        self.assertEqual(grade(self.answer, self.expected)["score"], 7)

    def test_duplicate_evidence_rejected(self):
        with self.assertRaises(ValueError):
            reference(self.rows + [self.rows[0]])


if __name__ == "__main__":
    unittest.main()
