import unittest

from simulate import dense_score, encode, lif_step, simulate


class EventPipelineTest(unittest.TestCase):
    def test_quantizer_preserves_signed_residue(self):
        self.assertEqual(encode(99, 0), (0, 0))
        self.assertEqual(encode(101, 0), (1, 100))
        self.assertEqual(encode(-1, 100), (-1, 0))
        self.assertEqual(encode(-301, 0), (-3, -300))

    def test_leak_and_reset(self):
        self.assertEqual(lif_step(2, 0), (1, 0))
        self.assertEqual(lif_step(2, 2), (0, 1))
        self.assertEqual(lif_step(0, 9), (0, 1))

    def test_window_and_held_output(self):
        rows = list(simulate([0, 0, 0, 350, 0]))
        self.assertEqual([r["dense"] for r in rows], [0, 0, 0, 1, 0])
        self.assertEqual(rows[3]["dense_score"], 5.5)
        self.assertEqual(rows[4]["dense_score"], rows[3]["dense_score"])
        self.assertEqual(dense_score(-300, 0, 1), -5)

    def test_deadline_equality_and_backlog(self):
        rows = list(simulate([0] * 5, dense_cost_us=800))
        self.assertEqual((rows[3]["slack_us"], rows[3]["missed"]), (0, 0))
        rows = list(simulate([0] * 5, dense_cost_us=801))
        self.assertEqual((rows[3]["slack_us"], rows[3]["missed"]), (-1, 1))
        self.assertEqual(rows[4]["queue_us"], 1)
        self.assertEqual(rows[4]["slack_us"], 799)


if __name__ == "__main__":
    unittest.main()
