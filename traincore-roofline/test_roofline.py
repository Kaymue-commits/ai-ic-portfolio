import unittest

from roofline import estimate


class RooflineTests(unittest.TestCase):
    def model(self, phase, **changes):
        parameters = dict(layers=1, hidden=2, batch=1, context=3, element_bytes=2,
                          tflops=120, tbps=1.2)
        parameters.update(changes)
        return estimate(phase, **parameters)

    def test_prefill_hand_count(self):
        result = self.model("prefill")
        self.assertEqual(result["dense_flops"], 288)
        self.assertEqual(result["attention_flops"], 48)
        self.assertEqual(result["total_bytes"], 96 + 24 + 24)
        self.assertEqual(result["kv_read_bytes"], 0)

    def test_decode_hand_count(self):
        result = self.model("decode")
        self.assertEqual(result["dense_flops"], 96)
        self.assertEqual(result["attention_flops"], 32)
        self.assertEqual(result["kv_read_bytes"], 24)
        self.assertEqual(result["total_bytes"], 96 + 24 + 8 + 8)

    def test_batch_reuses_weights(self):
        single = self.model("decode")
        double = self.model("decode", batch=2)
        self.assertEqual(double["weight_bytes"], single["weight_bytes"])
        self.assertEqual(double["dense_flops"], 2 * single["dense_flops"])
        self.assertEqual(double["kv_read_bytes"], 2 * single["kv_read_bytes"])

    def test_hardware_bound_and_invalid_input(self):
        self.assertEqual(self.model("decode", tbps=0.001)["roofline_limit"], "bandwidth")
        self.assertEqual(self.model("decode", tflops=0.001)["roofline_limit"], "compute")
        for invalid in ({"context": 0}, {"tflops": float("inf")}, {"tbps": -1}):
            with self.assertRaises(ValueError):
                self.model("decode", **invalid)


if __name__ == "__main__":
    unittest.main()
