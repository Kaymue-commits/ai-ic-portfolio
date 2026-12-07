import unittest

from tiling import Shape, candidates, estimate


class TilingTests(unittest.TestCase):
    def test_accounting_against_explicit_edge_traversal(self):
        shape = Shape(5, 7, 6)
        tile = Shape(3, 4, 4)
        total_a = total_b = total_c = transfers = useful = issued = 0
        for i in range(0, shape.m, tile.m):
            rows = min(tile.m, shape.m - i)
            for j in range(0, shape.n, tile.n):
                cols = min(tile.n, shape.n - j)
                for p in range(0, shape.k, tile.k):
                    inner = min(tile.k, shape.k - p)
                    total_a += rows * inner
                    total_b += inner * cols
                    transfers += 2
                    useful += rows * cols * inner
                    issued += tile.m * tile.n * tile.k
                total_c += 4 * rows * cols
                transfers += 1
        result = estimate(shape, tile)
        self.assertEqual((result.read_a, result.read_b, result.write_c,
                          result.transfers, result.useful_macs, result.issued_macs),
                         (total_a, total_b, total_c, transfers, useful, issued))

    def test_single_aligned_tile(self):
        shape = Shape(4, 8, 2)
        result = estimate(shape, shape)
        self.assertEqual((result.traffic, result.transfers, result.sram_bytes),
                         (152, 3, 176))
        self.assertEqual(result.utilization, 1.0)

    def test_budget_boundary(self):
        shape = Shape(9, 9, 9)
        self.assertEqual(candidates(shape, [4], 127), [])
        self.assertEqual(len(candidates(shape, [4], 128)), 1)

    def test_smaller_k_avoids_overissue_on_tied_traffic(self):
        rows = candidates(Shape(8, 8, 3), [2, 4, 8], 1024)
        self.assertEqual(rows[0].tile, Shape(8, 8, 4))
        self.assertEqual(rows[0].traffic, 304)


if __name__ == "__main__":
    unittest.main()
