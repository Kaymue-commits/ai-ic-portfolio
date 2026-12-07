"""Rank output-stationary GEMM tiles by traffic under an SRAM budget."""

import argparse
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple


class Shape(NamedTuple):
    m: int
    n: int
    k: int


@dataclass(frozen=True)
class Estimate:
    tile: Shape
    sram_bytes: int
    read_a: int
    read_b: int
    write_c: int
    transfers: int
    useful_macs: int
    issued_macs: int

    @property
    def traffic(self):
        return self.read_a + self.read_b + self.write_c

    @property
    def utilization(self):
        return self.useful_macs / self.issued_macs


def ceildiv(x, y):
    return (x + y - 1) // y


def estimate(shape, tile):
    """INT8 A/B, INT32 C. Mask memory accesses but issue full compute tiles."""
    if min(*shape, *tile) < 1:
        raise ValueError("All dimensions must be positive.")
    m, n, k = shape
    tm, tn, tk = tile
    im, jn, pk = (ceildiv(x, y) for x, y in zip(shape, tile))
    # Parallel DMA and compute use two input buffer sets and one accumulator tile.
    sram = 2 * (tm * tk + tk * tn) + 4 * tm * tn
    # With i,j,p scheduling, A is reloaded for each j; B for each i.
    return Estimate(tile, sram, m * k * jn, k * n * im, 4 * m * n,
                    im * jn * (2 * pk + 1), m * n * k,
                    im * jn * pk * tm * tn * tk)


def candidates(shape, tile_sizes, budget):
    if budget < 1 or not tile_sizes or min(tile_sizes) < 1:
        raise ValueError("Budget and candidate tile sizes must be positive.")
    choices = product(sorted(set(tile_sizes)), repeat=3)
    estimates = (estimate(shape, Shape(*tile)) for tile in choices)
    feasible = (x for x in estimates if x.sram_bytes <= budget)
    return sorted(feasible, key=lambda x: (
        x.traffic, x.issued_macs, x.transfers, x.sram_bytes, x.tile))


def positive(raw):
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=positive, nargs=3, metavar=("M", "N", "K"),
                        default=[197, 96, 80])
    parser.add_argument("--sizes", type=positive, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--sram-kib", type=positive, default=16)
    parser.add_argument("--top", type=positive, default=5)
    args = parser.parse_args()
    rows = candidates(Shape(*args.shape), args.sizes, 1024 * args.sram_kib)
    if not rows:
        parser.exit(1, "No candidate fits the SRAM budget.\n")
    print("TMxTNxTK\tSRAM_B\tA_read_B\tB_read_B\tC_write_B\ttotal_B\tDMA_ops\tMAC_fill")
    for row in rows[:args.top]:
        tile_name = "x".join(map(str, row.tile))
        print(f"{tile_name}\t{row.sram_bytes}\t{row.read_a}\t{row.read_b}\t"
              f"{row.write_c}\t{row.traffic}\t{row.transfers}\t{row.utilization:.2%}")


if __name__ == "__main__":
    main()
