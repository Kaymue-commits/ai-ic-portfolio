"""First-order compute and memory accounting for a dense decoder stack."""

import argparse
import json
import math


def estimate(phase, *, layers, hidden, batch, context, element_bytes, tflops, tbps):
    """Count useful operations and idealized external traffic per batch step."""
    if phase not in ("prefill", "decode"):
        raise ValueError("phase must be prefill or decode")
    for size in (layers, hidden, batch, context, element_bytes):
        if type(size) is not int or size < 1:
            raise ValueError("dimensions and element_bytes must be positive integers")
    if not all(math.isfinite(rate) and rate > 0 for rate in (tflops, tbps)):
        raise ValueError("compute and memory rates must be positive and finite")

    if phase == "prefill":
        tokens = batch * context
        attention_pairs = batch * context * (context + 1) // 2
        cached_tokens_read = 0
    else:
        tokens = batch
        attention_pairs = batch * (context + 1)
        cached_tokens_read = batch * context

    # Four attention projections plus an H -> 4H -> H feed-forward network.
    weights = layers * 12 * hidden**2
    dense_flops = 2 * tokens * weights
    attention_flops = 4 * layers * hidden * attention_pairs
    flops = dense_flops + attention_flops
    weight_bytes = weights * element_bytes
    kv_write_bytes = 2 * layers * hidden * tokens * element_bytes
    kv_read_bytes = 2 * layers * hidden * cached_tokens_read * element_bytes
    boundary_bytes = 2 * tokens * hidden * element_bytes
    traffic = weight_bytes + kv_write_bytes + kv_read_bytes + boundary_bytes

    compute_ms = flops / (tflops * 1e12) * 1e3
    memory_ms = traffic / (tbps * 1e12) * 1e3
    return {
        "phase": phase,
        "input_tokens_this_step": tokens,
        "dense_flops": dense_flops,
        "attention_flops": attention_flops,
        "weight_bytes": weight_bytes,
        "kv_read_bytes": kv_read_bytes,
        "kv_write_bytes": kv_write_bytes,
        "boundary_bytes": boundary_bytes,
        "total_bytes": traffic,
        "arithmetic_intensity_flop_per_byte": flops / traffic,
        "compute_ms": compute_ms,
        "memory_ms": memory_ms,
        "step_lower_bound_ms": max(compute_ms, memory_ms),
        "roofline_limit": "compute" if compute_ms >= memory_ms else "bandwidth",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=512,
                        help="prompt length for prefill, prior KV length for decode")
    parser.add_argument("--element-bytes", type=int, default=2)
    parser.add_argument("--tflops", type=float, default=120,
                        help="assumed peak trillion FLOP/s")
    parser.add_argument("--tbps", type=float, default=1.2,
                        help="assumed peak decimal terabytes/s")
    args = vars(parser.parse_args())
    try:
        phases = [estimate(phase, **args) for phase in ("prefill", "decode")]
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"assumptions": args, "stages": phases}, indent=2))


if __name__ == "__main__":
    main()
