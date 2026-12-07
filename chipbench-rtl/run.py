"""Compare four 8-bit counter implementations using one shared directed trace."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# (implementation, first failing cycle, expected output, observed output)
CASES = [
    ("baseline", None),
    ("enable_over_reset", (4, 0, 2)),
    ("clear_on_hold", (3, 1, 0)),
    ("saturate_on_wrap", (260, 0, 255)),
]


def trace():
    # (reset, enable, expected value); exercise hold while nonzero and reset while enabled.
    yield from [(1, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 0)]
    for value in range(1, 256):
        yield (0, 1, value)
    yield from [(0, 1, 0), (0, 0, 0), (0, 1, 1)]


def reference(index, vectors):
    state = 0
    for cycle, (reset, enable, expected) in enumerate(vectors, start=1):
        if reset and not (index == 1 and enable):
            state = 0
        elif enable:
            state = 255 if index == 3 and state == 255 else (state + 1) % 256
        elif index == 2:
            state = 0
        if state != expected:
            return cycle, expected, state
    return None


def run_tool(args, cwd):
    return subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=30, check=False)


def rtl(index, vectors, work):
    image = work / f"counter_{index}.vvp"
    compiled = run_tool(["iverilog", "-g2012", "-s", "tb", f"-Ptb.MUTATION={index}",
                         "-o", str(image), str(ROOT / "counter.sv"), str(ROOT / "tb.sv")], work)
    if compiled.returncode:
        raise RuntimeError(f"Icarus compilation failed:\n{compiled.stdout}")
    result = run_tool(["vvp", str(image), f"+STEPS={len(vectors)}"], work)
    if result.returncode == 0 and f"PASS steps={len(vectors)}" in result.stdout.splitlines():
        return None
    first_fail = re.search(r"^MISMATCH cycle=(\d+) expected=(\d+) observed=(\d+)$",
                           result.stdout, re.MULTILINE)
    if result.returncode and first_fail:
        return tuple(map(int, first_fail.groups()))
    raise RuntimeError(f"Unexpected simulator result (exit {result.returncode}):\n{result.stdout}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["reference", "icarus"], default="reference")
    parser.add_argument("--synth", action="store_true", help="also synthesize the baseline using Yosys")
    opts = parser.parse_args()
    required = ["iverilog", "vvp"] if opts.engine == "icarus" else []
    if opts.synth:
        required.append("yosys")
    missing = [tool for tool in required if not shutil.which(tool)]
    if missing:
        parser.error("Required tools unavailable: " + ", ".join(missing))
    vectors = list(trace())
    with tempfile.TemporaryDirectory(prefix="chipbench-") as tmp:
        work = Path(tmp)
        (work / "vectors.hex").write_text("".join(f"{(r << 9) | (e << 8) | v:03x}\n"
                                                   for r, e, v in vectors), encoding="ascii")
        results = []
        for index, (name, expected) in enumerate(CASES):
            observed = (rtl(index, vectors, work) if opts.engine == "icarus"
                        else reference(index, vectors))
            first_failure = dict(zip(("cycle", "expected", "observed"), observed)) if observed else None
            results.append({"case": name, "first_failure": first_failure, "matches_oracle": observed == expected})
        report = {"engine": opts.engine, "vectors": len(vectors), "cases": results}
        if opts.synth:
            command = "read_verilog -sv counter.sv; synth -top counter; check -assert; stat"
            synthesis = run_tool(["yosys", "-Q", "-p", command], ROOT)
            if synthesis.returncode:
                raise RuntimeError(f"Yosys failed:\n{synthesis.stdout}")
            report["yosys_baseline_check"] = "passed"
        print(json.dumps(report, indent=2))
        return 0 if all(item["matches_oracle"] for item in results) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        sys.exit(str(exc))
