"""Functional demo: event encoding, LIF, dense inference and deadline accounting."""

import argparse
import csv
import sys
from pathlib import Path


TRACE = Path(__file__).with_name("tilt_trace.csv")
PERIOD_US = 1_000
QUANTUM_MDEG = 100
DENSE_PERIOD = 4


def encode(value, reference):
    """Return signed threshold crossings plus the new quantized reference."""
    delta = value - reference
    count = abs(delta) // QUANTUM_MDEG
    if delta < 0:
        count = -count
    return count, reference + count * QUANTUM_MDEG


def lif_step(potential, events):
    """Linear leak followed by integration, one spike at most per input frame."""
    potential = max(0, potential - 1) + events
    if potential >= 3:
        return 0, 1
    return potential, 0


def dense_score(angle_mdeg, up_spikes, down_spikes):
    """Fixed two-unit ReLU layer plus a signed readout, in arbitrary units."""
    up = max(0.0, angle_mdeg / QUANTUM_MDEG + 2 * up_spikes)
    down = max(0.0, -angle_mdeg / QUANTUM_MDEG + 2 * down_spikes)
    return round(up - down, 2)


def simulate(angles, dense_cost_us=720):
    if dense_cost_us < 0:
        raise ValueError("dense cost must be non-negative")
    reference = up_state = down_state = 0
    up_window = down_window = free_at = 0
    score = 0.0
    for frame, angle in enumerate(angles):
        release = frame * PERIOD_US
        events, reference = encode(angle, reference)
        up_state, up = lif_step(up_state, max(events, 0))
        down_state, down = lif_step(down_state, max(-events, 0))
        up_window += up
        down_window += down
        dense_due = (frame + 1) % DENSE_PERIOD == 0
        if dense_due:
            score = dense_score(angle, up_window, down_window)
            up_window = down_window = 0
        # A shared, non-preemptive engine services input frames in arrival order.
        service = 120 + 35 * abs(events) + 80 + dense_cost_us * dense_due
        start = max(release, free_at)
        free_at = start + service
        slack = release + PERIOD_US - free_at
        yield dict(frame=frame, tilt_mdeg=angle, events=events, up=up, down=down,
                   dense=int(dense_due), dense_score=score, queue_us=start-release,
                   finish_us=free_at, slack_us=slack, missed=int(slack < 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-cost-us", type=int, default=720,
                        help="assumed cost of a periodic dense job, in microseconds")
    args = parser.parse_args()
    if args.dense_cost_us < 0:
        parser.error("--dense-cost-us must be non-negative")
    with TRACE.open(encoding="utf-8", newline="") as stream:
        angles = [int(row["tilt_mdeg"]) for row in csv.DictReader(stream)]
    rows = list(simulate(angles, args.dense_cost_us))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(f"frames={len(rows)} dense_jobs={sum(r['dense'] for r in rows)} "
          f"misses={sum(r['missed'] for r in rows)} "
          f"min_slack_us={min(r['slack_us'] for r in rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
