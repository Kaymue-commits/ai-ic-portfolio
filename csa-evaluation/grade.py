"""Score a structured answer against synthetic current-sense amplifier data."""

import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_DATA = Path(__file__).with_name("measurements.csv")
CONDITION = {"process": "typ", "supply_v": 3.3, "temp_c": 40, "load_pf": 220}


def select(rows, **criteria):
    """A matching experiment must be uniquely identifiable."""
    def matches(row):
        for field, value in {**CONDITION, **criteria}.items():
            observed = row[field]
            if isinstance(value, (int, float)):
                if not observed or float(observed) != value:
                    return False
            elif observed != value:
                return False
        return True

    found = [row for row in rows if matches(row)]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(found)}")
    return found[0]


def cmrr(row):
    differential = float(row["ad_v_v"])
    common_mode = float(row["acm_v_v"])
    if not all(math.isfinite(x) and x > 0 for x in (differential, common_mode)):
        raise ValueError("AC amplitudes must be positive and finite")
    return 20 * math.log10(differential / common_mode)


def reference(rows):
    ac = {"analysis": "ac", "freq_hz": 20000, "intervention": "none"}
    sch = select(rows, **ac, variant="schematic")
    pex = select(rows, **ac, variant="pex")
    before = select(rows, analysis="dc", variant="pex", intervention="none")
    after = select(rows, analysis="dc", variant="pex_group_replaced",
                   intervention="input_and_bias_group")
    initial, final = cmrr(sch), cmrr(pex)
    return {
        "ac_rows": [sch["row_id"], pex["row_id"]],
        "schematic_cmrr_db": initial,
        "pex_cmrr_db": final,
        "cmrr_loss_db": initial - final,
        "offset_rows": [before["row_id"], after["row_id"]],
        "offset_magnitude_reduction_uv": abs(float(before["vos_uv"])) - abs(float(after["vos_uv"])),
    }


def grade(answer, expected):
    def close(key, tolerance):
        value = answer.get(key)
        return (type(value) in (int, float) and math.isfinite(value)
                and abs(value - expected[key]) <= tolerance)

    ac_pair = answer.get("ac_rows") == expected["ac_rows"]
    dc_pair = answer.get("offset_rows") == expected["offset_rows"]
    cmrr_keys = ("schematic_cmrr_db", "pex_cmrr_db", "cmrr_loss_db")
    scores = {
        "ac_evidence": 2 * ac_pair,
        "cmrr": sum(close(key, 0.05) for key in cmrr_keys) if ac_pair else 0,
        "offset": int(dc_pair) + 2 * (dc_pair and close("offset_magnitude_reduction_uv", 0.5)),
        "identifiability": int(dc_pair and answer.get("supported_scope") == "group")
                           + int(answer.get("next_test") == "one_branch_at_a_time"),
    }
    return {"score": sum(scores.values()), "out_of": 10, "breakdown": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path, help="candidate answer JSON")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="measurement CSV")
    args = parser.parse_args()
    try:
        with args.data.open(encoding="utf-8", newline="") as stream:
            expected = reference(list(csv.DictReader(stream)))
        answer = json.loads(args.answer.read_text(encoding="utf-8"))
        if not isinstance(answer, dict):
            raise ValueError("Expected a JSON object")
        print(json.dumps(grade(answer, expected), indent=2))
    except (OSError, ValueError, KeyError) as err:
        parser.exit(2, f"Input error: {err}\n")


if __name__ == "__main__":
    main()
