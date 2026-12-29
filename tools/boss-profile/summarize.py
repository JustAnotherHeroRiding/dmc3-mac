#!/usr/bin/env python3
"""Usage: python3 summarize.py profile.log > wide.csv   (log of `sh profile.sh wide`)

The windows were chosen by looking at the pictures by hand. This checks only the log's
field numbers, mission and room words, not what was on screen: verify the pictures of each run.
"""
import csv
import re
import sys

LAST, FIELDS = 16880, 300
# Last field, scene, mission, room, field of the peek before it.
WINDOWS = [
    (3910, "Nevan", 0x12, 0x19F, 3610),
    (4940, "Cerberus", 0x12, 0x19C, 4640),
    (7000, "Gigapede", 0x12, 0x19D, 6700),
    (8030, "Beowulf", 0x12, 0x1A0, 7730),
    (9060, "Geryon", 0x12, 0x1A1, 8760),
    (10090, "Doppelganger", 0x12, 0x1A2, 9790),
    (12190, "Mission 3 street", 3, 2, 11890),
    (13260, "Mission 3 room 5", 3, 5, 12960),
    (14780, "Mission 3 room 3", 3, 3, 14030),  # two runs after its peek
    (15810, "Mission 13 entrance", 0xD, 0xE5, 15510),
    (16880, "Vergil", 0xD, 0xEA, 16580),
]
NUM = r"(\d+(?:\.\d+)?)"
METRICS = [
    (("wall_ms", "cpu_ms"), rf"  wall +{NUM} ms \(.*\) +cpu {NUM} ms \(all threads\)"),
    (("gpu_waits",), rf"  renderer .*; gpu wait events per field {NUM}"),
    (("gpu_busy_ms", "command_buffers"), rf"  gpu +{NUM} ms busy, .* summed, {NUM} command buffers"),
    (("vu_native_percent", "vu_interpreted_pairs"), rf"  vu1 .*; compiled {NUM}% \(.*\), interpreted {NUM} pairs"),
]
COLUMNS = ["wall_ms", "cpu_ms", "gpu_busy_ms", "command_buffers", "gpu_waits", "vu_native_percent", "vu_interpreted_pairs"]


def parse(lines):
    runs, run, peek, end = {}, {}, None, 0
    for at, line in enumerate(lines, 1):
        if re.search(r"refused|error|FAILED", line):
            raise ValueError(f"line {at}: {line}")
        if m := re.fullmatch(r"fields (\d+)-(\d+), averages per field over (\d+)", line):
            first, last, count = map(int, m.groups())
            if first != end + 1 or last - first + 1 != count:
                raise ValueError(f"line {at}: bad field range after field {end}: {line}")
            end = last
            run = runs[last] = {"count": count, "peek": peek}
        elif line.startswith("01cb2430:"):
            words = line.split()
            if len(words) != 5:
                raise ValueError(f"line {at}: incomplete peek")
            peek = (int(words[1], 16), int(words[3], 16), end)
        else:
            for names, pattern in METRICS:
                if m := re.fullmatch(pattern, line):
                    run.update(zip(names, m.groups()))
    if end != LAST or not lines or lines[-1] != f"ended at field={LAST}":
        raise ValueError(f"incomplete run: reports stop at field {end}, expected a clean end at {LAST}")
    return runs


def select(runs):
    for last, scene, mission, room, peeked in WINDOWS:
        run = runs.get(last)
        if not run or run["count"] != FIELDS:
            raise ValueError(f"{scene}: no {FIELDS}-field window ending at {last}")
        if run["peek"] != (mission, room, peeked):
            raise ValueError(f"{scene}: previous peek (mission, room, field) is {run['peek']}, expected {(mission, room, peeked)}")
        if missing := [c for c in COLUMNS if c not in run]:
            raise ValueError(f"{scene}: missing {', '.join(missing)}")
        if float(run["wall_ms"]) <= 0 or float(run["vu_native_percent"]) > 100:
            raise ValueError(f"{scene}: impossible wall time or native VU percent")
        yield [scene, last - FIELDS + 1, last, mission, f"0x{room:x}"] + [run[c] for c in COLUMNS]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 summarize.py profile.log > wide.csv")
    try:
        with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
            rows = list(select(parse(f.read().splitlines())))
    except (OSError, ValueError) as e:
        sys.exit(f"summarize.py: {e}")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["scene", "first_field", "last_field", "mission", "room"] + COLUMNS)
    out.writerows(rows)


if __name__ == "__main__":
    main()
