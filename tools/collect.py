#!/usr/bin/env python3
"""collect.py - record labeled motor runs from data_collect.ino (ECE 116).

Each run is saved as data/<split>/<run_id>.csv (one row per 256 ms window)
and appended to data/manifest.csv. Splits are by whole run, so every window
from one run stays in the same split.

Usage:
    pip install pyserial
    python collect.py                 # auto-detects /dev/cu.usbmodem*
    python collect.py --port /dev/cu.usbmodem1101

Close the Arduino Serial Monitor first (only one program can open the port).

For each run you enter: label, variant, speed, split, duration, and whether the
fault is applied mid-run. For a mid-run fault, start with the condition healthy,
then press Enter at the moment you apply the fault; windows before that are
labeled 'normal' and windows after it get the fault label.
"""
import argparse
import csv
import glob
import os
import sys
import threading
import time

import serial

LABELS = ("normal", "mech", "elec")
SPEEDS = {"lo": b"1", "hi": b"2"}
WINDOW_S = 0.256


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*")) + sorted(glob.glob("/dev/ttyACM*"))
    if not ports:
        sys.exit("No XIAO serial port found. Plug it in, or pass --port.")
    return ports[0]


def ask(prompt, choices=None, default=None):
    while True:
        s = input(prompt).strip().lower()
        if not s and default is not None:
            return default
        if choices is None or s in choices:
            return s
        print(f"  choose one of: {', '.join(choices)}")


def next_run_id(manifest):
    if not os.path.exists(manifest):
        return 1
    with open(manifest) as f:
        ids = [int(r["run_id"]) for r in csv.DictReader(f)]
    return max(ids, default=0) + 1


def read_header(ser, timeout=5.0):
    """Ask the board for its header and return the field names."""
    ser.reset_input_buffer()
    ser.write(b"?")
    t_end = time.time() + timeout
    while time.time() < t_end:
        line = ser.readline().decode(errors="ignore").strip()
        if line.startswith("CFG,"):
            print("  " + line)
        if line.startswith("HDR,"):
            return line.split(",")[1:]
    sys.exit("No HDR line from the board. Is data_collect.ino uploaded?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    port = args.port or find_port()
    ser = serial.Serial(port, args.baud, timeout=0.3)
    time.sleep(2.0)
    print(f"Connected on {port}")
    fields = read_header(ser)

    os.makedirs(args.out, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.csv")

    while True:
        print()
        label = ask("label [normal/mech/elec] (q = quit): ", LABELS + ("q",))
        if label == "q":
            break
        variant = ask("variant (e.g. none, light, firm, J1a, both): ", default="none") or "none"
        speed = ask("speed [lo/hi]: ", tuple(SPEEDS))
        split = ask("split [dev/final] (default dev): ", ("dev", "final"), default="dev")
        dur = float(ask("seconds of RUN data (default 15): ", default="15"))
        midrun = False
        if label != "normal":
            midrun = ask("apply the fault mid-run? [y/N]: ", ("y", "n"), default="n") == "y"
        notes = input("notes (optional): ").strip()

        run_id = next_run_id(manifest)
        if midrun:
            input(f"\nRun {run_id}: set up HEALTHY, press Enter to start "
                  f"(then press Enter again when you apply the fault)...")
        else:
            input(f"\nRun {run_id}: set up the condition, then press Enter to start...")

        onset = {"ms": None}
        last_ms = {"ms": 0}

        def wait_onset():
            input()
            onset["ms"] = last_ms["ms"]
            print(f"  >> fault onset marked at board ms={onset['ms']}")

        ser.reset_input_buffer()
        ser.write(SPEEDS[speed])
        rows, events = [], []
        run_windows_needed = int(round(dur / WINDOW_S))
        run_windows = 0
        t_run0 = None
        started_thread = False
        t_wall = time.time()

        while run_windows < run_windows_needed:
            if time.time() - t_wall > dur + 15:
                print("  timeout: not enough RUN windows (motor stalled or tripped?)")
                break
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue
            if line.startswith("EVT,"):
                events.append(line)
                print("  " + line)
                if "TRIP" in line:
                    break
                continue
            if not line.startswith("F,"):
                continue
            vals = line.split(",")[1:]
            if len(vals) != len(fields):
                continue
            rec = dict(zip(fields, vals))
            ms = int(rec["ms"])
            last_ms["ms"] = ms
            if rec["state"] == "3" and rec["run_ok"] == "1":
                if t_run0 is None:
                    t_run0 = ms
                    if midrun and not started_thread:
                        threading.Thread(target=wait_onset, daemon=True).start()
                        started_thread = True
                run_windows += 1
            rec["t_run_s"] = f"{(ms - t_run0) / 1000:.3f}" if t_run0 is not None else ""
            rows.append(rec)
            if run_windows and run_windows % 8 == 0 and rec["state"] == "3":
                print(f"  t={rec['t_run_s']}s  i={rec['i_mean']}mA  vib={rec['vib_mg']}mg  pk={rec['pk_hz']}Hz")

        ser.write(b"s")
        time.sleep(0.3)

        if midrun and onset["ms"] is None:
            print("  WARNING: no fault onset was marked; all RUN windows labeled as the fault.")

        split_dir = os.path.join(args.out, split)
        os.makedirs(split_dir, exist_ok=True)
        path = os.path.join(split_dir, f"run{run_id:03d}.csv")
        out_fields = ["run_id", "label", "win_label", "variant", "speed", "split"] + fields + ["t_run_s"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out_fields)
            w.writeheader()
            for r in rows:
                if midrun and onset["ms"] is not None and int(r["ms"]) < onset["ms"]:
                    win_label = "normal"
                else:
                    win_label = label
                w.writerow({"run_id": run_id, "label": label, "win_label": win_label,
                            "variant": variant, "speed": speed, "split": split, **r})

        new = not os.path.exists(manifest)
        with open(manifest, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run_id", "label", "variant", "speed", "split", "midrun",
                            "onset_ms", "run_windows", "tripped", "file", "notes", "wall_time"])
            w.writerow([run_id, label, variant, speed, split, int(midrun), onset["ms"] or "",
                        run_windows, int(any("TRIP" in e for e in events)), path, notes,
                        time.strftime("%Y-%m-%d %H:%M:%S")])
        print(f"Saved {path} ({run_windows} RUN windows)")

    ser.close()


if __name__ == "__main__":
    main()
