#!/usr/bin/env python3
"""trials.py - FINAL evaluation trials for fault_monitor.ino (ECE 116).

The configuration is frozen (TAU, K, model). This script walks you through a
fixed plan of 40 trials (20 per speed: 10 normal, 5 mech, 5 elec) and then the
repeated-input test. It records every window (scores + gate) and every event.

Usage:
    python3 trials.py              # runs the plan, skipping trials already done
    python3 trials.py --redo 7     # redo trial 7 (old record kept, marked superseded)
    python3 trials.py --repeat     # only the repeated-input test

Outputs (folder final/):
    trial_NNN.csv   every window of that trial (P lines) + host time
    events.csv      every EVT line, with trial id
    trials.csv      one row per trial: outcome, action, delay
"""
import argparse, csv, glob, os, sys, threading, time
import serial

OUT = "final_v3"   # v3 evaluation
SPEED_CMD = {"lo": b"1", "hi": b"2"}
NORMAL_S = 15.0        # length of an 'other' (normal) trial
SETTLE_WAIT_S = 3.0    # healthy running before you apply a fault
FAULT_TIMEOUT_S = 10.0 # how long to wait for an action after the fault is applied
EXPECT = {"normal": None, "mech": "STOP", "elec": "SLOW"}

SETUP = {
    "normal": "Jumpers J1a + J1b IN, screwdriver OFF (box back at its rest mark).",
    "mech":   "Start healthy (jumpers in, screwdriver OFF). When told, slide the box to the {v} mark.",
    "elec":   "Start healthy (jumpers in, screwdriver OFF). When told, pull {v}.",
}
VARIANT_TEXT = {"light": "LIGHT", "firm": "FIRM", "j1a": "J1a only", "both": "J1a AND J1b"}

def plan():
    t, n = [], 1
    for spd in ("hi", "lo"):
        mech_v = ["light", "firm", "light", "firm", "light"] if spd == "hi" else ["firm", "light", "firm", "light", "firm"]
        elec_v = ["j1a", "both", "j1a", "both", "j1a"] if spd == "hi" else ["both", "j1a", "both", "j1a", "both"]
        for b in range(5):
            for lab, var in (("normal", "none"), ("mech", mech_v[b]), ("normal", "none"), ("elec", elec_v[b])):
                t.append(dict(trial=n, speed=spd, label=lab, variant=var)); n += 1
    return t

def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*")) + sorted(glob.glob("/dev/ttyACM*"))
    if not ports: sys.exit("No XIAO serial port found. Plug it in, or pass --port.")
    return ports[0]

class Board:
    def __init__(self, port):
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        time.sleep(2.0)
        self.fields = None
        self.last_ms, self.last_host = 0, time.time()
        self.ser.reset_input_buffer(); self.ser.write(b"s?")
        t_end = time.time() + 5
        while time.time() < t_end:
            line = self.readline()
            if line.startswith("CFG,"): print("  " + line); self.cfg = line
            if line.startswith("HDR,"): self.fields = line.split(",")[1:]; break
        if not self.fields: sys.exit("No HDR line. Is fault_monitor.ino uploaded?")
        if "model=v3" not in getattr(self, "cfg", ""): sys.exit("Board is not running fault_monitor MODEL v3 (CFG lacks model=v3). Upload the v3 sketch.")

    def readline(self):
        return self.ser.readline().decode(errors="ignore").strip()

    def send(self, b): self.ser.write(b)

    def board_now(self):
        """Estimate the board's millis() right now (for marking fault onset)."""
        return int(self.last_ms + (time.time() - self.last_host) * 1000)

def record(board, trial, until, rows, events, marks=None):
    """Read lines until until(rows, events) is True."""
    while not until(rows, events):
        line = board.readline()
        if not line: continue
        if line.startswith("P,"):
            v = line.split(",")[1:]
            if len(v) != len(board.fields): continue
            r = dict(zip(board.fields, v)); r["trial"] = trial; r["host_t"] = round(time.time(), 3)
            board.last_ms, board.last_host = int(r["ms"]), time.time()
            rows.append(r)
        elif line.startswith("EVT,"):
            p = line.split(","); events.append(dict(trial=trial, ms=int(p[1]), event=",".join(p[2:])))
            print("   ", line)

def save(trial, rows, events, fields):
    os.makedirs(OUT, exist_ok=True)
    path, k = f"{OUT}/trial_{trial:03d}.csv", 2
    while os.path.exists(path):
        path, k = f"{OUT}/trial_{trial:03d}_a{k}.csv", k + 1
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["trial"] + fields + ["host_t"]); w.writeheader(); w.writerows(rows)
    new = not os.path.exists(f"{OUT}/events.csv")
    with open(f"{OUT}/events.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["trial", "ms", "event"])
        if new: w.writeheader()
        w.writerows(events)

def append_summary(row):
    new = not os.path.exists(f"{OUT}/trials.csv")
    with open(f"{OUT}/trials.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)

def done_trials():
    if not os.path.exists(f"{OUT}/trials.csv"): return set()
    with open(f"{OUT}/trials.csv") as f:
        return {int(r["trial"]) for r in csv.DictReader(f) if r["superseded"] == "0"}

def mark_superseded(n):
    p = f"{OUT}/trials.csv"
    if not os.path.exists(p): return
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        if int(r["trial"]) == n: r["superseded"] = "1"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def run_trial(board, t):
    n, spd, lab, var = t["trial"], t["speed"], t["label"], t["variant"]
    print(f"\n=== Trial {n}/40  speed={spd}  class={lab}  variant={var} ===")
    print("  Setup:", SETUP[lab].format(v=VARIANT_TEXT.get(var, var)))
    input("  Press Enter to START the motor...")
    rows, events = [], []
    board.send(SPEED_CMD[spd])
    t0 = time.time()
    onset = {"ms": None}
    actions = lambda ev: [e for e in ev if e["event"].startswith("ACTION")]

    if lab == "normal":
        record(board, n, lambda r, e: time.time() - t0 > NORMAL_S + 1.0, rows, events)
    else:
        record(board, n, lambda r, e: time.time() - t0 > 0.7 + 1.0 + SETTLE_WAIT_S, rows, events)
        what = "slide the box to the " + VARIANT_TEXT[var] + " mark" if lab == "mech" else "pull " + VARIANT_TEXT[var]
        print(f"  >>> Get ready to {what}. Apply it exactly on GO.")
        for c in ("3", "2", "1"):
            print(f"      {c}...", flush=True)
            end = time.time() + 1.0
            record(board, n, lambda r, e: time.time() > end, rows, events)
        onset["ms"] = board.board_now()
        print(f"  >>> GO!  {what.upper()} NOW.   (onset marked at board ms={onset['ms']})", flush=True)
        t1 = time.time()
        record(board, n, lambda r, e: time.time() - t1 > FAULT_TIMEOUT_S
               or _after(e, onset["ms"], 6.0, board), rows, events)
    board.send(b"s"); time.sleep(0.3)
    board.send(b"r")                       # re-arm for the next trial (logged as REARM,serial)
    t_end = time.time() + 0.8
    record(board, n, lambda r, e: time.time() > t_end, rows, events)
    save(n, rows, events, board.fields)

    acts = actions(events)
    if lab == "normal":
        outcome = "false_action" if acts else "no_action_correct"
        first = acts[0] if acts else None
        delay = ""
    else:
        after = [a for a in acts if a["ms"] >= onset["ms"]]
        before = [a for a in acts if a["ms"] < onset["ms"]]
        first = after[0] if after else None
        if before:
            outcome = "false_action_before_onset"
        elif not first:
            outcome = "missed"
        else:
            outcome = "correct" if first["event"].split(",")[1] == EXPECT[lab] else "wrong_action"
        delay = (first["ms"] - onset["ms"]) if first else ""
    row = dict(trial=n, speed=spd, label=lab, variant=var, onset_ms=onset["ms"] or "",
               first_action=first["event"] if first else "", action_ms=first["ms"] if first else "",
               delay_ms=delay, n_actions=len(acts), windows=len(rows), outcome=outcome,
               superseded=0, wall_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    append_summary(row)
    print(f"  RESULT: {outcome}" + (f"  ({first['event']}, delay {delay} ms)" if first and delay != "" else ""))
    print("  Reset the hardware: jumpers back IN, box back to rest.")

def _after(events, onset_ms, secs, board):
    acts = [e for e in events if e["event"].startswith("ACTION") and e["ms"] >= onset_ms]
    return bool(acts) and board.last_ms - acts[0]["ms"] >= secs * 1000

def repeated_input(board):
    print("\n=== Repeated-input test (keeps the fault applied; checks suppression and re-arming) ===")
    steps = [
        ("R1", "hi", "Jumpers IN, screwdriver OFF.", [
            "Slide the box to FIRM and keep it there. Wait for STOP (red), then press Enter.",
            "Leave the rub applied ~5 s (motor stays stopped, no new events). Press Enter.",
            "Press the BUTTON (re-arm) with the rub still applied, then press Enter.",
            "The script restarts the motor now (rub still applied). Wait for STOP again, then press Enter.",
        ]),
        ("R2", "hi", "Jumpers IN, screwdriver OFF.", [
            "Pull J1a and keep it out. Wait for SLOW (blue), then press Enter.",
            "Leave J1a out ~10 s (blue stays on, no new SLOW events). Press Enter.",
            "Press the BUTTON (re-arm) with J1a still out. Wait for SLOW again, then press Enter.",
            "Put J1a back IN, press the BUTTON. Let it run normal ~10 s (green), then press Enter.",
        ]),
    ]
    for tid, spd, setup, prompts in steps:
        print(f"\n--- {tid}: {setup}")
        input("  Press Enter to START the motor...")
        rows, events = [], []
        board.send(SPEED_CMD[spd])
        for i, ptxt in enumerate(prompts):
            if tid == "R1" and i == 3:
                board.send(SPEED_CMD[spd])
            print("  >>>", ptxt)
            got = threading.Event()
            threading.Thread(target=lambda: (input(), got.set()), daemon=True).start()
            record(board, tid, lambda r, e: got.is_set(), rows, events)
            events.append(dict(trial=tid, ms=board.board_now(), event=f"MARK,step{i+1}"))
        board.send(b"s"); time.sleep(0.3); board.send(b"r")
        t_end = time.time() + 0.8
        record(board, tid, lambda r, e: time.time() > t_end, rows, events)
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/repeat_{tid}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["trial"] + board.fields + ["host_t"]); w.writeheader(); w.writerows(rows)
        new = not os.path.exists(f"{OUT}/events.csv")
        with open(f"{OUT}/events.csv", "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["trial", "ms", "event"])
            if new: w.writeheader()
            w.writerows(events)
        n_act = sum(1 for e in events if e["event"].startswith("ACTION"))
        print(f"  {tid}: {n_act} actions recorded (expected 2: one before re-arm, one after).")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port"); ap.add_argument("--redo", type=int); ap.add_argument("--repeat", action="store_true")
    a = ap.parse_args()
    board = Board(a.port or find_port())
    if a.repeat:
        repeated_input(board); return
    P = plan()
    if a.redo:
        mark_superseded(a.redo)
        run_trial(board, P[a.redo - 1]); return
    done = done_trials()
    for t in P:
        if t["trial"] in done: continue
        run_trial(board, t)
        if t["trial"] == 20:
            print("\n*** Speed changes to LO from the next trial. ***")
    print("\nAll 40 trials done. Now run:  python3 trials.py --repeat")

if __name__ == "__main__":
    main()
