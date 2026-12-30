"""Inspect pens: my label first, then the model's, then a bin decision.

Run:   python inspect_pens.py --camera 1

Keys:  P      type a pen ID (Enter to accept); this starts a new unit
       R      I have just reworked this pen, so the next photo is a re-check
       N      same pen, new unit (e.g. I took its cap off to make a new defect)
       Space  capture the pen, and later move on to the next one
       G / C  my label: good / no cap
       Esc    cancel a capture before labelling it
       Q      quit and print a summary

A unit is one item going through the cell. "attempt" counts every photo of a
pen; "rework_number" counts how often the unit has been reworked. Only the
second one can be used to work out how often rework succeeds.

Results go to inspections.csv, and each photo goes to inspection_photos/ so
mistakes can be studied later. Nothing is ever saved to train/ or test/.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2

from cost_rule import COSTS, max_no_cap_risk
from live_label import (CLASSES, GREEN, MAX_ID_LENGTH, MODEL_DIR, ROOT, WHITE, YELLOW,
                        crop_square, draw, load_classifier, predict)

LOG_PATH = ROOT / "inspections.csv"
PHOTO_DIR = ROOT / "inspection_photos"
LOG_COLUMNS = ["time", "pen_id", "attempt", "my_label", "model_label", "confidence", "bin",
               "unit_id", "rework_number", "model_version"]
WINDOW = "Pen inspection"

# What to do with each class: (bin, on-screen instruction).
# New classes such as cap_wrong_end only need a line here and a label key below.
ACTIONS = {
    "good": ("pass", "PASS"),
    "no_cap": ("rework", "REWORK: Add cap"),
}
CHECK = ("check", "CHECK BY HAND")
# Passing a pen with no cap costs far more than a quick look, so a "good" only
# counts above this confidence. It follows from the costs in cost_rule.py.
PASS_CONFIDENCE = 1 - max_no_cap_risk(COSTS)
LABEL_KEYS = {"g": "good", "c": "no_cap"}
RED = (80, 80, 255)


def decide(model_label, confidence):
    """Return (bin, instruction) for the model's answer."""
    if model_label == "good" and confidence < PASS_CONFIDENCE:
        return CHECK
    return ACTIONS[model_label]


def send_to_bin(bin_name, pen_id):
    """The only place a decision leaves the program.

    It prints for now. Later it will write to an Arduino over USB serial, and
    nothing else in this file will need to change.
    """
    print(f"BIN: pen {pen_id} -> {bin_name}")


def read_log():
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, newline="") as f:
        return list(csv.DictReader(f))


def check_log_columns():
    """Stop if the log has other columns, or new rows would not line up."""
    if not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0:
        return
    with open(LOG_PATH, newline="") as f:
        columns = next(csv.reader(f))
    if columns != LOG_COLUMNS:
        sys.exit(f"{LOG_PATH} has columns {columns},\nbut this script writes "
                 f"{LOG_COLUMNS}.\nRename the old file to start a new log.")


def next_attempt(pen_id):
    """Photo number for this pen: 1 for its first photo ever, then 2, and so on."""
    return 1 + sum(row["pen_id"] == pen_id for row in read_log())


def new_unit_id(pen_id):
    """n01-1 for the first unit logged with pen n01, then n01-2, and so on."""
    used = [int(row["unit_id"].rsplit("-", 1)[1]) for row in read_log()
            if row["pen_id"] == pen_id and row["unit_id"]]
    return f"{pen_id}-{max(used, default=0) + 1}"


def model_version(folder):
    """models/v5/converted_keras -> v5"""
    folder = Path(folder).resolve()
    return folder.parent.name if folder.name == "converted_keras" else folder.name


def log_result(row):
    is_new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def save_photo(photo, pen_id, attempt, now):
    """Save exactly what the model saw, e.g. N01_attempt02_20261230_131500.jpg."""
    PHOTO_DIR.mkdir(exist_ok=True)
    path = PHOTO_DIR / f"{pen_id}_attempt{attempt:02d}_{now:%Y%m%d_%H%M%S}.jpg"
    ok, encoded = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError("Could not encode the photo")
    with open(path, "xb") as f:  # "x" never overwrites an existing photo
        f.write(encoded.tobytes())
    return path


def inspect(photo, pen_id, unit_id, rework_number, my_label, model, labels, version):
    """Classify the photo, sort the pen and log it. Returns the logged row.

    The model runs only after my label is in, so its answer can't sway mine.
    The bin follows the model, because that is what the finished cell will do.
    """
    model_label, confidence = predict(model, labels, photo)
    bin_name, _ = decide(model_label, confidence)
    now = datetime.now()
    attempt = next_attempt(pen_id)
    row = {
        "time": now.isoformat(timespec="seconds"),
        "pen_id": pen_id,
        "attempt": attempt,
        "my_label": my_label,
        "model_label": model_label,
        "confidence": f"{confidence:.4f}",
        "bin": bin_name,
        "unit_id": unit_id,
        "rework_number": rework_number,
        "model_version": version,
    }
    path = save_photo(photo, pen_id, attempt, now)
    try:
        log_result(row)  # log first, so a bin is never triggered without a record
    except OSError:
        path.unlink()  # don't keep a photo that has no log entry
        raise
    send_to_bin(bin_name, pen_id)
    return row


def result_lines(row):
    agree = row["my_label"] == row["model_label"]
    instructions = dict([CHECK, *ACTIONS.values()])
    return [
        (instructions[row["bin"]], GREEN if row["bin"] == "pass" else YELLOW),
        (f"Model: {row['model_label']} {float(row['confidence']):.1%}   "
         f"You: {row['my_label']}", WHITE if agree else RED),
        (f"Unit {row['unit_id']}, rework {row['rework_number']}   Space = continue", WHITE),
        ("R = I reworked it   N = new unit   P = other pen", WHITE),
    ]


def print_summary(rows):
    if not rows:
        print("No pens inspected.")
        return
    right = sum(r["my_label"] == r["model_label"] for r in rows)
    pens = len({r["pen_id"] for r in rows})
    print(f"\nThis session: model matched my label {right} of {len(rows)} times, "
          f"{pens} pen(s)")
    for label in CLASSES:
        mine = [r for r in rows if r["my_label"] == label]
        if mine:
            hits = sum(r["model_label"] == label for r in mine)
            print(f"  {label}: {hits} of {len(mine)}")
    checked = [r for r in rows if r["bin"] == "check"]
    caught = sum(r["my_label"] != "good" for r in checked)
    escaped = sum(r["bin"] == "pass" and r["my_label"] != "good" for r in rows)
    print(f"  Sent for a hand check: {len(checked)} ({caught} really had a problem)")
    print(f"  Bad pens passed: {escaped}")
    for r in rows:
        if r["my_label"] != r["model_label"]:
            print(f"  Mismatch: pen {r['pen_id']} attempt {r['attempt']}, "
                  f"me {r['my_label']}, model {r['model_label']} "
                  f"({float(r['confidence']):.1%})")


def run(camera, model, labels, version, done):
    """Main loop. Each logged row is also added to `done` for the summary."""
    mode = "typing"  # typing -> live -> labelling -> result -> live ...
    pen_id, typed = "", ""
    unit_id, rework_number = "", 0
    photo = row = None
    failed_reads = 0

    while True:
        if mode == "labelling":
            view = draw(photo, [("Your label?   G = good   C = no cap", YELLOW),
                                (f"Pen {pen_id}   Esc = cancel", WHITE)])
        elif mode == "result":
            view = draw(photo, result_lines(row))
        else:
            ok, frame = camera.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 100:
                    print("The camera stopped sending pictures.")
                    return
                cv2.waitKey(30)
                continue
            failed_reads = 0
            live = crop_square(frame)
            if mode == "typing":
                lines = [(f"Pen ID: {typed}_", YELLOW),
                         ("Type an ID, then press Enter", WHITE)]
            else:
                lines = [(f"Unit {unit_id}, rework {rework_number}   Space = inspect", WHITE),
                         ("P = other pen   Q = quit", WHITE)]
            view = draw(live, lines)

        cv2.imshow(WINDOW, view)
        raw = cv2.waitKey(20)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if raw == -1:
            continue
        key = raw & 0xFF
        char = chr(key).lower()

        if mode == "typing":
            if key in (10, 13) and typed:
                pen_id, mode = typed, "live"
                unit_id, rework_number = new_unit_id(pen_id), 0
            elif key in (8, 127):
                typed = typed[:-1]
            elif key == 27:
                if not pen_id:
                    return
                mode = "live"
            elif (char.isascii() and (char.isalnum() or char in "-_")
                  and len(typed) < MAX_ID_LENGTH):
                typed += chr(key)

        elif mode == "live":
            if char == "q":
                return
            if char == "p":
                typed, mode = "", "typing"
            elif key == 32:
                photo, mode = live, "labelling"

        elif mode == "labelling":
            if char in LABEL_KEYS:
                row = inspect(photo, pen_id, unit_id, rework_number, LABEL_KEYS[char],
                              model, labels, version)
                done.append(row)
                mode = "result"
            elif key == 27:
                mode = "live"

        elif mode == "result":
            if char == "q":
                return
            if key == 32:
                mode = "live"
            elif char == "r" and row["my_label"] != "good":  # good pens need no rework
                rework_number += 1
                mode = "live"
            elif char == "n":
                unit_id, rework_number = new_unit_id(pen_id), 0
                mode = "live"
            elif char == "p":
                typed, mode = "", "typing"


def main():
    parser = argparse.ArgumentParser(description="Inspect and sort pens.")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--model", type=Path, default=MODEL_DIR,
                        help="folder with keras_model.h5 and labels.txt")
    args = parser.parse_args()

    check_log_columns()
    model, labels = load_classifier(args.model)
    print(f"Passing pens only when the model is at least {PASS_CONFIDENCE:.1%} sure.")
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Try another --camera number.")
    done = []
    try:
        run(camera, model, labels, model_version(args.model), done)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print_summary(done)


if __name__ == "__main__":
    main()
