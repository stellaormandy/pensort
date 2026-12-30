"""Live pen labelling: predict from the camera, confirm, and grow the training set.

Run:   python live_label.py              (add --camera 1 to try another camera,
                                          --model FOLDER to try another model)

Keys:  P      type a pen ID (Enter to accept)
       Space  capture a photo and show the prediction
       Y / N  prediction is right / wrong: saves the photo and logs it
       Esc    discard the captured photo
       Q      quit
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train"
TEST_DIR = ROOT / "test"
MODEL_DIR = ROOT / "models" / "v5" / "converted_keras"  # or pass --model
LOG_PATH = ROOT / "predictions.csv"

CLASSES = ("good", "no_cap")
LOG_COLUMNS = ["time", "pen_id", "prediction", "confidence", "correct_label"]
WINDOW = "Pen labelling"
MAX_ID_LENGTH = 20

GREEN, YELLOW, WHITE = (80, 220, 80), (60, 220, 255), (255, 255, 255)


# --- Model -----------------------------------------------------------------

def read_labels(path):
    """Read Teachable Machine's labels.txt, whose lines look like '0 good'."""
    labels = []
    for line in path.read_text().splitlines():
        if line.strip():
            name = line.strip().split(maxsplit=1)[-1]
            labels.append(name.strip().lower().replace(" ", "_").replace("-", "_"))
    if sorted(labels) != sorted(CLASSES):
        sys.exit(f"{path} has classes {labels}, but this script needs {list(CLASSES)}.\n"
                 "Rename the classes in Teachable Machine and export again.")
    return labels


def load_classifier(folder):
    model_path, labels_path = folder / "keras_model.h5", folder / "labels.txt"
    for path in (model_path, labels_path):
        if not path.exists():
            sys.exit(f"Missing {path}\nUse --model to give the folder holding "
                     "keras_model.h5 and labels.txt.")
    labels = read_labels(labels_path)
    print("Loading model...")
    from tensorflow.keras.models import load_model  # slow, so only after the checks
    return load_model(model_path, compile=False), labels


def crop_square(frame):
    """Teachable Machine crops to a centred square, so we do the same."""
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return frame[top:top + side, left:left + side].copy()


def predict(model, labels, photo):
    """Return (label, confidence from 0 to 1)."""
    small = cv2.resize(photo, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = small[:, :, ::-1]  # OpenCV gives BGR; the model was trained on RGB
    # Teachable Machine models expect pixels scaled from 0..255 to -1..1.
    batch = (rgb.astype(np.float32) / 127.5 - 1.0)[np.newaxis]
    scores = np.asarray(model.predict(batch, verbose=0))[0]
    best = int(np.argmax(scores))
    return labels[best], float(scores[best])


# --- Saving ----------------------------------------------------------------

def training_folder(label):
    """Return train/<label>, refusing anything that could reach the test set."""
    if label not in CLASSES:
        raise ValueError(f"Unknown label: {label}")
    folder = (TRAIN_DIR / label).resolve()  # resolve() also follows symlinks
    if folder != TRAIN_DIR / label or folder.is_relative_to(TEST_DIR.resolve()):
        raise ValueError(f"Refusing to save outside the train folder: {folder}")
    return folder


def save_result(photo, pen_id, prediction, confidence, correct_label):
    """Save the photo and its CSV row together. Returns the photo's path."""
    folder = training_folder(correct_label)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = folder / f"cam_{now:%Y%m%d_%H%M%S_%f}_{pen_id}.jpg"

    ok, encoded = cv2.imencode(".jpg", photo)
    if not ok:
        raise OSError("Could not encode the photo")
    with open(path, "xb") as f:  # "x" never overwrites an existing photo
        f.write(encoded.tobytes())

    try:
        is_new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
        with open(LOG_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(LOG_COLUMNS)
            writer.writerow([now.isoformat(timespec="seconds"), pen_id,
                             prediction, f"{confidence:.4f}", correct_label])
    except OSError:
        path.unlink()  # don't keep a photo that has no log entry
        raise
    return path


# --- Screen ----------------------------------------------------------------

def draw(photo, lines):
    """Draw (text, colour) lines on a copy, so saved photos stay clean."""
    view = cv2.resize(photo, (720, 720))
    cv2.rectangle(view, (0, 0), (720, 20 + 36 * len(lines)), (0, 0, 0), -1)
    for i, (text, colour) in enumerate(lines):
        cv2.putText(view, text, (14, 36 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, colour, 2, cv2.LINE_AA)
    return view


def run(camera, model, labels):
    mode = "typing"  # typing -> live -> review -> live ...
    pen_id, typed, message = "", "", ""
    photo = prediction = confidence = None
    failed_reads = 0

    while True:
        if mode == "review":
            view = draw(photo, [
                (f"{prediction}  {confidence:.1%}", GREEN),
                (f"Pen {pen_id}   Y = right   N = wrong   Esc = discard", WHITE)])
        else:
            ok, frame = camera.read()
            if not ok:  # cameras often drop the first few frames
                failed_reads += 1
                if failed_reads > 100:
                    sys.exit("The camera stopped sending pictures. "
                             "Check its connection and camera permission.")
                cv2.waitKey(30)
                continue
            failed_reads = 0
            live = crop_square(frame)
            if mode == "typing":
                lines = [(f"Pen ID: {typed}_", YELLOW),
                         ("Type an ID, then press Enter", WHITE)]
            else:
                lines = [(f"Pen {pen_id}   Space = capture   P = new pen   Q = quit", WHITE)]
                if message:
                    lines.append((message, GREEN))
            view = draw(live, lines)

        cv2.imshow(WINDOW, view)
        raw = cv2.waitKey(20)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return  # window closed with the mouse
        if raw == -1:
            continue
        key = raw & 0xFF
        char = chr(key).lower()

        if mode == "typing":
            if key in (10, 13) and typed:
                pen_id, message, mode = typed, "", "live"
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
                photo = live
                prediction, confidence = predict(model, labels, photo)
                mode = "review"

        elif mode == "review":
            if char in ("y", "n"):
                correct = prediction
                if char == "n":  # with two classes, wrong means the other one
                    correct = CLASSES[1 - CLASSES.index(prediction)]
                path = save_result(photo, pen_id, prediction, confidence, correct)
                message = f"Saved to train/{correct}"
                print(f"Saved {path.relative_to(ROOT)}")
                mode = "live"
            elif key == 27:
                message, mode = "Discarded", "live"


def main():
    parser = argparse.ArgumentParser(description="Label pens from a live camera.")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--model", type=Path, default=MODEL_DIR,
                        help="folder with keras_model.h5 and labels.txt")
    args = parser.parse_args()

    model, labels = load_classifier(args.model)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Allow camera access in System "
                 "Settings > Privacy & Security > Camera, or try --camera 1.")
    try:
        run(camera, model, labels)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
