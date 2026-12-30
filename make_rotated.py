"""Copy every training photo at 0, 90, 180 and 270 degrees into train_rotated/.

Why: the model's answer changed when the same pen was turned, so it needs to
see each pen at more angles. Only train/ is read; train/ and test/ never change.

Run:   python make_rotated.py      (delete train_rotated/ first to rebuild it)
"""

import sys

import cv2

from live_label import CLASSES, ROOT, TRAIN_DIR, crop_square

OUT_DIR = ROOT / "train_rotated"
SIZE = 640  # Teachable Machine shrinks photos to 224, so this keeps enough detail
TURNS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
         270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def main():
    if OUT_DIR.exists():
        sys.exit(f"{OUT_DIR} already exists. Delete it first to rebuild it.")
    for label in CLASSES:
        folder = OUT_DIR / label
        folder.mkdir(parents=True)
        photos = [p for p in sorted((TRAIN_DIR / label).iterdir())
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        for path in photos:
            image = cv2.imread(str(path))
            if image is None:
                sys.exit(f"Could not read {path}")
            image = cv2.resize(crop_square(image), (SIZE, SIZE),
                               interpolation=cv2.INTER_AREA)
            for degrees, turn in TURNS.items():
                turned = image if turn is None else cv2.rotate(image, turn)
                out = folder / f"{path.stem}_r{degrees:03d}.jpg"
                if not cv2.imwrite(str(out), turned, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    sys.exit(f"Could not save {out}")
        print(f"{label}: {len(photos)} photos -> {len(list(folder.glob('*.jpg')))}")


if __name__ == "__main__":
    main()
