
from pathlib import Path
from collections import Counter
from PIL import Image
import pandas as pd
import hashlib

# Automatically locate image dataset folders
ROOT = Path(__file__).resolve().parent

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

records = []
corrupted = []
hashes = {}

image_files = [
    p for p in ROOT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in IMAGE_EXTENSIONS
    and ".venv" not in p.parts
]

print("\n========== DATASET INVESTIGATION ==========")
print(f"Total image files found: {len(image_files)}")

for index, path in enumerate(image_files, 1):
    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            fmt = img.format

            image_hash = hashlib.sha256(
                img.tobytes()
            ).hexdigest()

            duplicate = image_hash in hashes

            if duplicate:
                hashes[image_hash]["count"] += 1
            else:
                hashes[image_hash] = {
                    "first_path": str(path),
                    "count": 1
                }

            # Parent directory is a provisional class label
            class_name = path.parent.name

            records.append({
                "filename": path.name,
                "path": str(path.relative_to(ROOT)),
                "class": class_name,
                "width": width,
                "height": height,
                "mode": mode,
                "format": fmt,
                "duplicate": duplicate
            })

    except Exception as error:
        corrupted.append({
            "path": str(path.relative_to(ROOT)),
            "error": str(error)
        })

    if index % 500 == 0:
        print(f"Processed {index}/{len(image_files)} images")

df = pd.DataFrame(records)

if not df.empty:
    df.to_csv("results/dataset_inventory.csv", index=False)

    print("\n========== CLASS DISTRIBUTION ==========")
    print(df["class"].value_counts().to_string())

    print("\n========== IMAGE DIMENSIONS ==========")
    print(df.groupby(["width", "height"]).size().to_string())

    print("\n========== IMAGE COLOR MODES ==========")
    print(df["mode"].value_counts().to_string())

    print("\n========== IMAGE FORMATS ==========")
    print(df["format"].value_counts().to_string())

    print("\n========== DUPLICATES ==========")
    print("Repeated image files:", int(df["duplicate"].sum()))

    print("\n========== UNIQUE CLASSES ==========")
    print("Number of parent-folder labels:", df["class"].nunique())

print("\n========== CORRUPTED FILES ==========")
print("Corrupted images:", len(corrupted))

if corrupted:
    pd.DataFrame(corrupted).to_csv(
        "results/corrupted_images.csv",
        index=False
    )

print("\nInventory saved to results/dataset_inventory.csv")
print("========== INVESTIGATION COMPLETE ==========")
