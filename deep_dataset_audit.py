
from pathlib import Path
from PIL import Image, ImageDraw
from collections import defaultdict, Counter
import pandas as pd
import hashlib
import random

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
OUTPUT.mkdir(exist_ok=True)

EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif"}

files = [
    p for p in ROOT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in EXTENSIONS
    and ".venv" not in p.parts
    and "results" not in p.parts
]

hash_groups = defaultdict(list)
records = []
random.seed(42)

for i, path in enumerate(files, 1):
    try:
        with Image.open(path) as img:
            rgba = img.convert("RGBA")
            width, height = img.size

            # Hash decoded image pixels, including dimensions
            digest = hashlib.sha256(
                f"{width}x{height}".encode() + rgba.tobytes()
            ).hexdigest()

            hash_groups[digest].append({
                "path": str(path.relative_to(ROOT)),
                "class": path.parent.name
            })

            alpha = rgba.getchannel("A")
            alpha_extrema = alpha.getextrema()

            transparent = sum(
                1 for value in alpha.getdata() if value < 255
            )
            total = width * height

            records.append({
                "path": str(path.relative_to(ROOT)),
                "class": path.parent.name,
                "width": width,
                "height": height,
                "mode": img.mode,
                "alpha_min": alpha_extrema[0],
                "alpha_max": alpha_extrema[1],
                "transparent_percent": 100 * transparent / total
            })

    except Exception as e:
        print("Error:", path, e)

    if i % 1000 == 0:
        print(f"Audited {i}/{len(files)}")

df = pd.DataFrame(records)
df.to_csv(OUTPUT / "image_quality_audit.csv", index=False)

# Duplicate group report
duplicates = []

for digest, group in hash_groups.items():
    if len(group) > 1:
        classes = sorted(set(x["class"] for x in group))

        duplicates.append({
            "hash": digest,
            "count": len(group),
            "classes": ", ".join(classes),
            "cross_class": len(classes) > 1,
            "paths": " | ".join(x["path"] for x in group)
        })

dup_df = pd.DataFrame(duplicates)
dup_df.to_csv(OUTPUT / "duplicate_groups.csv", index=False)

print("\n===== DUPLICATE AUDIT =====")
print("Unique duplicate groups:", len(duplicates))

if not dup_df.empty:
    print("Images involved:", dup_df["count"].sum())
    print("Cross-class groups:", dup_df["cross_class"].sum())
    print(dup_df[["count", "classes", "cross_class"]].to_string(index=False))

print("\n===== IMAGE QUALITY =====")
print(df.groupby("mode").size())
print("\nTransparency statistics:")
print(df["transparent_percent"].describe())

print("\n===== DIMENSION OUTLIERS =====")
print(df.groupby(["width", "height"]).size())

# Generate a contact sheet: 4 random images per class
classes = sorted(df["class"].unique())
thumb_size = (192, 192)
columns = 4
rows = len(classes) * 4

sheet = Image.new(
    "RGB",
    (columns * thumb_size[0], rows * (thumb_size[1] + 25)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for class_index, class_name in enumerate(classes):
    class_paths = df[df["class"] == class_name]["path"].tolist()
    selected = random.sample(class_paths, min(4, len(class_paths)))

    for j, relative_path in enumerate(selected):
        with Image.open(ROOT / relative_path) as img:
            img = img.convert("RGB")
            img.thumbnail(thumb_size)

            x = j * thumb_size[0]
            y = class_index * 4 * (thumb_size[1] + 25)

            sheet.paste(img, (x, y + 25))
            draw.text((x + 5, y + 5), class_name, fill="black")

sheet.save(OUTPUT / "fingerprint_contact_sheet.png")

print("\nSaved:")
print("results/image_quality_audit.csv")
print("results/duplicate_groups.csv")
print("results/fingerprint_contact_sheet.png")
print("\nDEEP AUDIT COMPLETE")
