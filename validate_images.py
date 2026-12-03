
from pathlib import Path
from collections import Counter
from PIL import Image

DATASET_PATH = Path("dataset/raw")
SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in SPLITS:

    print("\n" + "=" * 55)
    print(f"{split.upper()} IMAGE VALIDATION")
    print("=" * 55)

    split_path = DATASET_PATH / split

    total = 0
    corrupted = 0
    formats = Counter()
    dimensions = Counter()

    for class_folder in sorted(split_path.iterdir()):

        if not class_folder.is_dir():
            continue

        for image_path in class_folder.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            total += 1

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    dimensions[img.size] += 1
                    formats[img.format] += 1

            except Exception:
                corrupted += 1
                print("Invalid image:", image_path)

    print("Total images:", total)
    print("Valid images:", total - corrupted)
    print("Corrupted images:", corrupted)

    print("\nImage formats:")
    for image_format, count in formats.most_common():
        print(image_format, ":", count)

    print("\nMost common image dimensions:")
    for size, count in dimensions.most_common(10):
        print(size, ":", count)

print("\nImage validation completed!")
