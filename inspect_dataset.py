
from pathlib import Path

DATASET_PATH = Path("dataset/raw")

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class_sets = {}

print("=" * 60)
print("BUTTERFLY AND MOTH DATASET INSPECTION")
print("=" * 60)

for split in SPLITS:
    split_path = DATASET_PATH / split

    if not split_path.exists():
        print(f"\n{split}: Folder not found!")
        continue

    classes = sorted(
        folder.name
        for folder in split_path.iterdir()
        if folder.is_dir()
    )

    class_sets[split] = set(classes)

    total_images = 0

    print(f"\n{split.upper()} DATASET")
    print("-" * 40)
    print("Number of species:", len(classes))

    for class_name in classes:
        class_path = split_path / class_name

        image_count = sum(
            1 for file in class_path.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total_images += image_count

    print("Total images:", total_images)

    if classes:
        print("Sample species:", classes[:5])

print("\n" + "=" * 60)
print("DATASET COMPARISON")
print("=" * 60)

if len(class_sets) == 3:
    reference = class_sets["train"]

    for split in ["valid", "test"]:
        missing = sorted(reference - class_sets[split])
        extra = sorted(class_sets[split] - reference)

        print(f"\n{split.upper()}:")

        print("Missing species:", missing or "None")
        print("Extra species:", extra or "None")

    if all(class_sets[s] == reference for s in SPLITS):
        print("\nAll splits contain the same species!")
    else:
        print("\nSpecies mismatch detected. Check the folders.")

print("\nInspection completed!")
