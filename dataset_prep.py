
import os
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = "dataset"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


records = []
seen_hashes = set()

for class_name, label in [("fake", 0), ("real", 1)]:
    folder = os.path.join(DATASET_DIR, class_name)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder: {folder}")

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(IMAGE_EXTENSIONS):
            continue

        path = os.path.join(folder, filename)
        image_hash = sha256_file(path)

        if image_hash in seen_hashes:
            print("Duplicate removed:", path)
            continue

        seen_hashes.add(image_hash)

        records.append({
            "image_path": path.replace("\\", "/"),
            "label": label,
            "class_name": class_name,
            "sha256": image_hash
        })


df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No images found in dataset/fake and dataset/real.")

if df["label"].nunique() != 2:
    raise ValueError("Both fake and real classes must contain images.")

# 70% training, 15% validation, 15% testing
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

manifest = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

manifest.to_csv(
    os.path.join(RESULTS_DIR, "split_manifest.csv"),
    index=False
)

print("\nDATASET AUDIT")
print("------------------------")
print("Total unique images:", len(manifest))
print(manifest.groupby(["split", "class_name"]).size())
print("\nSaved: results/split_manifest.csv")
