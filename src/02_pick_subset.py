import pandas as pd
from pathlib import Path
import shutil

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "Data_Entry_2017_v2020.csv"
IMAGES_RAW = DATA_DIR / "images_raw" / "images_subset"
IMAGES_SUBSET = DATA_DIR / "images_subset"
OUTPUT_CSV = DATA_DIR / "subset.csv"

# Sampling configuration
# Set a target number for every label in the dataset.
# These are the 14 ChestX-ray14 labels plus "No Finding".
TARGET_LABEL_COUNTS = {
    "No Finding": 300,
    "Atelectasis": 120,
    "Cardiomegaly": 120,
    "Effusion": 120,
    "Infiltration": 120,
    "Mass": 120,
    "Nodule": 120,
    "Pneumonia": 120,
    "Pneumothorax": 120,
    "Consolidation": 120,
    "Edema": 120,
    "Emphysema": 120,
    "Fibrosis": 120,
    "Pleural_Thickening": 120,
    "Hernia": 80,
}
ALLOWED_VIEWS = {"PA"}
SINGLE_LABEL_ONLY_FOR_PATHOLOGY = True
RANDOM_SEED = 42
CLEAR_EXISTING_SUBSET = True

# Create subset folder if it does not exist
IMAGES_SUBSET.mkdir(exist_ok=True)


def clear_subset_folder():
    if not CLEAR_EXISTING_SUBSET:
        return

    for file_path in IMAGES_SUBSET.iterdir():
        if file_path.is_file():
            file_path.unlink()


# Load CSV and restrict to locally available frontal-view images
# Images are taken directly from the locally extracted subset folder.
df = pd.read_csv(CSV_PATH)
df = df[df["View Position"].isin(ALLOWED_VIEWS)].copy()

available_images = {p.name for p in IMAGES_RAW.glob("*.png")}
df = df[df["Image Index"].isin(available_images)].copy()


def get_label_subset(df: pd.DataFrame, label: str, n_samples: int) -> pd.DataFrame:
    if label == "No Finding":
        candidates = df[df["Finding Labels"] == "No Finding"].copy()
    else:
        escaped_label = label.replace("_", " ")
        candidates = df[df["Finding Labels"].str.contains(escaped_label, regex=False, na=False)].copy()
        if SINGLE_LABEL_ONLY_FOR_PATHOLOGY:
            candidates = candidates[candidates["Finding Labels"] == escaped_label].copy()

    if candidates.empty:
        print(f"No available frontal-view images found for label: {label}")
        return candidates

    if len(candidates) < n_samples:
        print(
            f"Warning: requested {n_samples} images for '{label}', "
            f"but only {len(candidates)} are available locally. Using all available images."
        )
        n_samples = len(candidates)

    sampled = candidates.sample(n=n_samples, random_state=RANDOM_SEED).copy()
    sampled["Selected Label Bucket"] = label
    return sampled



print("Sampling configuration:")
for label, n_samples in TARGET_LABEL_COUNTS.items():
    print(f"  - {label}: {n_samples}")
print(f"Using frontal views only: {sorted(ALLOWED_VIEWS)}")
print(f"Single-label pathology only: {SINGLE_LABEL_ONLY_FOR_PATHOLOGY}")

clear_subset_folder()

selected_parts = []
for label, n_samples in TARGET_LABEL_COUNTS.items():
    part = get_label_subset(df, label, n_samples)
    if not part.empty:
        selected_parts.append(part)

if not selected_parts:
    raise RuntimeError("No images were selected. Check your local subset folder, labels, and view positions.")

subset = pd.concat(selected_parts, ignore_index=True)
subset = subset.drop_duplicates(subset=["Image Index"]).reset_index(drop=True)

# Copy images from the local extracted subset folder into the working subset folder
for img in subset["Image Index"]:
    src = IMAGES_RAW / img
    dst = IMAGES_SUBSET / img
    shutil.copy2(src, dst)

# Save subset CSV
subset.to_csv(OUTPUT_CSV, index=False)

print(f"Subset created with {len(subset)} images")
print("Selected counts:")
print(subset["Selected Label Bucket"].value_counts())
print(f"Images copied to: {IMAGES_SUBSET}")
print(f"CSV saved to: {OUTPUT_CSV}")
