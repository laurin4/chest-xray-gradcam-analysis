from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torchxrayvision as xrv
import copy


# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
FULL_METADATA_CSV_PATH = DATA_DIR / "Data_Entry_2017_v2020.csv"
IMAGES_ROOT_DIR = DATA_DIR / "images_raw"
MODEL_OUTPUTS_DIR = OUTPUTS_DIR / "model_comparison"
COMPARISON_CSV_PATH = MODEL_OUTPUTS_DIR / "comparison_preds.csv"
FINETUNE_SUMMARY_PATH = MODEL_OUTPUTS_DIR / "finetune_summary.txt"
DEVICE = torch.device("cpu")
FINETUNE_BASE_WEIGHTS = "densenet121-res224-nih"
FINETUNE_MODEL_NAME = "nih_finetuned_head"
FINETUNE_EPOCHS = 12 # before 3, first run was with 12
FINETUNE_LR = 5e-4 # before 1e-3 
FINETUNE_VAL_SPLIT = 0.1
FINETUNE_PATIENCE = 5 #before 2
TEST_SPLIT = 0.2
SPLIT_RANDOM_SEED = 42
ALLOWED_VIEWS = {"PA", "AP"}
BORDER_TRIM_FRACTION = 0.02
INTENSITY_LOW_PCT = 1.0
INTENSITY_HIGH_PCT = 99.0

# Fast development mode constants
# --------------------------------------------------------------------
DEV_MODE = False # for the final prediction set Dev_MODE to FALSE !!
DEV_TRAIN_SAMPLES = 2000
DEV_TEST_SAMPLES = 500
TRAIN_LAST_BLOCK = True
USE_POS_WEIGHT = True
AUGMENT_TRAIN_IMAGES = True
AUG_ROTATION_DEGREES = 5
AUG_TRANSLATE = 0.02
AUG_SCALE_MIN = 0.98
AUG_SCALE_MAX = 1.02

# Create output folders
OUTPUTS_DIR.mkdir(exist_ok=True)
MODEL_OUTPUTS_DIR.mkdir(exist_ok=True)

# Load labels from the full NIH metadata file and match them against all PNG
# images that are currently available anywhere under data/images_raw.
full_df = pd.read_csv(FULL_METADATA_CSV_PATH)
image_paths = {p.name: p for p in IMAGES_ROOT_DIR.rglob("*.png")}
df = full_df[full_df["Image Index"].isin(image_paths.keys())].copy().reset_index(drop=True)
df = df[df["View Position"].isin(ALLOWED_VIEWS)].copy().reset_index(drop=True)

if df.empty:
    raise RuntimeError(
        "No matching images found under data/images_raw. Extract the image archives first "
        "and make sure PNG files are present there."
    )

print(f"Loaded {len(df)} labeled images from full metadata: {FULL_METADATA_CSV_PATH}")
print(f"Matched {len(image_paths)} locally available images under: {IMAGES_ROOT_DIR}")
print(f"Using frontal views only: {sorted(ALLOWED_VIEWS)}")

# Create a clear train/test split for fine-tuning vs final evaluation.
df = df.sample(frac=1, random_state=SPLIT_RANDOM_SEED).reset_index(drop=True)
n_test = int(len(df) * TEST_SPLIT)

test_df = df.iloc[:n_test].copy().reset_index(drop=True)
train_df = df.iloc[n_test:].copy().reset_index(drop=True)

# Optional development mode to speed up experimentation
if DEV_MODE:
    train_df = train_df.head(DEV_TRAIN_SAMPLES).copy().reset_index(drop=True)
    test_df = test_df.head(DEV_TEST_SAMPLES).copy().reset_index(drop=True)
    print("DEV MODE ACTIVE")

print(f"Train samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

def build_multilabel_target(label_string: str, pathologies: list[str]) -> torch.Tensor:
    """Convert NIH label string into a multi-label target vector."""
    target = torch.zeros(len(pathologies), dtype=torch.float32)
    labels = [label.strip() for label in str(label_string).split("|")]

    for idx, pathology in enumerate(pathologies):
        if pathology and pathology in labels:
            target[idx] = 1.0

    return target

# Load pretrained models for side-by-side comparison
model_configs = {
    "baseline_all": "densenet121-res224-all",
    "nih_only": "densenet121-res224-nih",
}

models = {}
for model_name, weights_name in model_configs.items():
    loaded_model = xrv.models.DenseNet(weights=weights_name)
    loaded_model.eval()
    models[model_name] = {
        "model": loaded_model,
        "pathologies": loaded_model.pathologies,
        "gradcam_dir": MODEL_OUTPUTS_DIR / model_name / "gradcam",
        "preds_csv_path": MODEL_OUTPUTS_DIR / model_name / "preds.csv",
    }
    models[model_name]["gradcam_dir"].mkdir(parents=True, exist_ok=True)

 # Preprocessing for grayscale chest X-rays
resize_transform = T.Resize((224, 224))
train_augment_transform = T.RandomAffine(
    degrees=AUG_ROTATION_DEGREES,
    translate=(AUG_TRANSLATE, AUG_TRANSLATE),
    scale=(AUG_SCALE_MIN, AUG_SCALE_MAX),
    interpolation=InterpolationMode.BILINEAR,
    fill=0,
)

# Storage for Grad-CAM hooks
activations = None
gradients = None


def forward_hook(_module, _inputs, output):
    global activations, gradients
    activations = output
    gradients = None

    if output.requires_grad:
        output.retain_grad()

        def _save_grad(grad):
            global gradients
            gradients = grad.detach()

        output.register_hook(_save_grad)


def register_gradcam_hook(current_model):
    """Register a forward hook for the currently active model."""
    return current_model.features.register_forward_hook(forward_hook)


def load_xray(image_path: Path, apply_augmentation: bool = False):
    """Load a chest X-ray and apply simple, consistent preprocessing."""
    img = Image.open(image_path).convert("L")
    img_array = np.array(img, dtype=np.float32)

    # 1) Remove a small outer border to reduce markers and edge artifacts.
    h, w = img_array.shape
    trim_y = int(h * BORDER_TRIM_FRACTION)
    trim_x = int(w * BORDER_TRIM_FRACTION)
    if trim_y > 0 and trim_x > 0 and (h - 2 * trim_y) > 32 and (w - 2 * trim_x) > 32:
        img_array = img_array[trim_y:h - trim_y, trim_x:w - trim_x]

    # 2) Robust intensity clipping and rescaling to [0, 255].
    low = np.percentile(img_array, INTENSITY_LOW_PCT)
    high = np.percentile(img_array, INTENSITY_HIGH_PCT)
    if high > low:
        img_array = np.clip(img_array, low, high)
        img_array = (img_array - low) / (high - low)
    else:
        img_array = img_array / 255.0
    img_array = (img_array * 255.0).astype(np.float32)

    # Keep a copy of the preprocessed image for visualization.
    vis_array = img_array.copy()

    # 3) Preserve aspect ratio by padding to a square before resizing.
    pil_img = Image.fromarray(img_array.astype(np.uint8), mode="L")
    max_side = max(pil_img.size)
    pad_w = max_side - pil_img.size[0]
    pad_h = max_side - pil_img.size[1]
    padding = (
        pad_w // 2,
        pad_h // 2,
        pad_w - (pad_w // 2),
        pad_h - (pad_h // 2),
    )
    pil_img = ImageOps.expand(pil_img, border=padding, fill=0)

    # 4) Mild training-time augmentation.
    if apply_augmentation and AUGMENT_TRAIN_IMAGES:
        pil_img = train_augment_transform(pil_img)

    # 5) TorchXRayVision normalization and final resize.
    xrv_img = xrv.datasets.normalize(np.array(pil_img), 255)
    xrv_img = resize_transform(Image.fromarray(xrv_img.astype(np.float32), mode="F"))
    xrv_img = np.array(xrv_img, dtype=np.float32)

    img_tensor = torch.from_numpy(xrv_img).unsqueeze(0).unsqueeze(0)
    return vis_array, img_tensor
def configure_finetune_parameters(finetune_model: torch.nn.Module):
    """Freeze most layers, but optionally unfreeze the last DenseNet block."""
    for param in finetune_model.parameters():
        param.requires_grad = False

    for param in finetune_model.classifier.parameters():
        param.requires_grad = True

    if TRAIN_LAST_BLOCK:
        if hasattr(finetune_model.features, "denseblock4"):
            for param in finetune_model.features.denseblock4.parameters():
                param.requires_grad = True
        if hasattr(finetune_model.features, "norm5"):
            for param in finetune_model.features.norm5.parameters():
                param.requires_grad = True


def compute_pos_weight(df_subset: pd.DataFrame, pathologies: list[str]) -> torch.Tensor:
    """Compute class-wise positive weights for BCEWithLogitsLoss."""
    targets = []
    for _, row in df_subset.iterrows():
        targets.append(build_multilabel_target(row["Finding Labels"], pathologies))

    if not targets:
        return torch.ones(len(pathologies), dtype=torch.float32)

    target_matrix = torch.stack(targets)
    pos_counts = target_matrix.sum(dim=0)
    neg_counts = len(targets) - pos_counts

    pos_weight = torch.ones(len(pathologies), dtype=torch.float32)
    valid_mask = pos_counts > 0
    pos_weight[valid_mask] = neg_counts[valid_mask] / pos_counts[valid_mask]
    pos_weight = torch.clamp(pos_weight, min=1.0, max=20.0)
    return pos_weight

def enable_gradcam_backbone(model: torch.nn.Module):
    """Enable gradients for the backbone during Grad-CAM generation only."""
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    for param in model.features.parameters():
        param.requires_grad = True


def get_top_k_predictions(probs: torch.Tensor, pathologies: list[str], k: int = 3):
    """Return the top‑k non‑empty pathology labels and probabilities."""
    sorted_indices = torch.argsort(probs, descending=True)
    results = []

    for idx in sorted_indices.tolist():
        label = pathologies[idx]
        if not label:
            continue
        results.append((idx, label, float(probs[idx].item())))
        if len(results) == k:
            break

    if not results:
        top_idx = int(sorted_indices[0].item())
        results.append((top_idx, pathologies[top_idx], float(probs[top_idx].item())))

    return results


def fine_tune_classification_head(df_subset: pd.DataFrame):
    """Fine-tune only the final classification head on the selected subset."""
    finetune_model = xrv.models.DenseNet(weights=FINETUNE_BASE_WEIGHTS)
    finetune_model.to(DEVICE)
    finetune_model.train()

    configure_finetune_parameters(finetune_model)

    trainable_params = [param for param in finetune_model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=FINETUNE_LR)

    if USE_POS_WEIGHT:
        pos_weight = compute_pos_weight(df_subset, finetune_model.pathologies).to(DEVICE)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print("Using class-balanced BCEWithLogitsLoss with pos_weight.")
    else:
        criterion = torch.nn.BCEWithLogitsLoss()

    all_rows = []
    for _, row in df_subset.iterrows():
        image_name = row["Image Index"]
        img_path = image_paths.get(image_name)
        if img_path is None or not img_path.exists():
            continue

        _, img_tensor = load_xray(img_path, apply_augmentation=True)
        target = build_multilabel_target(row["Finding Labels"], finetune_model.pathologies)
        all_rows.append((img_tensor.to(DEVICE), target.unsqueeze(0).to(DEVICE)))

    history = []
    if not all_rows:
        return finetune_model.eval(), history

    n_val = max(1, int(len(all_rows) * FINETUNE_VAL_SPLIT)) if len(all_rows) >= 10 else 1
    n_val = min(n_val, len(all_rows) - 1) if len(all_rows) > 1 else 0

    val_rows = all_rows[:n_val] if n_val > 0 else []
    train_rows = all_rows[n_val:] if n_val > 0 else all_rows

    best_val_loss = float("inf")
    best_classifier_state = copy.deepcopy(finetune_model.classifier.state_dict())
    patience_counter = 0

    print(f"Fine-tuning samples: train={len(train_rows)}, val={len(val_rows)}")

    for epoch in range(FINETUNE_EPOCHS):
        finetune_model.train()
        epoch_loss = 0.0
        for img_tensor, target in train_rows:
            optimizer.zero_grad()
            logits = finetune_model(img_tensor)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        avg_train_loss = epoch_loss / len(train_rows)

        if val_rows:
            finetune_model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for img_tensor, target in val_rows:
                    logits = finetune_model(img_tensor)
                    loss = criterion(logits, target)
                    val_loss_sum += float(loss.item())
            avg_val_loss = val_loss_sum / len(val_rows)
        else:
            avg_val_loss = avg_train_loss

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        })
        print(
            f"Fine-tuning epoch {epoch + 1}/{FINETUNE_EPOCHS} - "
            f"train_loss: {avg_train_loss:.4f} - val_loss: {avg_val_loss:.4f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_classifier_state = copy.deepcopy(finetune_model.classifier.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= FINETUNE_PATIENCE:
                print(
                    f"Early stopping triggered after epoch {epoch + 1}. "
                    f"Best val_loss: {best_val_loss:.4f}"
                )
                break

    finetune_model.classifier.load_state_dict(best_classifier_state)
    finetune_model.eval()
    return finetune_model, history


def make_gradcam_overlay(image_array: np.ndarray, heatmap: np.ndarray, save_path: Path, title: str):
    """Overlay Grad-CAM heatmap on top of the original X-ray and save it."""
    plt.figure(figsize=(6, 6))
    plt.imshow(image_array, cmap="gray")
    plt.imshow(heatmap, cmap="jet", alpha=0.35)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# Create a fine-tuned head model and add it to the comparison pipeline
finetuned_model, finetune_history = fine_tune_classification_head(train_df)
models[FINETUNE_MODEL_NAME] = {
    "model": finetuned_model,
    "pathologies": finetuned_model.pathologies,
    "gradcam_dir": MODEL_OUTPUTS_DIR / FINETUNE_MODEL_NAME / "gradcam",
    "preds_csv_path": MODEL_OUTPUTS_DIR / FINETUNE_MODEL_NAME / "preds.csv",
}
models[FINETUNE_MODEL_NAME]["gradcam_dir"].mkdir(parents=True, exist_ok=True)
model_configs[FINETUNE_MODEL_NAME] = f"{FINETUNE_BASE_WEIGHTS}+head_finetuned"

with open(FINETUNE_SUMMARY_PATH, "w", encoding="utf-8") as f:
    f.write("Fine-tuning summary\n")
    f.write(f"Base weights: {FINETUNE_BASE_WEIGHTS}\n")
    f.write(f"Epochs: {FINETUNE_EPOCHS}\n")
    f.write(f"Learning rate: {FINETUNE_LR}\n")
    f.write(f"Validation split: {FINETUNE_VAL_SPLIT}\n")
    f.write(f"Patience: {FINETUNE_PATIENCE}\n")
    f.write(f"Train samples: {len(train_df)}\n")
    f.write(f"Test samples: {len(test_df)}\n")
    f.write(f"Test split: {TEST_SPLIT}\n")
    f.write(f"Train last DenseNet block: {TRAIN_LAST_BLOCK}\n")
    f.write(f"Use pos_weight: {USE_POS_WEIGHT}\n")
    f.write(f"Augment train images: {AUGMENT_TRAIN_IMAGES}\n")
    if finetune_history:
        for item in finetune_history:
            f.write(
                f"Epoch {item['epoch']}: train_loss={item['train_loss']:.6f}, "
                f"val_loss={item['val_loss']:.6f}\n"
            )
    else:
        f.write("No training rows available.\n")

comparison_results = []
max_gradcam_examples = 2 # 8 usually 8 but for testing 2

for model_name, model_bundle in models.items():
    model = model_bundle["model"]
    pathologies = model_bundle["pathologies"]
    gradcam_dir = model_bundle["gradcam_dir"]
    preds_csv_path = model_bundle["preds_csv_path"]

    if model_name == FINETUNE_MODEL_NAME:
        enable_gradcam_backbone(model)
        model.eval()

    results = []
    hook_handle = register_gradcam_hook(model)

    print(f"\nRunning model: {model_name} ({model_configs[model_name]})")

    for idx, row in test_df.iterrows():
        image_name = row["Image Index"]
        gt_label = row["Finding Labels"]
        img_path = image_paths.get(image_name)

        if img_path is None or not img_path.exists():
            print(f"Skipping missing image: {image_name}")
            continue

        image_array, img_tensor = load_xray(img_path)
        img_tensor = img_tensor.to(DEVICE)

        # Forward pass for prediction
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.sigmoid(logits).squeeze(0).cpu()

        top_k = get_top_k_predictions(probs, pathologies, k=3)
        top_idx, top_label, top_prob = top_k[0]

        result_row = {
            "model_name": model_name,
            "model_weights": model_configs[model_name],
            "image": image_name,
            "gt_labels": gt_label,
            "top_pred_label": top_label,
            "top_pred_prob": round(top_prob, 4),
            "top3_labels": "|".join([label for _, label, _ in top_k]),
            "top3_probs": "|".join([f"{prob:.4f}" for _, _, prob in top_k]),
        }
        results.append(result_row)
        comparison_results.append(result_row)

        # Generate Grad-CAM for the first examples of each model
        if idx < max_gradcam_examples:
            model.zero_grad()
            img_tensor_gradcam = img_tensor.clone().detach().requires_grad_(True)
            logits_for_gradcam = model(img_tensor_gradcam)
            target_score = logits_for_gradcam[0, top_idx]
            target_score.backward()

            if activations is None or gradients is None:
                print(f"Grad-CAM hooks failed for {image_name} using {model_name}")
                continue

            # Grad-CAM: channel-wise importance weights
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activations.detach()).sum(dim=1).squeeze(0)
            cam = torch.relu(cam)

            if torch.max(cam) > 0:
                cam = cam / torch.max(cam)

            cam = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=(image_array.shape[0], image_array.shape[1]),
                mode="bilinear",
                align_corners=False,
            ).squeeze()

            heatmap = cam.cpu().numpy()
            heatmap = np.clip(heatmap, 0, 1)

            save_name = f"{Path(image_name).stem}_{top_label.replace(' ', '_')}.png"
            save_path = gradcam_dir / save_name
            title = (
                f"{model_name} | {image_name} | GT: {gt_label} | "
                f"Pred: {top_label} ({top_prob:.2f})"
            )
            make_gradcam_overlay(image_array, heatmap, save_path, title)

            print(f"Saved Grad-CAM: {save_path}")

    hook_handle.remove()

    preds_df = pd.DataFrame(results)
    preds_df.to_csv(preds_csv_path, index=False)
    print(f"Saved predictions to: {preds_csv_path}")
    print(f"Saved Grad-CAM overlays to: {gradcam_dir}")

comparison_df = pd.DataFrame(comparison_results)
comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
print(f"\nSaved combined comparison table to: {COMPARISON_CSV_PATH}")
print(f"Saved fine-tuning summary to: {FINETUNE_SUMMARY_PATH}")