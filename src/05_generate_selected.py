"""
Generate Grad-CAM visualizations ONLY for a few selected images
using the baseline_all model. This avoids rerunning the full
03_predict_and_gradcam pipeline.
"""

from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import torchxrayvision as xrv

# ---------------- PATHS ----------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images_raw"

OUTPUT_DIR = BASE_DIR / "outputs" / "selected_gradcam_baseline_all"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Selected images (correct predictions you identified earlier)
SELECTED_IMAGES = [
    "00009049_003.png",
    "00006736_008.png",
    "00007339_003.png",
    "00007522_003.png",
    "00008262_000.png",
]

# ---------------- MODEL ----------------
print("Loading baseline_all model...")
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.eval()

pathologies = model.pathologies

# ---------------- HELPERS ----------------
def find_image(filename: str):
    """Search recursively for the image file."""
    matches = list(IMAGE_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Image {filename} not found in images_raw")
    return matches[0]


def preprocess_image(img_path):
    """Create a clean display image and a separate model input image."""
    img = Image.open(img_path).convert("L")
    img_array = np.array(img, dtype=np.float32)

    # Clean display version for visualization only
    display_img = cv2.resize(img_array, (224, 224))
    display_img = np.clip(display_img, 0, 255).astype(np.uint8)

    # Separate normalized model input for TorchXRayVision
    model_img = xrv.datasets.normalize(img_array, 255)
    model_img = cv2.resize(model_img, (224, 224)).astype(np.float32)
    model_img = model_img[None, :, :]

    tensor = torch.from_numpy(model_img).unsqueeze(0).float()
    return tensor, display_img


# ---------------- GRADCAM ----------------
features = None
grads = None


def forward_hook(module, inp, output):
    global features
    features = output
    output.register_hook(lambda grad: _store_grads(grad))


def _store_grads(grad):
    global grads
    grads = grad


# Hook the full feature extractor, matching the working approach from the main script.
layer = model.features
hook_handle = layer.register_forward_hook(forward_hook)


# ---------------- PROCESS IMAGES ----------------
for image_name in SELECTED_IMAGES:

    print(f"Processing {image_name}")

    img_path = find_image(image_name)

    img_tensor, display_img = preprocess_image(img_path)

    img_tensor = img_tensor.clone().detach().requires_grad_(True)

    logits = model(img_tensor)
    probs = torch.sigmoid(logits)

    top_idx = int(probs.argmax().item())
    top_prob = probs[0, top_idx].item()
    top_label = pathologies[top_idx]

    model.zero_grad()
    logits[0, top_idx].backward()

    if features is None or grads is None:
        raise RuntimeError(f"Grad-CAM hooks failed for {image_name}")

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * features).sum(dim=1)

    cam = F.relu(cam)
    cam = cam.squeeze().detach().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    base_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(base_img, 0.6, heatmap, 0.4, 0)

    out_path = OUTPUT_DIR / f"{image_name.replace('.png','')}_{top_label}.png"

    cv2.imwrite(str(out_path), overlay)

    print(f"Saved: {out_path}")

hook_handle.remove()
print("Done.")