"""Fungsi pendukung Grad-CAM yang tidak bergantung pada PyTorch (numpy, PIL, matplotlib)."""
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

IMG_SIZE = 224


def normalize_cam(cam):
    """Skala peta aktivasi ke rentang 0-1."""
    cam = np.asarray(cam, dtype=np.float32)
    rng = cam.max() - cam.min()
    return (cam - cam.min()) / (rng + 1e-8)


def overlay_heatmap(img, cam, alpha=0.45):
    """Tumpuk heatmap Grad-CAM di atas citra.

    img   : PIL.Image (ukuran bebas, akan di-resize ke 224x224)
    cam   : array 2D 0-1 berukuran 224x224
    return: (overlay uint8, heatmap uint8)
    """
    base = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    heat = cm.jet(normalize_cam(cam))[..., :3].astype(np.float32)
    out = (1.0 - alpha) * base + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), (heat * 255).astype(np.uint8)
