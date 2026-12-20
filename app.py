"""
Aplikasi Streamlit: klasifikasi melanoma (Benign / Malignant) dengan interpretasi Grad-CAM.

Jalankan:   streamlit run app.py
Struktur:   app.py, heatmap_utils.py, requirements.txt, models/model_<ARSITEKTUR>.pth
Catatan:    struktur classifier pada build_model() harus sama dengan yang dipakai saat pelatihan.
"""
import os
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from heatmap_utils import overlay_heatmap, IMG_SIZE

LABELS = ["Benign", "Malignant"]
ARCHS = ["VGG16", "ResNet50", "EfficientNetB0"]   # VGG16 = model terbaik (±110 MB, wajib Git LFS)
MODEL_DIR = "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PREPROCESS = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _head(in_features, num_classes=2):
    """Classifier head 3 lapis, identik dengan build_classifier_head() di notebook pelatihan."""
    return nn.Sequential(
        nn.Dropout(0.4), nn.Linear(in_features, 512), nn.BatchNorm1d(512), nn.ReLU(),
        nn.Dropout(0.3), nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(),
        nn.Linear(128, num_classes))


def build_model(arch):
    """Susun arsitektur yang sama dengan notebook pelatihan (tanpa mengunduh bobot ImageNet)."""
    if arch == "ResNet50":
        m = models.resnet50(weights=None)
        m.fc = _head(m.fc.in_features)
        target = lambda net: net.layer4[-1]
    elif arch == "EfficientNetB0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = _head(m.classifier[1].in_features)
        target = lambda net: net.features[-1]
    elif arch == "VGG16":
        m = models.vgg16(weights=None)
        m.classifier = _head(m.classifier[0].in_features)   # seluruh classifier diganti (25088 -> 512 -> 128 -> 2)
        target = lambda net: net.features[-2]   # ReLU setelah konvolusi terakhir
    else:
        raise ValueError(arch)
    for mod in m.modules():                    # in-place op mengganggu hook gradien
        if hasattr(mod, "inplace"):
            mod.inplace = False
    return m, target


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) pada satu lapisan konvolusi target."""

    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        self._hook = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.acts = output.detach()
        output.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def remove(self):
        self._hook.remove()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(probs.argmax(dim=1))
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)          # alpha_k
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))   # ReLU(sum_k alpha_k A^k)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), probs.detach().cpu().numpy()[0], class_idx


@st.cache_resource(show_spinner="Memuat model...")
def load_model(arch, weight_path):
    model, target = build_model(arch)
    state = torch.load(weight_path, map_location=DEVICE, weights_only=True)   # aman untuk berkas unggahan
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, target


def find_weights(arch):
    for name in (f"model_terbaik_{arch}.pth", f"model_{arch}.pth"):
        path = os.path.join(MODEL_DIR, name)
        if os.path.isfile(path):
            return path
    return None


def show(img, caption):
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:                                   # Streamlit versi lama
        st.image(img, caption=caption, use_column_width=True)


# ----------------------------------------------------------------- antarmuka
st.set_page_config(page_title="Klasifikasi Melanoma + Grad-CAM", layout="wide")
st.title("Klasifikasi Melanoma pada Citra Dermoskopik")
st.caption("CNN dengan transfer learning dan fine-tuning dua tahap. Penjelasan keputusan menggunakan Grad-CAM.")

st.sidebar.header("Pengaturan")
arch = st.sidebar.selectbox("Arsitektur model", ARCHS, index=0)
target_choice = st.sidebar.radio("Kelas target Grad-CAM", ["Kelas prediksi", "Benign", "Malignant"])
alpha = st.sidebar.slider("Transparansi heatmap", 0.1, 0.9, 0.45, 0.05)

weight_path = find_weights(arch)
if weight_path is None:
    up = st.sidebar.file_uploader("Berkas bobot (.pth)", type=["pth"])
    if up is not None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        weight_path = os.path.join(MODEL_DIR, f"model_{arch}.pth")
        with open(weight_path, "wb") as f:
            f.write(up.getbuffer())
if weight_path is None:
    st.warning(f"Berkas bobot untuk {arch} belum ditemukan di folder '{MODEL_DIR}/'. "
               "Letakkan model_terbaik_<arsitektur>.pth di folder tersebut atau unggah lewat sidebar.")
    st.stop()

file = st.file_uploader("Unggah citra dermoskopik (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Unggah satu citra dermoskopik untuk memulai klasifikasi.")
    st.stop()

try:
    image = Image.open(file).convert("RGB")
except Exception:
    st.error("Berkas tidak dapat dibaca sebagai citra. Gunakan format JPG, JPEG, atau PNG.")
    st.stop()

model, target = load_model(arch, weight_path)
cam_engine = GradCAM(model, target(model))
x = PREPROCESS(image).unsqueeze(0).to(DEVICE)
idx = None if target_choice == "Kelas prediksi" else LABELS.index(target_choice)
try:
    cam, probs, cls = cam_engine(x, idx)
finally:
    cam_engine.remove()

pred = int(np.argmax(probs))
overlay, heat = overlay_heatmap(image, cam, alpha)

c1, c2, c3 = st.columns(3)
with c1:
    show(image.resize((IMG_SIZE, IMG_SIZE)), "Citra masukan")
with c2:
    show(heat, f"Heatmap Grad-CAM (kelas: {LABELS[cls]})")
with c3:
    show(overlay, "Overlay")

st.subheader(f"Prediksi: {LABELS[pred]}")
m1, m2 = st.columns(2)
m1.metric("Probabilitas Benign", f"{probs[0] * 100:.1f}%")
m2.metric("Probabilitas Malignant", f"{probs[1] * 100:.1f}%")
st.bar_chart({"Probabilitas": {LABELS[0]: float(probs[0]), LABELS[1]: float(probs[1])}})

st.caption("Area berwarna hangat (merah-kuning) adalah bagian citra yang paling memengaruhi keputusan model.")
st.warning("Aplikasi ini hanya alat bantu skrining awal dan bukan pengganti diagnosis dokter spesialis kulit.")
