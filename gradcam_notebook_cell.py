# ===== Sel tambahan notebook: Grad-CAM untuk gambar BAB 4 =====
# Jalankan setelah sel training/evaluasi. Memakai: best_model, best_arch, results, all_paths,
# all_labels, test_idx, val_transform, DEVICE, LABEL_NAMES dari notebook penelitian.
import numpy as np, torch, torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image

class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self.h = layer.register_forward_hook(self._fwd)
    def _fwd(self, m, i, o):
        self.acts = o.detach(); o.register_hook(lambda g: setattr(self, "grads", g.detach()))
    def remove(self): self.h.remove()
    def __call__(self, x, cls=None):
        self.model.zero_grad(); logits = self.model(x); probs = torch.softmax(logits, 1)
        cls = int(probs.argmax(1)) if cls is None else cls
        logits[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), probs.detach().cpu().numpy()[0], cls

for m in best_model.modules():
    if hasattr(m, "inplace"): m.inplace = False
layer = {"ResNet50": lambda n: n.layer4[-1],
         "EfficientNetB0": lambda n: n.features[-1],
         "VGG16": lambda n: n.features[-2]}[best_arch](best_model)
best_model.eval(); engine = GradCAM(best_model, layer)

r = results[best_arch]; y_true, y_pred = r["y_true"], r["y_pred"]
groups = {"True Positive": (y_true == 1) & (y_pred == 1), "True Negative": (y_true == 0) & (y_pred == 0),
          "False Positive": (y_true == 0) & (y_pred == 1), "False Negative": (y_true == 1) & (y_pred == 0)}
rng = np.random.default_rng(42); N_PER = 2          # jumlah contoh per kelompok
fig, axes = plt.subplots(len(groups) * N_PER, 3, figsize=(8, 2.7 * len(groups) * N_PER))
row = 0
for name, mask in groups.items():
    idxs = np.where(mask)[0]
    pick = rng.choice(idxs, size=min(N_PER, len(idxs)), replace=False) if len(idxs) else []
    for k in pick:
        img = Image.open(all_paths[test_idx][k]).convert("RGB")
        x = val_transform(img).unsqueeze(0).to(DEVICE)
        cam, probs, cls = engine(x)
        base = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255
        heat = cm.jet(cam)[..., :3]
        for a, im, ttl in zip(axes[row], [base, heat, 0.55 * base + 0.45 * heat],
                              [f"{name}\n(asli)", f"Grad-CAM\nP(Malignant)={probs[1]:.2f}", "Overlay"]):
            a.imshow(im); a.set_title(ttl, fontsize=8); a.axis("off")
        row += 1
for a in axes[row:].ravel(): a.axis("off")
plt.tight_layout(); plt.savefig("/kaggle/working/gradcam_contoh.png", dpi=200, bbox_inches="tight"); plt.show()
engine.remove()
