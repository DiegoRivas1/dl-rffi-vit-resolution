"""Comparación aislada del reescalado DCT del núcleo de parche con PI-resize (FlexiViT) y remuestreo bilineal.
Uso: python -m scripts.compare_patch_resize   (imprime el error relativo del token por resolución)."""
import sys, math, torch, torch.nn.functional as F
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from src.models.patch_scale import rescale_patch_kernel

from src.models.patch_scale import pi_resize_patch_kernel as pi_resize

def vanilla(w, patch):
    return F.interpolate(w, size=patch, mode="bilinear", align_corners=False)

def vanilla_norm(w, patch):
    return vanilla(w, patch) * (8 * 8) / (patch[0] * patch[1])

torch.manual_seed(0)
res = {}
for trial in range(20):
    w = torch.randn(32, 1, 8, 8)
    smooth = F.interpolate(torch.randn(16, 1, 16, 16), size=(64, 64), mode="bicubic")
    ref = F.conv2d(smooth, w, stride=8)
    for hw in [(32, 32), (96, 64), (128, 128), (64, 128), (128, 64)]:
        up = F.interpolate(smooth, size=hw, mode="bilinear", align_corners=False, antialias=hw[0] < 64 or hw[1] < 64)
        pt = (8 * hw[0] // 64, 8 * hw[1] // 64)
        for name, fn in [("DCT (propuesto)", rescale_patch_kernel), ("PI-resize bilineal", pi_resize),
                         ("bilineal sin corregir", vanilla), ("bilineal con norma", vanilla_norm)]:
            tok = F.conv2d(up, fn(w, pt), stride=pt)
            e = ((tok - ref).norm() / ref.norm()).item()
            res.setdefault((hw, name), []).append(e)
names = ["DCT (propuesto)", "PI-resize bilineal", "bilineal sin corregir", "bilineal con norma"]
print("hw," + ",".join(names))
for hw in [(32, 32), (96, 64), (128, 128), (64, 128), (128, 64)]:
    print(hw, ",".join(f"{sum(res[(hw, n)]) / len(res[(hw, n)]):.3f}" for n in names))
