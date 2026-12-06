"""Matrices de confusión de los experimentos principales: parche fijo vs escalado, en cada nivel de cambio de resolución.

Por defecto, un run por modelo y escenario (semilla 42). Guarda un PNG por condición y un CSV con las matrices y el F1 macro.

    python -m scripts.plot_confusion_main
    python -m scripts.plot_confusion_main --runs f1_vit_base_r64 f4_vit_multi_r64
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import TensorDataset

from scripts.eval_resize import resize_batch
from src.evaluation.eval_resolutions import predict, _confmat_fig
from src.evaluation.metrics import compute_metrics
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.training.data import build_dataset, make_loader, res_hw
from src.training.setup import load_all
from src.utils.config import load_config

DEFAULT_RUNS = ["f1_vit_base_r64", "f3_msvit_base_r64", "f4_vit_multi_r64", "f4_msvit_multi_r64"]
TARGETS = ["R32x32", "R128x128"]


def run_one(run, runs_dir, out_dir, device):
    run_dir = Path(runs_dir) / run
    cfg = load_config(run_dir / "config_snapshot.yaml")
    pre, subset, splits = load_all(cfg)
    names = list(subset["tx_names"]); n_cls = len(names)
    r_tr = cfg.resolution.train
    hw_tr = tuple(res_hw(pre.resolutions[r_tr], pre.stft.signal_len))
    model = build_model(cfg.model, n_cls, hw_tr)
    model.load_state_dict(load_checkpoint(run_dir / "checkpoints" / "best.pt", device)["model"])
    model.to(device).eval()
    stft = lambda res: build_dataset(subset, splits["test"], res, pre.stft, device).tensors
    X_tr, Y = stft(pre.resolutions[r_tr])
    cases = [("R64x64", "referencia", hw_tr, lambda: X_tr)]
    for r in TARGETS:
        hw = tuple(res_hw(pre.resolutions[r], pre.stft.signal_len))
        cases.append((r, "N1_redimensionada", hw, lambda h=hw: resize_batch(X_tr, h, "bilinear", True)))
        cases.append((r, "N3_regenerada", hw, lambda r=r: stft(pre.resolutions[r])[0]))
    for rn, res in (pre.get("resolutions_fixed_window") or {}).items():
        if rn.split("_", 1)[-1] in TARGETS:
            cases.append((rn.split("_", 1)[-1], "N2_ventana_fija", tuple(res_hw(res, pre.stft.signal_len)), lambda r=res: stft(r)[0]))
    rows = []
    for rlabel, level, hw, make in cases:
        X = make()
        for patch, ref in (("fijo", None), ("escalado", hw_tr)):
            if level == "referencia" and patch == "escalado":
                continue
            model.ref_hw = ref
            yt, yp = predict(model, make_loader(TensorDataset(X, Y), 256, False), device)
            m = compute_metrics(yt, yp, n_cls)
            tag = f"{run}__{level}__{rlabel}__{patch}"
            _confmat_fig(m["confusion"], names, f"{run} | {level} {rlabel} | parche {patch}\nacc={m['accuracy']:.3f}  F1 macro={m['f1_macro']:.3f}",
                         out_dir / f"{tag}.png")
            rows.append({"run": run, "nivel": level, "R_test": rlabel, "parche": patch, "accuracy": m["accuracy"],
                         "f1_macro": m["f1_macro"], "confusion": m["confusion"].tolist()})
            print(f"  {tag}: acc={m['accuracy']:.3f} f1={m['f1_macro']:.3f}")
    model.ref_hw = None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path("figures/confusion"); out.mkdir(parents=True, exist_ok=True)
    rows = [r for run in a.runs for r in run_one(run, a.runs_dir, out, device)]
    pd.DataFrame(rows).to_csv(out / "confusion_main.csv", index=False)
    print("\nguardado en", out)


if __name__ == "__main__":
    main()
