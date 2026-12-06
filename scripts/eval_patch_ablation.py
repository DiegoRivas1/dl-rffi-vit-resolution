"""Ablación (solo evaluación, sin reentrenar): ¿pesa más el tamaño del parche o la correspondencia token--pos_embed?

Al escalar el parche cambian a la vez (a) el tamaño del parche y (b) la rejilla de tokens, es decir, la relación entre cada
token y su embedding posicional. Se separan con dos variantes de evaluación del ViT, solo en ampliación (ver ViT._tokens_ablation):

  fijo     : parche 8x8; rejilla crece; pos_embed interpolado            (referencia, comportamiento original)
  escalado : parche escalado (DCT); rejilla de entrenamiento; sin interpolar (método propuesto)
  pool     : parche 8x8 FIJO + agrupación media de tokens a la rejilla de entrenamiento (pos_embed sin interpolar)
             -> (b) corregido, (a) no. Si recupera, el desajuste token--pos_embed pesa; si sigue en el azar, pesa el tamaño del parche.
  dense    : parche ESCALADO con paso 8 (rejilla grande, pos_embed interpolado)
             -> (a) corregido, (b) no. Si recupera, el tamaño del parche pesa y la interpolación del pos_embed es inocua.

    python -m scripts.eval_patch_ablation --runs f1_vit_base_r64 f1_vit_base_r64_s43 f1_vit_base_r64_s44 f1_vit_base_r64_s45 f1_vit_base_r64_s46
    python -m scripts.eval_patch_ablation --runs f4_vit_multi_r64 f4_vit_multi_r64_s43 f4_vit_multi_r64_s44
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import TensorDataset

from scripts.eval_resize import resize_batch
from src.evaluation.eval_resolutions import predict
from src.evaluation.metrics import compute_metrics
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.training.data import build_dataset, make_loader, res_hw
from src.training.setup import load_all
from src.utils.config import load_config

REGEN, FIXED = "STFT regenerada (ventana = n_fft)", "STFT de ventana fija"
UP = ["R96x64", "R128x128"]                 # ampliación en N1 y N3
UP_FIXED = ["R96x64", "R128x128", "R128x64", "R64x128"]
VARIANTS = [("fijo", None, None), ("escalado", True, None), ("pool", True, "pool"), ("dense", True, "dense")]


def eval_run(run, runs_dir, mode, device):
    run_dir = Path(runs_dir) / run
    cfg = load_config(run_dir / "config_snapshot.yaml")
    if cfg.model.type != "vit":
        print(f"  {run}: omitido (la ablación solo aplica al ViT)")
        return pd.DataFrame()
    pre, subset, splits = load_all(cfg)
    n_cls = len(subset["tx_names"])
    r_tr = cfg.resolution.train
    hw_tr = tuple(res_hw(pre.resolutions[r_tr], pre.stft.signal_len))
    model = build_model(cfg.model, n_cls, hw_tr)
    model.load_state_dict(load_checkpoint(run_dir / "checkpoints" / "best.pt", device)["model"])
    model.to(device).eval()

    def stft(res):
        return build_dataset(subset, splits["test"], res, pre.stft, device).tensors

    X_tr, Y = stft(pre.resolutions[r_tr])
    cases = []
    for rname in UP:
        hw = tuple(res_hw(pre.resolutions[rname], pre.stft.signal_len))
        cases.append((rname, hw, f"redimensionada ({mode})", lambda h=hw: resize_batch(X_tr, h, mode, True)))
        cases.append((rname, hw, REGEN, lambda r=rname: stft(pre.resolutions[r])[0]))
    for rname, res in (pre.get("resolutions_fixed_window") or {}).items():
        label = rname.split("_", 1)[-1]
        if label in UP_FIXED:
            hw = tuple(res_hw(res, pre.stft.signal_len))
            cases.append((label, hw, FIXED, lambda r=res: stft(r)[0]))

    rows = []
    for label, hw, in_name, make in cases:
        X = make()
        for name, use_ref, ab in VARIANTS:
            model.ref_hw = hw_tr if use_ref else None
            model.ablation = ab
            try:
                yt, yp = predict(model, make_loader(TensorDataset(X, Y), 256, False), device)
            except ValueError as e:
                print(f"  {run} | {label} | {in_name} | {name}: no aplica ({e})")
                continue
            m = compute_metrics(yt, yp, n_cls)
            rows.append({"experiment": run, "model": "vit", "seed": cfg.experiment.seed, "R_train": r_tr, "R_test": label,
                         "H": hw[0], "W": hw[1], "entrada": in_name, "variante": name,
                         "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]})
            print(f"  {run:>24} | {label:>9} | {in_name:<34} | {name:<8}: acc={m['accuracy']:.4f}")
    model.ref_hw, model.ablation = None, None
    df = pd.DataFrame(rows)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    df.to_csv(run_dir / "metrics" / f"eval_patch_ablation_{mode}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--mode", default="bilinear", choices=["bilinear", "bicubic", "nearest"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    df = pd.concat([eval_run(r, a.runs_dir, a.mode, device) for r in a.runs], ignore_index=True)
    g = df.groupby(["entrada", "R_test", "variante"], sort=False)[["accuracy", "f1_macro"]].agg(["mean", "std", "count"]).round(4)
    out = Path("figures/comparison"); out.mkdir(parents=True, exist_ok=True)
    path = out / f"patch_ablation__summary__mode-{a.mode}_n_runs-{df['experiment'].nunique()}.csv"
    g.to_csv(path)
    print("\nRESUMEN (media, desv., n):\n", g.to_string(), "\n\ntabla:", path)


if __name__ == "__main__":
    main()
