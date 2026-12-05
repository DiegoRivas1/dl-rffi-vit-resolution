"""Costo computacional de ViT y MSViT: parametros, tokens, FLOPs, latencia de inferencia y costo de adaptar la resolucion.

Hardware independiente: parametros, tokens y FLOPs. Dependiente del equipo: latencia (se imprime el dispositivo usado).
Uso:   python -m scripts.benchmark_cost            -> figures/comparison/cost_benchmark.csv
       python -m scripts.benchmark_cost --reps 200 --device cuda
"""
import argparse, csv, platform, statistics, time
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode
from src.models.vit import ViT
from src.models.msvit import MSViT
from src.models.patch_scale import rescale_patch_kernel

RES = {"R32x32": (32, 32), "R64x64": (64, 64), "R96x64": (96, 64), "R128x128": (128, 128)}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def tokens(model_name, hw, scaled):
    H, W = hw
    if model_name == "ViT":
        g = (8, 8) if scaled else (H // 8, W // 8)
        return g[0] * g[1] + 1                                    # + token de clasificacion
    g = (16, 16) if scaled else (H // 4, W // 4)                  # etapa 1 de MSViT (3 etapas, submuestreo x2)
    return g[0] * g[1]


def flops(model, hw):
    x = torch.randn(1, 1, *hw)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops()


def latency_ms(model, hw, batch, reps, device):
    x = torch.randn(batch, 1, *hw, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="figures/comparison/cost_benchmark.csv")
    a = ap.parse_args()
    torch.manual_seed(0)
    models = {"ViT": ViT(6, (64, 64)), "MSViT": MSViT(6)}
    rows = []
    for name, m in models.items():
        m.eval().to(a.device)
        for rn, hw in RES.items():
            for scaled in (False, True):
                m.ref_hw = (64, 64) if scaled else None
                if scaled and hw == (64, 64):
                    continue
                try:
                    fl = flops(m.cpu(), hw)
                    m.to(a.device)
                    l1 = latency_ms(m, hw, 1, a.reps, a.device)
                    l64 = latency_ms(m, hw, 64, max(10, a.reps // 5), a.device)
                except Exception as e:                            # p. ej. entrada no multiplo del parche
                    print(name, rn, scaled, "omitido:", e); continue
                rows.append(dict(model=name, resolution=rn, patch="escalado" if scaled else "fijo",
                                 params_M=round(n_params(m) / 1e6, 3), tokens=tokens(name, hw, scaled),
                                 gflops=round(fl / 1e9, 4), lat_ms_b1=round(l1, 2), lat_ms_b64=round(l64, 2),
                                 device=a.device))
    # costo de reescalar el nucleo del parche (una sola vez por resolucion, sin entrenamiento)
    w = models["ViT"].patch_embed.weight.detach().cpu()
    t = []
    for _ in range(200):
        t0 = time.perf_counter(); rescale_patch_kernel(w, (16, 16)); t.append((time.perf_counter() - t0) * 1000)
    print(f"reescalado del nucleo 8x8 -> 16x16: {statistics.median(t):.3f} ms (mediana, CPU)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"{platform.processor() or platform.machine()} | torch {torch.__version__} | dispositivo: {a.device}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
