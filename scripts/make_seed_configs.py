"""Genera los configs de semillas que faltan para uniformar a 5 semillas (42-46) y el script de ejecución.

Crea: f4_{vit,msvit}_multi_r64_s45/_s46 · f1c_vit_train_{r32x32,r96x64,r128x128}_s43..s46 · f2_vit_ft_*_s43..s46
(el fine-tuning de la semilla N parte del ViT base de la misma semilla: f1_vit_base_r64_sN).
Escribe scripts/run_pendientes.ps1 con todos los comandos en orden.

    python -m scripts.make_seed_configs
"""
import re
from pathlib import Path

D = Path("configs/experiments")
SEEDS = [43, 44, 45, 46]


def clone(src, name, seed, extra=None):
    t = (D / f"{src}.yaml").read_text(encoding="utf-8-sig")
    t = re.sub(r"(\n  name: )\S+", rf"\g<1>{name}", t, count=1)
    t = re.sub(r"(\n  seed: )\d+", rf"\g<1>{seed}", t, count=1)
    if extra:
        t = extra(t)
    (D / f"{name}.yaml").write_text(t, encoding="utf-8")
    return name


def main():
    cmds = ["# Comandos pendientes para uniformar a 5 semillas (generado por scripts/make_seed_configs.py)", ""]
    cmds.append("# 1) Escenario B: semillas 45 y 46")
    for base in ("f4_vit_multi_r64", "f4_msvit_multi_r64"):
        for s in (45, 46):
            n = clone(base, f"{base}_s{s}", s)
            cmds.append(f"python -m scripts.train --config configs/experiments/{n}.yaml")
    cmds += ["", "# 2) Control por resolución (escenario A): semillas 43-46"]
    for r in ("r32x32", "r96x64", "r128x128"):
        for s in SEEDS:
            n = clone(f"f1c_vit_train_{r}", f"f1c_vit_train_{r}_s{s}", s)
            cmds.append(f"python -m scripts.train --config configs/experiments/{n}.yaml")
    cmds += ["", "# 3) Fine-tuning (escenario A): semillas 43-46, desde el ViT base de la misma semilla"]
    for r in ("r32x32", "r96x64", "r128x128"):
        for s in SEEDS:
            n = clone(f"f2_vit_ft_{r}", f"f2_vit_ft_{r}_s{s}", s,
                      extra=lambda t, s=s: re.sub(r"(source_run: )\S+", rf"\g<1>f1_vit_base_r64_s{s}", t))
            cmds.append(f"python -m scripts.finetune --config configs/experiments/{n}.yaml")
    A = " ".join(["f1_vit_base_r64"] + [f"f1_vit_base_r64_s{s}" for s in range(43, 47)])
    B = " ".join(["f4_vit_multi_r64"] + [f"f4_vit_multi_r64_s{s}" for s in range(43, 47)])
    BM = " ".join(["f4_msvit_multi_r64"] + [f"f4_msvit_multi_r64_s{s}" for s in range(43, 47)])
    cmds += ["", "# 4) Evaluaciones (tras 1-3; las de 5 semillas del escenario B requieren el paso 1)",
             "python -m scripts.check_split_leakage --config configs/preprocess/manysig_eq1.yaml",
             "python -m scripts.check_split_leakage --config configs/preprocess/manysig_eq1_multi.yaml --out figures/comparison/split_leakage_B.json",
             f"python -m scripts.eval_scaled_patch --pi --runs {A}",
             f"python -m scripts.eval_scaled_patch --pi --runs {B}",
             f"python -m scripts.eval_scaled_patch --runs {BM}",
             f"python -m scripts.eval_patch_ablation --runs {A}",
             f"python -m scripts.eval_patch_ablation --runs {B}",
             f"python -m scripts.eval_window_sweep --runs {B} {BM}",
             "python -m scripts.plot_confusion_main",
             "python -m scripts.benchmark_cost"]
    Path("scripts/run_pendientes.ps1").write_text("\n".join(cmds) + "\n", encoding="utf-8")
    print(f"{sum(c.startswith('python') for c in cmds)} comandos en scripts/run_pendientes.ps1")


if __name__ == "__main__":
    main()
