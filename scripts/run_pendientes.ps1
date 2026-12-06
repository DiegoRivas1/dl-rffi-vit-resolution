# Comandos pendientes para uniformar a 5 semillas (generado por scripts/make_seed_configs.py)

# 1) Escenario B: semillas 45 y 46
python -m scripts.train --config configs/experiments/f4_vit_multi_r64_s45.yaml
python -m scripts.train --config configs/experiments/f4_vit_multi_r64_s46.yaml
python -m scripts.train --config configs/experiments/f4_msvit_multi_r64_s45.yaml
python -m scripts.train --config configs/experiments/f4_msvit_multi_r64_s46.yaml

# 2) Control por resolución (escenario A): semillas 43-46
python -m scripts.train --config configs/experiments/f1c_vit_train_r32x32_s43.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r32x32_s44.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r32x32_s45.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r32x32_s46.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r96x64_s43.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r96x64_s44.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r96x64_s45.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r96x64_s46.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r128x128_s43.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r128x128_s44.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r128x128_s45.yaml
python -m scripts.train --config configs/experiments/f1c_vit_train_r128x128_s46.yaml

# 3) Fine-tuning (escenario A): semillas 43-46, desde el ViT base de la misma semilla
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r32x32_s43.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r32x32_s44.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r32x32_s45.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r32x32_s46.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r96x64_s43.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r96x64_s44.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r96x64_s45.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r96x64_s46.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r128x128_s43.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r128x128_s44.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r128x128_s45.yaml
python -m scripts.finetune --config configs/experiments/f2_vit_ft_r128x128_s46.yaml

# 4) Evaluaciones (tras 1-3; las de 5 semillas del escenario B requieren el paso 1)
python -m scripts.check_split_leakage --config configs/preprocess/manysig_eq1.yaml
python -m scripts.check_split_leakage --config configs/preprocess/manysig_eq1_multi.yaml --out figures/comparison/split_leakage_B.json
python -m scripts.eval_scaled_patch --pi --runs f1_vit_base_r64 f1_vit_base_r64_s43 f1_vit_base_r64_s44 f1_vit_base_r64_s45 f1_vit_base_r64_s46
python -m scripts.eval_scaled_patch --pi --runs f4_vit_multi_r64 f4_vit_multi_r64_s43 f4_vit_multi_r64_s44 f4_vit_multi_r64_s45 f4_vit_multi_r64_s46
python -m scripts.eval_scaled_patch --runs f4_msvit_multi_r64 f4_msvit_multi_r64_s43 f4_msvit_multi_r64_s44 f4_msvit_multi_r64_s45 f4_msvit_multi_r64_s46
python -m scripts.eval_patch_ablation --runs f1_vit_base_r64 f1_vit_base_r64_s43 f1_vit_base_r64_s44 f1_vit_base_r64_s45 f1_vit_base_r64_s46
python -m scripts.eval_patch_ablation --runs f4_vit_multi_r64 f4_vit_multi_r64_s43 f4_vit_multi_r64_s44 f4_vit_multi_r64_s45 f4_vit_multi_r64_s46
python -m scripts.eval_window_sweep --runs f4_vit_multi_r64 f4_vit_multi_r64_s43 f4_vit_multi_r64_s44 f4_vit_multi_r64_s45 f4_vit_multi_r64_s46 f4_msvit_multi_r64 f4_msvit_multi_r64_s43 f4_msvit_multi_r64_s44 f4_msvit_multi_r64_s45 f4_msvit_multi_r64_s46
python -m scripts.plot_confusion_main
python -m scripts.benchmark_cost
