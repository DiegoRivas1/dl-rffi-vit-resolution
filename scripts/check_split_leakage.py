"""Verifica la independencia de las particiones train/val/test a nivel de señal I/Q.

Para cada par de particiones (train-val, train-test, val-test) informa:
  - duplicados exactos (mismos bytes I/Q) entre particiones y dentro de cada una;
  - similitud coseno máxima de cada señal de la partición B con las de la partición A del MISMO transmisor
    (señales I/Q aplanadas y normalizadas a norma 1): cuantiles y fracción por encima de los umbrales.
Como referencia, la misma estadística dentro de train (cada señal contra las demás de train, excluyéndose a sí misma).
Un solapamiento real se vería como duplicados exactos o como una cola de similitud cercana a 1 muy superior a la referencia.

    python -m scripts.check_split_leakage --config configs/preprocess/manysig_eq1.yaml
    python -m scripts.check_split_leakage --selftest      # prueba sintética (sin datos)
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def flat_unit(iq):
    x = np.asarray(iq)
    x = np.concatenate([x.real, x.imag], axis=-1) if np.iscomplexobj(x) else x.reshape(len(x), -1)
    x = x.reshape(len(x), -1).astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def max_cosine(a, b, ya, yb, exclude_self=False, chunk=1024, other_class=False):
    """Para cada fila de b, similitud máxima con filas de a del mismo transmisor (o de otros transmisores si other_class)."""
    out = np.full(len(b), -1.0, dtype=np.float32)
    for c in np.unique(yb):
        ib = np.where(yb == c)[0]
        ia = np.where(ya != c)[0] if other_class else np.where(ya == c)[0]
        if len(ia) == 0:
            continue
        for s in range(0, len(ib), chunk):
            sub = ib[s:s + chunk]
            sim = b[sub] @ a[ia].T
            if exclude_self:
                sim[ia[None, :] == sub[:, None]] = -1.0
            out[sub] = sim.max(1)
    return out[out > -1.0]      # descarta señales cuyo transmisor no aparece en la partición A


def exact_hashes(iq):
    return [hashlib.sha1(np.ascontiguousarray(r).tobytes()).hexdigest() for r in iq]


def analyse(iq, y, splits, thresholds=(0.99, 0.999)):
    rep = {"exactos": {}, "similitud": {}}
    H = {k: exact_hashes(iq[v]) for k, v in splits.items()}
    for k, h in H.items():
        rep["exactos"][f"dentro_{k}"] = len(h) - len(set(h))
    keys = list(splits)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            rep["exactos"][f"{a}_vs_{b}"] = len(set(H[a]) & set(H[b]))
    U = {k: flat_unit(iq[v]) for k, v in splits.items()}
    Y = {k: y[v] for k, v in splits.items()}
    def summarize(m):
        d = {f"q{q}": float(np.quantile(m, q / 100)) for q in (50, 90, 99)}
        d["max"] = float(m.max())
        d.update({f">{t}": float((m > t).mean()) for t in thresholds})
        return d
    if "train" in U:
        rep["similitud"]["referencia_train_vs_train"] = summarize(max_cosine(U["train"], U["train"], Y["train"], Y["train"], True))
        # contraste: similitud máxima con señales de OTRO transmisor (si es parecida a la del mismo transmisor, la medida no discrimina)
        rep["similitud"]["contraste_test_vs_train_otro_transmisor"] = summarize(
            max_cosine(U["train"], U[keys[-1]], Y["train"], Y[keys[-1]], other_class=True))
        for k in keys:
            if k != "train":
                rep["similitud"][f"{k}_vs_train"] = summarize(max_cosine(U["train"], U[k], Y["train"], Y[k]))
    return rep


def main():
    if "--selftest" in __import__("sys").argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--selftest", action="store_true", help="solo corre la prueba sintética")
    ap.add_argument("--out", default="figures/comparison/split_leakage.json")
    a = ap.parse_args()
    from src.utils.config import load_config
    from preprocessing.dataset_loader import load_subset
    from preprocessing.splits import load_splits
    from src.training.setup import processed_paths
    pre = load_config(a.config)
    sp, spl = processed_paths(pre)
    subset, splits = load_subset(sp), load_splits(spl)
    rep = analyse(subset["X"], subset["y"], {k: np.asarray(v) for k, v in splits.items() if k in ("train", "val", "test")})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def selftest():
    # prueba en aislado con datos sintéticos: una señal duplicada y otra casi duplicada entre train y test
    rng = np.random.default_rng(0)
    iq = (rng.standard_normal((60, 256)) + 1j * rng.standard_normal((60, 256))).astype(np.complex64)
    y = np.tile(np.arange(6), 10)
    iq[55] = iq[3]; iq[56] = iq[3] + 0.01 * rng.standard_normal(256).astype(np.float32)
    y[55] = y[56] = y[3]
    r = analyse(iq, y, {"train": np.arange(0, 40), "val": np.arange(40, 50), "test": np.arange(50, 60)})
    print(json.dumps(r["exactos"])); print(r["similitud"]["test_vs_train"])
    assert r["exactos"]["train_vs_test"] >= 1 and r["similitud"]["test_vs_train"][">0.99"] >= 0.2
    print("prueba sintética: OK")


if __name__ == "__main__":
    import sys
    selftest() if "--selftest" in sys.argv else main()
