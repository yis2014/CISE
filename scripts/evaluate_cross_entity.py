"""Cross-entity transfer evaluation for CISE across multi-entity machine groups (e.g., SMD).

Given a directory containing ``train/*.txt`` (or ``.npy``), ``test/*.txt``, and ``test_label/*.txt``
for multiple machine entities (such as ``machine-1-*``, ``machine-2-*``, ``machine-3-*`` in SMD),
runs leave-one-group-out zero-shot cross-entity evaluation in both offline and online modes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cise import CISE


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    return np.loadtxt(path, delimiter=",")


def load_entities(root: Path) -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    train_dir = root / "train"
    test_dir = root / "test"
    label_dir = root / "test_label"
    entities = []
    for tr_path in sorted(train_dir.glob("*")):
        if tr_path.suffix not in {".txt", ".csv", ".npy"}:
            continue
        name = tr_path.stem
        parts = name.split("-")
        group = f"{parts[0]}-{parts[1]}" if len(parts) >= 2 else "all"
        tr = _load_array(tr_path).astype(np.float32)
        te = _load_array(test_dir / tr_path.name).astype(np.float32)
        lb = _load_array(label_dir / tr_path.name).astype(int).ravel()
        entities.append((name, group, tr, te, lb))
    if not entities:
        raise FileNotFoundError(f"No entity files found under {train_dir}.")
    return entities


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-one-group-out cross-entity evaluation for CISE.")
    parser.add_argument("--smd_dir", type=Path, required=True, help="Path to SMD directory with train/, test/, test_label/.")
    args = parser.parse_args()

    entities = load_entities(args.smd_dir)
    groups = sorted({g for _, g, *_ in entities})
    print(f"Loaded {len(entities)} entities across {len(groups)} groups: {groups}")

    off_aps, on_aps, off_aucs, on_aucs = [], [], [], []
    for held_out in groups:
        src_trains = [tr[: int(0.8 * len(tr))] for _, g, tr, _, _ in entities if g != held_out]
        detector = CISE().fit(src_trains)
        for name, g, _, te, lb in entities:
            if g != held_out:
                continue
            s_off = detector.score(te, causal=False)
            s_on = detector.score(te, causal=True)
            off_aps.append(average_precision_score(lb, s_off))
            on_aps.append(average_precision_score(lb, s_on))
            off_aucs.append(roc_auc_score(lb, s_off))
            on_aucs.append(roc_auc_score(lb, s_on))
            print(f"[{held_out}] {name:14s} | Offline AUC-PR={off_aps[-1]:.4f} | Online AUC-PR={on_aps[-1]:.4f}")

    print("-" * 72)
    print(f"Held-out Cross-Entity Mean Offline : AUC-PR={np.mean(off_aps):.4f}, AUC-ROC={np.mean(off_aucs):.4f}")
    print(f"Held-out Cross-Entity Mean Online  : AUC-PR={np.mean(on_aps):.4f}, AUC-ROC={np.mean(on_aucs):.4f}")


if __name__ == "__main__":
    main()
