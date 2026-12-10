"""Rerun the calibration-only analysis from saved model probabilities.

    python scripts/reproduce_from_probabilities.py results/probabilities_<stamp>.npz
    python scripts/reproduce_from_probabilities.py <npz> --out results/reproduced.json

The ``.npz`` file is written by section 5.1 of ``multilabel_crc_ecg.ipynb``.
No neural-network training and no raw ECG data are needed. The script uses the
``crc`` package:

* ``LegacyHoeffdingCRC`` gives the conservative reference (safeguard)
  thresholds;
* ``MultiLabelCRC`` gives simultaneous exact-binomial RCPS with
  ``delta = 0.05 / 9`` over the nine FNR-controlled classes, with and without
  the safeguard;
* uniform standard CP (``alpha = 0.10``) is the conventional comparator.

NORM (PTB-XL) and Normal (Chapman) are descriptive and not FNR-controlled.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crc import (  # noqa: E402
    LegacyHoeffdingCRC,
    MultiLabelCRC,
    baseline_standard_cp_multilabel,
)

DESCRIPTIVE_CLASSES = {"NORM", "Normal"}
FAMILY_SIZE = 9
CONFIDENCE = 0.95


def analyse_dataset(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    classes: Sequence[str],
    alphas: Sequence[float],
):
    """Return (results dict, guarded model) for one dataset."""
    class_alphas = {k: float(alpha) for k, alpha in enumerate(alphas)}
    controlled = [
        k for k, name in enumerate(classes) if name not in DESCRIPTIVE_CLASSES
    ]

    legacy = LegacyHoeffdingCRC(confidence=CONFIDENCE)
    legacy.calibrate(probs_cal, y_cal, class_alphas)

    minimal = MultiLabelCRC(
        confidence=CONFIDENCE, simultaneous=True, family_size=FAMILY_SIZE
    )
    minimal.calibrate(
        probs_cal, y_cal, class_alphas, controlled_classes=controlled
    )

    guarded = MultiLabelCRC(
        confidence=CONFIDENCE, simultaneous=True, family_size=FAMILY_SIZE
    )
    guarded.calibrate(
        probs_cal,
        y_cal,
        class_alphas,
        controlled_classes=controlled,
        guard_lambdas=legacy.lambdas,
    )

    standard_cp = baseline_standard_cp_multilabel(probs_cal, y_cal, alpha=0.10)

    predictions = {
        "exact_binomial_guarded": guarded.predict(probs_test),
        "exact_binomial_minimal": minimal.predict(probs_test),
        "uniform_standard_cp": (
            probs_test >= standard_cp[None, :]
        ).astype(np.int8),
    }

    results: Dict = {
        "classes": list(classes),
        "alphas": [float(a) for a in alphas],
        "controlled_classes": [classes[k] for k in controlled],
    }
    for method, pred in predictions.items():
        metrics = MultiLabelCRC.compute_metrics(pred, y_test, classes)
        met = sum(
            metrics["class_fnr"][classes[k]] <= class_alphas[k]
            for k in controlled
        )
        results[method] = {"metrics": metrics, "targets_met": int(met)}

    for method, model in [
        ("exact_binomial_guarded", guarded),
        ("exact_binomial_minimal", minimal),
    ]:
        info = model.calibration_info
        results[method]["calibration"] = {
            classes[k]: info[k] for k in range(len(classes))
        }
        results[method]["nonvacuous_guarantees"] = int(sum(
            info[k]["guarantee_valid"] and not info[k]["vacuous"]
            for k in controlled
        ))
    results["target_count"] = len(controlled)
    return results, guarded


def print_dataset(title: str, results: Dict) -> None:
    guarded = results["exact_binomial_guarded"]
    metrics = guarded["metrics"]
    print("\n" + "=" * 96)
    print(f"{title}: simultaneous exact-binomial RCPS with safeguard")
    print("=" * 96)
    print(
        f"{'Class':<10}{'n_cal':>7}{'misses':>8}{'UCB':>9}{'target':>9}"
        f"{'test FNR':>11}{'test FPR':>11}{'met':>6}"
    )
    print("-" * 96)
    for name, alpha in zip(results["classes"], results["alphas"]):
        info = guarded["calibration"][name]
        fnr = metrics["class_fnr"].get(name, float("nan"))
        fpr = metrics["class_fpr"].get(name, float("nan"))
        controlled = name in results["controlled_classes"]
        met = ("yes" if fnr <= alpha else "NO") if controlled else "n/a"
        print(
            f"{name:<10}{info['n_cal']:>7}{info['calibration_misses']:>8}"
            f"{info['exact_ucb']:>9.2%}{alpha:>9.0%}"
            f"{fnr:>11.2%}{fpr:>11.2%}{met:>6}"
        )
    print("-" * 96)
    print(
        f"Mean set size {metrics['mean_set_size']:.2f} | "
        f"macro class coverage {metrics['macro_class_coverage']:.1%} | "
        f"joint coverage {metrics['joint_coverage']:.1%}"
    )


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _strings(array: np.ndarray) -> List[str]:
    return [str(item) for item in np.asarray(array).tolist()]


def run(npz_path: pathlib.Path) -> Dict:
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}

    summary: Dict = {"source": str(npz_path)}
    guarded_models = {}
    for key, title in [("ptbxl", "PTB-XL"), ("chapman", "Chapman-Shaoxing")]:
        results, guarded = analyse_dataset(
            arrays[f"{key}_probs_cal"].astype(np.float64),
            arrays[f"{key}_y_cal"],
            arrays[f"{key}_probs_test"].astype(np.float64),
            arrays[f"{key}_y_test"],
            _strings(arrays[f"{key}_classes"]),
            arrays[f"{key}_alphas"].tolist(),
        )
        summary[key] = results
        guarded_models[key] = guarded
        print_dataset(title, results)

    if "shift_probs" in arrays:
        ptb_model = guarded_models["ptbxl"]
        indices = arrays["shift_ptbxl_indices"].astype(int).tolist()
        thresholds = np.array([1.0 - ptb_model.lambdas[k] for k in indices])
        pred = (arrays["shift_probs"] >= thresholds[None, :]).astype(np.int8)
        shift = MultiLabelCRC.compute_metrics(
            pred, arrays["shift_y"], _strings(arrays["shift_classes"])
        )
        summary["distribution_shift"] = shift
        print("\nPTB-XL -> Chapman shift (guarded PTB-XL thresholds):")
        for name in _strings(arrays["shift_classes"]):
            print(
                f"  {name:<6} FNR {shift['class_fnr'][name]:.1%}  "
                f"FPR {shift['class_fpr'][name]:.1%}"
            )
        print(f"  macro class coverage {shift['macro_class_coverage']:.1%}")

    total = sum(summary[key]["target_count"] for key in ("ptbxl", "chapman"))
    headline = {}
    for method in (
        "exact_binomial_guarded",
        "exact_binomial_minimal",
        "uniform_standard_cp",
    ):
        headline[f"{method}_targets_met"] = sum(
            summary[key][method]["targets_met"] for key in ("ptbxl", "chapman")
        )
    headline["exact_binomial_guarded_nonvacuous_guarantees"] = sum(
        summary[key]["exact_binomial_guarded"]["nonvacuous_guarantees"]
        for key in ("ptbxl", "chapman")
    )
    headline["total_fnr_targets"] = total
    summary["headline"] = headline

    print("\nHEADLINE")
    print(
        f"  guarded exact-binomial: {headline['exact_binomial_guarded_targets_met']}/{total} "
        f"targets, {headline['exact_binomial_guarded_nonvacuous_guarantees']}/{total} "
        "non-vacuous guarantees"
    )
    print(
        f"  minimal exact-binomial: {headline['exact_binomial_minimal_targets_met']}/{total}"
    )
    print(
        f"  uniform standard CP:    {headline['uniform_standard_cp_targets_met']}/{total}"
    )
    return to_jsonable(summary)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("probabilities", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    summary = run(args.probabilities)
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
