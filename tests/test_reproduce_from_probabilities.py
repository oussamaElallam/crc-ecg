"""End-to-end check of scripts/reproduce_from_probabilities.py on synthetic data."""

import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest

import numpy as np

from crc import LegacyHoeffdingCRC, MultiLabelCRC

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "reproduce_from_probabilities.py"


def load_script():
    spec = importlib.util.spec_from_file_location("reproduce", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(rng, n, k, prevalence=0.25):
    y = (rng.random((n, k)) < prevalence).astype(np.int8)
    y[y.sum(axis=1) == 0, 0] = 1
    logits = 2.5 * (2 * y - 1) + rng.standard_normal((n, k))
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32), y


class ReproduceScriptTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        ptb_classes = np.array(["CD", "HYP", "MI", "NORM", "STTC"])
        chap_classes = np.array(["Normal", "AF", "CD", "PAC_PVC", "ST", "Other"])
        p_cal, y_cal = synthetic(rng, 3000, 5)
        p_te, y_te = synthetic(rng, 3000, 5)
        c_cal, cy_cal = synthetic(rng, 1500, 6)
        c_te, cy_te = synthetic(rng, 1500, 6)
        s_p, s_y = synthetic(rng, 800, 3)
        self.tmp = tempfile.TemporaryDirectory()
        self.npz = pathlib.Path(self.tmp.name) / "probabilities_test.npz"
        np.savez_compressed(
            self.npz,
            ptbxl_classes=ptb_classes,
            ptbxl_alphas=np.array([0.10, 0.15, 0.05, 0.15, 0.05]),
            ptbxl_probs_cal=p_cal, ptbxl_y_cal=y_cal,
            ptbxl_probs_test=p_te, ptbxl_y_test=y_te,
            chapman_classes=chap_classes,
            chapman_alphas=np.array([0.15, 0.05, 0.10, 0.10, 0.05, 0.15]),
            chapman_probs_cal=c_cal, chapman_y_cal=cy_cal,
            chapman_probs_test=c_te, chapman_y_test=cy_te,
            shift_classes=np.array(["CD", "STTC", "NORM"]),
            shift_ptbxl_indices=np.array([0, 4, 3]),
            shift_probs=s_p, shift_y=s_y,
        )
        self.module = load_script()

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.module.run(self.npz)

    def test_headline_counts_nine_targets(self):
        summary = self.run_script()
        self.assertEqual(summary["headline"]["total_fnr_targets"], 9)
        self.assertEqual(
            summary["ptbxl"]["controlled_classes"], ["CD", "HYP", "MI", "STTC"]
        )
        self.assertIn("distribution_shift", summary)

    def test_guarded_is_at_least_as_inclusive_and_valid(self):
        summary = self.run_script()
        for key in ("ptbxl", "chapman"):
            guarded = summary[key]["exact_binomial_guarded"]["calibration"]
            minimal = summary[key]["exact_binomial_minimal"]["calibration"]
            for name in summary[key]["controlled_classes"]:
                self.assertGreaterEqual(
                    guarded[name]["threshold"], minimal[name]["threshold"]
                )
                self.assertLessEqual(
                    guarded[name]["exact_ucb"],
                    guarded[name]["alpha_target"] + 1e-12,
                )
                self.assertAlmostEqual(guarded[name]["delta"], 0.05 / 9)

    def test_writes_json(self):
        out = pathlib.Path(self.tmp.name) / "out.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.module.main([str(self.npz), "--out", str(out)])
        self.assertTrue(out.exists())


class LegacyGateTests(unittest.TestCase):
    def test_small_classes_are_included_always(self):
        rng = np.random.default_rng(1)
        probs, labels = synthetic(rng, 400, 2, prevalence=0.03)
        legacy = LegacyHoeffdingCRC(confidence=0.95, min_feasible=30)
        legacy.calibrate(probs, labels, {0: 0.10, 1: 0.10})
        for k in range(2):
            if labels[:, k].sum() < 30:
                self.assertEqual(legacy.lambdas[k], 1.0)
        self.assertIs(
            LegacyHoeffdingCRC.compute_metrics, MultiLabelCRC.compute_metrics
        )

    def test_guard_to_include_always_is_marked_vacuous(self):
        rng = np.random.default_rng(2)
        probs, labels = synthetic(rng, 500, 1, prevalence=0.5)
        model = MultiLabelCRC(confidence=0.95, simultaneous=False)
        model.calibrate(probs, labels, {0: 0.2}, controlled_classes=[0],
                        guard_lambdas={0: 1.0})
        self.assertTrue(model.calibration_info[0]["vacuous"])


if __name__ == "__main__":
    unittest.main()
