"""Static checks on multilabel_crc_ecg.ipynb for the December 2026 fixes."""

import ast
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "multilabel_crc_ecg.ipynb"

# Sinus-rhythm family (CinC 2021 dx mapping) plus 17621005 from the original map.
SINUS_RHYTHM_CODES = {
    "426783006", "427393009", "426177001", "427084000", "17621005",
}
T_WAVE_ABNORMAL = "164934002"
SVT = "426761007"


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def parse_cell(source):
    lines = [
        "pass  # " + line if line.lstrip().startswith(("!", "%")) else line
        for line in source.splitlines()
    ]
    return ast.parse("\n".join(lines))


def cell_containing(marker):
    matches = [cell for cell in code_cells() if marker in cell]
    if len(matches) != 1:
        raise AssertionError(f"expected one cell with {marker!r}, got {len(matches)}")
    return matches[0]


class NotebookInvariantTests(unittest.TestCase):
    def test_all_code_cells_parse(self):
        for source in code_cells():
            parse_cell(source)

    def test_normal_class_is_sinus_rhythm_only(self):
        tree = parse_cell(cell_containing("SNOMED_TO_CLASS = {"))
        mapping = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) == "SNOMED_TO_CLASS"
            ):
                mapping = ast.literal_eval(node.value)
        self.assertIsNotNone(mapping)
        normal = {code for code, cls in mapping.items() if cls == 0}
        self.assertTrue(normal <= SINUS_RHYTHM_CODES, normal - SINUS_RHYTHM_CODES)
        self.assertNotIn(T_WAVE_ABNORMAL, mapping)
        self.assertNotIn(SVT, mapping)

    def test_chapman_loader_converts_adc_units_to_mv(self):
        loader = cell_containing("def load_chapman_records")
        self.assertIn("header.adc_gain", loader)
        self.assertIn("header.baseline", loader)

    def test_shift_experiment_checks_signal_scale(self):
        shift = cell_containing("PTB_TO_CHAP = {")
        self.assertIn("scale_ratio", shift)
        self.assertLess(
            shift.index("scale_ratio"), shift.index("model_ptb.predict(")
        )

    def test_chapman_source_is_pinned(self):
        joined = "\n".join(code_cells())
        # No Kaggle search: the dataset slug is fixed.
        self.assertNotIn("'datasets', 'list'", joined)
        self.assertNotIn("datasets list", joined)
        self.assertIn(
            "CHAPMAN_KAGGLE_SLUG = "
            "'erarayamorenzomuten/chapmanshaoxing-12lead-ecg-database'",
            joined,
        )
        self.assertIn("challenge-2021/1.0.3", joined)

    def test_probabilities_file_has_every_key_the_script_reads(self):
        tree = parse_cell(cell_containing("np.savez_compressed("))
        saved = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(
                node.func, "attr", None
            ) == "savez_compressed":
                saved = {kw.arg for kw in node.keywords}
        required = {
            f"{prefix}_{suffix}"
            for prefix in ("ptbxl", "chapman")
            for suffix in (
                "classes", "alphas", "probs_cal", "y_cal",
                "probs_test", "y_test",
            )
        } | {"shift_classes", "shift_ptbxl_indices", "shift_probs", "shift_y"}
        self.assertTrue(required <= saved, required - saved)

    def test_target_sweep_figure_uses_existing_key(self):
        self.assertNotIn(
            "row['macro_class_coverage'] for row in pareto",
            "\n".join(code_cells()),
        )


if __name__ == "__main__":
    unittest.main()
