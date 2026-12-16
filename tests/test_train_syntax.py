"""Syntax and AST verification for train/*.py scripts (no PyTorch runtime required)."""

from __future__ import annotations

import ast
from pathlib import Path
import py_compile
import unittest

_TRAIN_DIR = Path(__file__).resolve().parent.parent / "train"


class TestTrainSyntax(unittest.TestCase):
    def test_all_train_scripts_compile(self) -> None:
        py_files = sorted(_TRAIN_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)

    def test_upgraded_training_symbols_present(self) -> None:
        common_ast = ast.parse((_TRAIN_DIR / "train_common.py").read_text(encoding="utf-8"))
        common_names = {
            node.name
            for node in common_ast.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        }
        for expected in (
            "MelPerceptualLoss",
            "LightweightSpectralDiscriminator",
            "hinge_disc_loss",
            "hinge_gen_loss",
            "feature_matching_loss",
            "resolve_amp_dtype",
            "is_cuda_oom",
        ):
            self.assertIn(expected, common_names)

        apollo_src = (_TRAIN_DIR / "train_apollo.py").read_text(encoding="utf-8")
        self.assertIn("use_checkpoint", apollo_src)
        self.assertIn("--grad-checkpoint", apollo_src)
        self.assertIn("is_cuda_oom", apollo_src)


if __name__ == "__main__":
    unittest.main()
