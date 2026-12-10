"""Regression checks for equation numbering and incomplete ODE rejection."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.equation_tools import create_learned_model, parse_and_prepare_equations


class EquationParserTests(unittest.TestCase):
    def parse(self, text, dimension=2):
        with patch.object(Path, "read_text", return_value=text):
            return parse_and_prepare_equations("test_equations.txt", dimension)

    def test_supported_numbering_styles_produce_the_same_vector_field(self):
        variants = (
            "dx1/dt = x2\ndx2/dt = -x1\n",
            "dx0/dt = u1\ndx1/dt = -u0\n",
            "dx(1)/dt = x2\ndx(2)/dt = -x1\n",
            "x1_t = x2\nx2_t = -x1\n",
            "u0_t = u1\nu1_t = -u0\n",
        )
        for text in variants:
            with self.subTest(text=text):
                parsed = self.parse(text)
                self.assertEqual(parsed, ["x[1]", "-x[0]"])
                np.testing.assert_array_equal(
                    create_learned_model(parsed)(0., np.array([2., 3.])), [3., -2.])

    def test_equations_may_be_out_of_order(self):
        for text in ("dx2/dt=-x1\ndx1/dt=x2", "dx1/dt=-u0\ndx0/dt=u1"):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), ["x[1]", "-x[0]"])

    def test_explicit_zero_derivative_is_preserved(self):
        self.assertEqual(self.parse("dx1/dt=x2\ndx2/dt=-x1\ndx3/dt=0", 3),
                         ["x[1]", "-x[0]", "0"])

    def test_one_dimensional_bare_conventions(self):
        self.assertEqual(self.parse("dx0/dt=-u0", 1), ["-x[0]"])
        self.assertEqual(self.parse("dx1/dt=-x1", 1), ["-x[0]"])

    def test_crlf_and_multiline_expressions(self):
        parsed = self.parse("  dx(1)/dt = (\r\n x2\r\n )\r\n\tdx(2)/dt = -x1\r\n")
        np.testing.assert_array_equal(
            create_learned_model(parsed)(0., np.array([2., 3.])), [3., -2.])

    def test_rhs_notation_and_operators_are_unchanged(self):
        self.assertEqual(self.parse("dx(1)/dt=x(2)^2 + u0\ndx(2)/dt=sin(x1)"),
                         ["x[1]**2 + x[0]", "sin(x[0])"])

    def test_missing_dimensions_are_rejected(self):
        for text in ("dx(1)/dt=x2", "x1_t=x2", "u0_t=u1"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Missing dimensions"):
                    self.parse(text)

    def test_incomplete_or_ambiguous_bare_numbering_is_rejected(self):
        for text, dimension in (("dx1/dt=x2", 2), ("dx1/dt=x2\ndx2/dt=-x1", 3)):
            with self.subTest(text=text, dimension=dimension):
                with self.assertRaisesRegex(ValueError, "complete"):
                    self.parse(text, dimension)

    def test_duplicate_dimensions_are_rejected(self):
        variants = (
            "dx(1)/dt=x2\ndx(1)/dt=0\ndx(2)/dt=-x1",
            "dx(1)/dt=x2\nx1_t=0\nu1_t=-u0",
            "dx1/dt=x2\ndx1/dt=0\ndx2/dt=-x1",
            "dx0/dt=u1\ndx0/dt=0\ndx1/dt=-u0",
        )
        for text in variants:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    self.parse(text)

    def test_out_of_range_dimensions_are_rejected(self):
        for text in ("dx(0)/dt=0\ndx(1)/dt=x2\ndx(2)/dt=-x1",
                     "u0_t=u1\nu1_t=-u0\nu2_t=0",
                     "x0_t=0\nx1_t=x2\nx2_t=-x1"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "out of range"):
                    self.parse(text)

    def test_invalid_bare_index_sets_are_rejected(self):
        for text in ("dx0/dt=x2\ndx2/dt=-x1", "dx1/dt=x2\ndx3/dt=-x1"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "complete"):
                    self.parse(text)

    def test_mixing_bare_and_explicit_numbering_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mix"):
            self.parse("dx0/dt=u1\ndx(2)/dt=-x1")

    def test_empty_right_hand_side_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty"):
            self.parse("dx(1)/dt=\ndx(2)/dt=-x1")

    def test_no_equations_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No supported"):
            self.parse("# No model was exported")

    def test_invalid_dimension_argument_is_rejected(self):
        for dimension in (0, -1, 2.0, True):
            with self.subTest(dimension=dimension):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    self.parse("dx1/dt=0", dimension)


if __name__ == "__main__":
    unittest.main(verbosity=2)
