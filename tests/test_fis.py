"""
Unit and Integration Tests for Fuzzy Inference System
"""

import unittest
from fuzzy_engine.membership import TriangularMembership, TrapezoidalMembership, GaussianMembership
from fuzzy_engine.variables import create_standard_variables
from fuzzy_engine.rules import build_expert_rules
from fuzzy_engine.mamdani import MamdaniEngine
from fuzzy_engine.sugeno import SugenoEngine
from fuzzy_engine.evaluator import ModelEvaluator

class TestFuzzyEngine(unittest.TestCase):
    def setUp(self):
        self.mamdani = MamdaniEngine()
        self.sugeno = SugenoEngine()

    def test_triangular_membership(self):
        tri = TriangularMembership("Sedang", 20, 30, 40)
        self.assertEqual(tri.calculate(15), 0.0)
        self.assertEqual(tri.calculate(25), 0.5)
        self.assertEqual(tri.calculate(30), 1.0)
        self.assertEqual(tri.calculate(35), 0.5)
        self.assertEqual(tri.calculate(45), 0.0)

    def test_trapezoidal_membership(self):
        trap = TrapezoidalMembership("Optimal", 5.5, 6.0, 7.0, 7.5)
        self.assertEqual(trap.calculate(5.0), 0.0)
        self.assertEqual(trap.calculate(5.75), 0.5)
        self.assertEqual(trap.calculate(6.5), 1.0)
        self.assertEqual(trap.calculate(7.25), 0.5)
        self.assertEqual(trap.calculate(8.0), 0.0)

    def test_mamdani_inference_normal_condition(self):
        # Skenario tanah normal subur
        inputs = {
            "ph": 6.3,
            "moisture": 70.0,
            "n_level": 50.0,
            "p_level": 30.0,
            "k_level": 30.0
        }
        res = self.mamdani.infer(inputs)
        self.assertIn("outputs", res)
        self.assertIn("urea", res["outputs"])
        self.assertIn("sp36", res["outputs"])
        self.assertIn("kcl", res["outputs"])
        self.assertIn("dolomite", res["outputs"])
        self.assertGreater(len(res["fired_rules"]), 0)
        # Pada pH 6.3 tidak perlu dolomit
        self.assertLess(res["outputs"]["dolomite"], 150.0)

    def test_mamdani_acidic_condition(self):
        # Skenario tanah masam ekstrem pH 4.2
        inputs = {
            "ph": 4.2,
            "moisture": 70.0,
            "n_level": 20.0,
            "p_level": 10.0,
            "k_level": 10.0
        }
        res = self.mamdani.infer(inputs)
        # Harus merekomendasikan dolomit tinggi dan SP-36 tinggi
        self.assertGreater(res["outputs"]["dolomite"], 500.0)
        self.assertGreater(res["outputs"]["sp36"], 120.0)

    def test_sugeno_inference(self):
        inputs = {
            "ph": 6.5,
            "moisture": 65.0,
            "n_level": 50.0,
            "p_level": 30.0,
            "k_level": 30.0
        }
        res = self.sugeno.infer(inputs)
        self.assertIn("outputs", res)
        self.assertGreater(res["outputs"]["urea"], 50.0)

    def test_model_evaluator(self):
        evaluator = ModelEvaluator()
        report = evaluator.evaluate_all()
        self.assertGreater(report["total_scenarios"], 0)
        self.assertGreater(report["mamdani"]["global_correlation"], 0.85)
        self.assertGreater(report["sugeno"]["global_correlation"], 0.85)

if __name__ == "__main__":
    unittest.main()
