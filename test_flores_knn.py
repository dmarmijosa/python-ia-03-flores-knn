from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import unittest

from flores_knn import classify, evaluate, experiment, fit_scaler, samples, stratified_split, transform


class NearestNeighborsTests(unittest.TestCase):
    def test_stratified_and_repeatable(self):
        rows = samples(17)
        train, test = stratified_split(rows, 18)
        self.assertEqual((train, test), stratified_split(rows, 18))
        self.assertEqual(Counter(label for features, label in train), {"alba": 22, "coral": 22, "lila": 22})
        self.assertEqual(Counter(label for features, label in test), {"alba": 8, "coral": 8, "lila": 8})
        self.assertEqual(Counter(train + test), Counter(rows))

    def test_scaler_handles_constant_columns_and_uses_training_stats(self):
        scaler = fit_scaler([((0, 3), "alba"), ((2, 3), "coral")])
        self.assertEqual(scaler, ((1, 1), (3, 1)))
        self.assertEqual(transform((5, 3), scaler), (4, 0))

    def test_neighbor_and_stable_label_ties(self):
        examples = [((0,), "coral"), ((2,), "alba")]
        self.assertEqual(classify((0.1,), examples, 1), "coral")
        self.assertEqual(classify((1,), examples, 2), "alba")
        with self.assertRaises(ValueError):
            classify((0,), examples, 3)

    def test_confusion_matrix_and_recall(self):
        report = evaluate(["a", "a", "b"], ["a", "b", "b"])
        self.assertEqual(report["matriz_confusion"]["a"], {"a": 1, "b": 1})
        self.assertEqual(report["recall_por_clase"], {"a": 0.5, "b": 1.0})
        self.assertAlmostEqual(report["exactitud"], 2 / 3)

    def test_experiment_compares_same_holdout(self):
        report = experiment(17, 5)
        self.assertGreater(report["knn"]["exactitud"], report["base_clase_mayoritaria"]["exactitud"])
        self.assertEqual(report["prueba"], 24)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *arguments):
        script = Path(__file__).resolve().with_name("flores_knn.py")
        return subprocess.run([sys.executable, str(script), *arguments], capture_output=True, text=True, timeout=10)

    def test_json_report(self):
        result = self.run_cli("--semilla", "17", "--k", "5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["k"], 5)

    def test_rejects_invalid_k(self):
        result = self.run_cli("--k", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("k debe ser positivo", result.stderr)


if __name__ == "__main__":
    unittest.main()
