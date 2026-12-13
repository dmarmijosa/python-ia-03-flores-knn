"""k-NN sin dependencias, sobre flores ficticias."""
import argparse
from collections import Counter
import json
import math
import random
from statistics import mean, pstdev


def samples(seed):
    generator = random.Random(seed)
    centers = {"alba": (3, 1, 2), "coral": (5, 2, 4), "lila": (6, 3, 5)}
    return [
        (tuple(round(generator.gauss(center, 0.65), 2) for center in centers[label]), label)
        for label in sorted(centers)
        for sample_index in range(30)
    ]


def stratified_split(rows, seed, test_fraction=0.25):
    if not 0 < test_fraction < 1:
        raise ValueError("La fracción de prueba debe estar entre 0 y 1.")
    generator = random.Random(seed)
    training, testing = [], []
    for label in sorted({label for features, label in rows}):
        group = [row for row in rows if row[1] == label]
        if len(group) < 2:
            raise ValueError("Cada clase necesita al menos dos filas.")
        generator.shuffle(group)
        test_count = min(len(group) - 1, max(1, round(len(group) * test_fraction)))
        testing.extend(group[:test_count])
        training.extend(group[test_count:])
    return training, testing


def fit_scaler(training):
    columns = tuple(zip(*(features for features, label in training), strict=True))
    return tuple((mean(column), pstdev(column) or 1.0) for column in columns)


def transform(features, scaler):
    return tuple(
        (value - center) / spread
        for value, (center, spread) in zip(features, scaler, strict=True)
    )


def most_common(labels):
    counts = Counter(labels)
    return min(counts, key=lambda label: (-counts[label], label))


def classify(features, training, neighbors):
    if not 1 <= neighbors <= len(training):
        raise ValueError("k debe ser positivo y no exceder el tamaño del entrenamiento.")
    ranked = sorted((math.dist(features, example), label) for example, label in training)
    return most_common(label for distance, label in ranked[:neighbors])


def evaluate(expected, predicted):
    if not expected or len(expected) != len(predicted):
        raise ValueError("La evaluación requiere listas no vacías del mismo tamaño.")
    labels = sorted(set(expected) | set(predicted))
    matrix = {actual: dict.fromkeys(labels, 0) for actual in labels}
    for actual, prediction in zip(expected, predicted, strict=True):
        matrix[actual][prediction] += 1
    recalls = {
        label: matrix[label][label] / sum(matrix[label].values())
        if sum(matrix[label].values()) else None
        for label in labels
    }
    return {
        "exactitud": sum(matrix[label][label] for label in labels) / len(expected),
        "recall_por_clase": recalls,
        "matriz_confusion": matrix,
    }


def experiment(seed, neighbors):
    training, testing = stratified_split(samples(seed), seed + 1)
    scaler = fit_scaler(training)
    scaled_training = [(transform(features, scaler), label) for features, label in training]
    expected = [label for features, label in testing]
    predicted = [
        classify(transform(features, scaler), scaled_training, neighbors)
        for features, label in testing
    ]
    baseline = most_common(label for features, label in training)
    return {
        "semilla": seed,
        "k": neighbors,
        "entrenamiento": len(training),
        "prueba": len(testing),
        "knn": evaluate(expected, predicted),
        "base_clase_mayoritaria": {
            "clase": baseline, **evaluate(expected, [baseline] * len(expected))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semilla", type=int, default=17)
    parser.add_argument("--k", type=int, default=5)
    options = parser.parse_args()
    try:
        report = experiment(options.semilla, options.k)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
