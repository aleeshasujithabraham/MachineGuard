
import numpy as np

FEATURES = [
    "temperature",
    "vibration",
    "pressure",
    "current"
]

def generate_sequence(condition, length=30):
    rng = np.random.default_rng()

    # Normal readings for our fictional machine
    base = np.array([55.0, 2.0, 5.0, 8.0])
    noise = np.array([1.0, 0.15, 0.12, 0.35])

    data = base + rng.normal(0, noise, (length, 4))

    if condition == "anomaly":
        start = rng.integers(15, 25)

        data[start:, 0] += 12
        data[start:, 1] += 3
        data[start:, 3] += 3

    elif condition == "failure_risk":
        trend = np.linspace(0, 1, length)

        data[:, 0] += 15 * trend
        data[:, 1] += 5 * trend
        data[:, 2] -= 1.2 * trend
        data[:, 3] += 4 * trend

    return data.astype(np.float32)


def generate_dataset(samples_per_class=500, length=30):
    X = []
    y = []

    conditions = [
        ("normal", 0),
        ("anomaly", 1),
        ("failure_risk", 2)
    ]

    for condition, label in conditions:
        for _ in range(samples_per_class):
            X.append(generate_sequence(condition, length))
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Shuffle the dataset
    indices = np.random.permutation(len(y))

    return X[indices], y[indices]
