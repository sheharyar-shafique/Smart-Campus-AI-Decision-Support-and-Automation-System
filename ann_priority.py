"""
ann_priority.py
===============
MODULE 3 - ANN PRIORITY MODULE

Predicts how urgent a request is. Used for Urgent_Service_Request and
Full_Service_Request.

Two networks, both taking the same 7 inputs in the fixed order of the
project diagrams (Role, RequestType, Severity, TimeSensitivity, CrowdLevel,
Distance, Eligibility):

    Perceptron  - one neuron with a step activation.
                  Binary BASELINE: "Urgent?" yes (1) / no (0).
    MLP         - 7 inputs -> 4 hidden -> 3 hidden -> 4 outputs.
                  Final OPERATIONAL model: Low / Normal / High / Urgent.

IMPORTANT RULE OF THE PROJECT:
    The ANN predicts PRIORITY ONLY. It never approves or rejects a request.
    Permission is decided by the Logic / KB module.

Training data:
    The project gives no dataset, so labelled examples are generated from a
    documented scoring rule (see priority_score) with a little random noise,
    the way a help-desk supervisor would rate requests. The networks then
    LEARN that behaviour from the examples.

Everything is written in plain Python (no external library), so every step
of the forward pass and of back-propagation is visible in the code.
"""

import json
import math
import os
import random

import campus_data as data
from preprocessing import encode_features

# Fixed shape of the MLP from the project diagram.
MLP_LAYER_SIZES = (7, 4, 3, 4)

# Weights of the labelling rule (they sum to 1.0, so the score stays in 0..1).
RULE_WEIGHTS = {
    "severity": 0.34,
    "time_sensitivity": 0.26,
    "severity_x_time": 0.14,   # serious AND time-critical together count extra
    "crowd_level": 0.08,
    "distance": 0.06,
    "request_type": 0.05,
    "eligibility": 0.04,
    "role": 0.03,
}

# Score boundaries between Low | Normal | High | Urgent.
PRIORITY_THRESHOLDS = (0.35, 0.50, 0.65)

# Training configuration (fixed seeds make every run reproducible).
DATASET_SIZE = 1000
DATASET_SEED = 42
LABEL_NOISE = 0.02
TEST_RATIO = 0.2
PERCEPTRON_EPOCHS = 40
PERCEPTRON_LEARNING_RATE = 0.1
MLP_EPOCHS = 150
MLP_LEARNING_RATE = 0.05
MODEL_SEED = 7

# Trained weights are cached here so the program starts instantly next time.
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.json")
MODEL_VERSION = 3


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

def priority_score(features):
    """
    The labelling rule: combine the 7 scaled features into one urgency score
    between 0 and 1. Severity and time sensitivity matter most, and their
    product adds extra weight when a request is both serious and time-critical.
    """
    role, request_type, severity, time_sensitivity, crowd_level, distance, eligibility = features
    return (RULE_WEIGHTS["severity"] * severity
            + RULE_WEIGHTS["time_sensitivity"] * time_sensitivity
            + RULE_WEIGHTS["severity_x_time"] * severity * time_sensitivity
            + RULE_WEIGHTS["crowd_level"] * crowd_level
            + RULE_WEIGHTS["distance"] * distance
            + RULE_WEIGHTS["request_type"] * request_type
            + RULE_WEIGHTS["eligibility"] * eligibility
            + RULE_WEIGHTS["role"] * role)


def score_to_class(score):
    """Convert an urgency score into a class index: 0 Low, 1 Normal, 2 High, 3 Urgent."""
    class_index = 0
    for threshold in PRIORITY_THRESHOLDS:
        if score >= threshold:
            class_index += 1
    return class_index


def generate_dataset(sample_count=DATASET_SIZE, seed=DATASET_SEED, noise=LABEL_NOISE):
    """
    Create 'sample_count' random request examples and label each one with the
    scoring rule (plus small random noise, so the data is realistic rather
    than perfectly clean). Returns (list of feature vectors, list of labels).
    """
    generator = random.Random(seed)
    features, labels = [], []
    for _ in range(sample_count):
        role = generator.choices(data.ROLES, weights=(0.60, 0.25, 0.15))[0]
        request_type = generator.choice(data.REQUEST_TYPES)
        vector = encode_features(
            role,
            request_type,
            generator.randint(data.RATING_MIN, data.RATING_MAX),
            generator.randint(data.RATING_MIN, data.RATING_MAX),
            generator.randint(data.RATING_MIN, data.RATING_MAX),
            round(generator.uniform(0.0, data.DISTANCE_MAX), 1),
            1 if generator.random() < 0.8 else 0,
        )
        noisy_score = priority_score(vector) + generator.gauss(0.0, noise)
        features.append(vector)
        labels.append(score_to_class(noisy_score))
    return features, labels


def split_dataset(features, labels, test_ratio=TEST_RATIO):
    """
    Split the examples into a training part and a test part.
    The test part is never shown to the networks during training, so its
    accuracy tells how well they generalise.
    """
    test_count = int(len(features) * test_ratio)
    train_count = len(features) - test_count
    return (features[:train_count], labels[:train_count],
            features[train_count:], labels[train_count:])


# ---------------------------------------------------------------------------
# PERCEPTRON (binary baseline)
# ---------------------------------------------------------------------------

class Perceptron:
    """A single neuron: weighted sum of the inputs + bias, then a step activation."""

    def __init__(self, input_count, learning_rate=PERCEPTRON_LEARNING_RATE,
                 epochs=PERCEPTRON_EPOCHS, seed=MODEL_SEED):
        """Start with all weights and the bias at zero."""
        self.weights = [0.0] * input_count
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.history = []        # training accuracy after every epoch

    def predict_one(self, inputs):
        """Step activation: output 1 (Urgent) when the weighted sum is positive, else 0."""
        total = self.bias
        for weight, value in zip(self.weights, inputs):
            total += weight * value
        return 1 if total > 0 else 0

    def predict(self, samples):
        """Predict 0/1 for a list of input vectors."""
        return [self.predict_one(inputs) for inputs in samples]

    def fit(self, samples, targets):
        """
        Perceptron learning rule: for every wrongly classified example move
        the weights towards the correct answer:
            weight = weight + learning_rate * (target - output) * input
        The best weights seen over all epochs are kept ("pocket" version),
        because the data is not perfectly linearly separable.
        """
        generator = random.Random(self.seed)
        order = list(range(len(samples)))
        best = (-1.0, list(self.weights), self.bias)
        for _ in range(self.epochs):
            generator.shuffle(order)
            for index in order:
                error = targets[index] - self.predict_one(samples[index])
                if error != 0:
                    step = self.learning_rate * error
                    for position, value in enumerate(samples[index]):
                        self.weights[position] += step * value
                    self.bias += step
            epoch_accuracy = accuracy(targets, self.predict(samples))
            self.history.append(epoch_accuracy)
            if epoch_accuracy > best[0]:
                best = (epoch_accuracy, list(self.weights), self.bias)
        _, self.weights, self.bias = best
        return self.history


# ---------------------------------------------------------------------------
# MULTI-LAYER PERCEPTRON (final multiclass model)
# ---------------------------------------------------------------------------

def softmax(values):
    """Turn raw output scores into probabilities that sum to 1."""
    highest = max(values)
    exponentials = [math.exp(value - highest) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


class MultiLayerPerceptron:
    """
    Feed-forward network 7 -> 4 -> 3 -> 4.
    Hidden layers use tanh; the output layer uses softmax, giving one
    probability for each priority class. Trained with back-propagation and
    stochastic gradient descent on the cross-entropy loss.
    """

    def __init__(self, layer_sizes=MLP_LAYER_SIZES, learning_rate=MLP_LEARNING_RATE,
                 epochs=MLP_EPOCHS, seed=MODEL_SEED):
        """Create the weight matrices with small random values (Xavier initialisation)."""
        self.layer_sizes = tuple(layer_sizes)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.history = []        # average loss after every epoch
        generator = random.Random(seed)
        self.weights = []        # weights[layer][neuron][input]
        self.biases = []         # biases[layer][neuron]
        for input_count, neuron_count in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = math.sqrt(6.0 / (input_count + neuron_count))
            self.weights.append([[generator.uniform(-limit, limit) for _ in range(input_count)]
                                 for _ in range(neuron_count)])
            self.biases.append([0.0] * neuron_count)

    def forward(self, inputs):
        """
        FORWARD PASS: push one input vector through every layer.
        Returns the activations of all layers (inputs first, probabilities last).
        """
        activations = [list(inputs)]
        last_layer = len(self.weights) - 1
        for layer, (layer_weights, layer_biases) in enumerate(zip(self.weights, self.biases)):
            previous = activations[-1]
            sums = []
            for neuron_weights, bias in zip(layer_weights, layer_biases):
                total = bias
                for weight, value in zip(neuron_weights, previous):
                    total += weight * value
                sums.append(total)
            if layer == last_layer:
                activations.append(softmax(sums))
            else:
                activations.append([math.tanh(total) for total in sums])
        return activations

    def train_one(self, inputs, target_class, learning_rate):
        """
        BACK-PROPAGATION for one example.
            1. forward pass
            2. output error  = predicted probabilities - correct one-hot answer
            3. the error is passed backwards layer by layer (chain rule)
            4. every weight moves a small step against its gradient
        Returns the cross-entropy loss of this example before the update.
        """
        activations = self.forward(inputs)
        probabilities = activations[-1]
        loss = -math.log(max(probabilities[target_class], 1e-12))

        deltas = list(probabilities)
        deltas[target_class] -= 1.0

        for layer in range(len(self.weights) - 1, -1, -1):
            layer_inputs = activations[layer]
            layer_weights = self.weights[layer]
            previous_deltas = None
            if layer > 0:
                # error of the layer below, using the weights BEFORE they change
                previous_deltas = []
                for position, activation in enumerate(layer_inputs):
                    total = 0.0
                    for neuron, delta in enumerate(deltas):
                        total += layer_weights[neuron][position] * delta
                    previous_deltas.append(total * (1.0 - activation * activation))
            for neuron, delta in enumerate(deltas):
                step = learning_rate * delta
                neuron_weights = layer_weights[neuron]
                for position, value in enumerate(layer_inputs):
                    neuron_weights[position] -= step * value
                self.biases[layer][neuron] -= step
            deltas = previous_deltas
        return loss

    def fit(self, samples, targets, progress=None):
        """
        Train for the configured number of epochs. In every epoch the examples
        are shuffled and shown one by one; the learning rate slowly decays so
        the weights settle. 'progress' is an optional function called with
        (epoch number, average loss) for live reporting.
        """
        generator = random.Random(self.seed)
        order = list(range(len(samples)))
        for epoch in range(1, self.epochs + 1):
            generator.shuffle(order)
            rate = self.learning_rate / (1.0 + 0.01 * epoch)
            total_loss = 0.0
            for index in order:
                total_loss += self.train_one(samples[index], targets[index], rate)
            average_loss = total_loss / len(samples)
            self.history.append(average_loss)
            if progress is not None:
                progress(epoch, average_loss)
        return self.history

    def predict_probabilities(self, inputs):
        """Class probabilities for one input vector."""
        return self.forward(inputs)[-1]

    def predict_one(self, inputs):
        """Index of the most probable priority class for one input vector."""
        probabilities = self.predict_probabilities(inputs)
        return probabilities.index(max(probabilities))

    def predict(self, samples):
        """Predicted class index for a list of input vectors."""
        return [self.predict_one(inputs) for inputs in samples]


# ---------------------------------------------------------------------------
# EVALUATION HELPERS
# ---------------------------------------------------------------------------

def accuracy(true_labels, predicted_labels):
    """Share of predictions that are correct (0.0 .. 1.0)."""
    if not true_labels:
        return 0.0
    correct = sum(1 for truth, guess in zip(true_labels, predicted_labels) if truth == guess)
    return correct / float(len(true_labels))


def confusion_matrix(true_labels, predicted_labels, class_count):
    """Table[true class][predicted class] = number of examples."""
    table = [[0] * class_count for _ in range(class_count)]
    for truth, guess in zip(true_labels, predicted_labels):
        table[truth][guess] += 1
    return table


# ---------------------------------------------------------------------------
# TRAINED PREDICTOR USED BY THE SYSTEM
# ---------------------------------------------------------------------------

class PriorityPredictor:
    """Holds the trained Perceptron and MLP and answers priority questions."""

    def __init__(self, use_cache=True, progress=None):
        """
        Load the trained networks from the cache file when it is valid;
        otherwise generate the dataset, train both networks and save them.
        """
        self.perceptron = Perceptron(len(data.FEATURE_NAMES))
        self.mlp = MultiLayerPerceptron()
        self.metrics = {}
        self.loaded_from_cache = False
        if use_cache and self._load():
            self.loaded_from_cache = True
        else:
            self._train(progress)
            self._save()

    def _train(self, progress=None):
        """Generate the data, train both networks and measure them on the test set."""
        features, labels = generate_dataset()
        train_x, train_y, test_x, test_y = split_dataset(features, labels)
        urgent_class = len(data.PRIORITY_LEVELS) - 1
        train_binary = [1 if label == urgent_class else 0 for label in train_y]
        test_binary = [1 if label == urgent_class else 0 for label in test_y]

        self.perceptron = Perceptron(len(data.FEATURE_NAMES))
        self.perceptron.fit(train_x, train_binary)
        self.mlp = MultiLayerPerceptron()
        self.mlp.fit(train_x, train_y, progress)

        mlp_test = self.mlp.predict(test_x)
        mlp_as_binary = [1 if label == urgent_class else 0 for label in mlp_test]
        class_count = len(data.PRIORITY_LEVELS)
        self.metrics = {
            "train_size": len(train_x),
            "test_size": len(test_x),
            "class_distribution": [labels.count(index) for index in range(class_count)],
            "perceptron_train_accuracy": accuracy(train_binary, self.perceptron.predict(train_x)),
            "perceptron_test_accuracy": accuracy(test_binary, self.perceptron.predict(test_x)),
            "mlp_train_accuracy": accuracy(train_y, self.mlp.predict(train_x)),
            "mlp_test_accuracy": accuracy(test_y, mlp_test),
            "mlp_urgent_test_accuracy": accuracy(test_binary, mlp_as_binary),
            "confusion_matrix": confusion_matrix(test_y, mlp_test, class_count),
            "loss_history": list(self.mlp.history),
            "perceptron_history": list(self.perceptron.history),
        }

    def _save(self):
        """Write the trained weights and metrics to the cache file (best effort)."""
        content = {
            "version": MODEL_VERSION,
            "layer_sizes": list(self.mlp.layer_sizes),
            "perceptron": {"weights": self.perceptron.weights, "bias": self.perceptron.bias},
            "mlp": {"weights": self.mlp.weights, "biases": self.mlp.biases},
            "metrics": self.metrics,
        }
        try:
            with open(MODEL_FILE, "w", encoding="utf-8") as handle:
                json.dump(content, handle)
            return True
        except OSError:
            # A read-only folder must not stop the system; it just retrains next time.
            return False

    def _load(self):
        """Read the cache file. Returns False if it is missing, damaged or outdated."""
        try:
            with open(MODEL_FILE, "r", encoding="utf-8") as handle:
                content = json.load(handle)
            if content.get("version") != MODEL_VERSION:
                return False
            if tuple(content["layer_sizes"]) != MLP_LAYER_SIZES:
                return False
            weights = content["mlp"]["weights"]
            biases = content["mlp"]["biases"]
            for layer, (input_count, neuron_count) in enumerate(
                    zip(MLP_LAYER_SIZES[:-1], MLP_LAYER_SIZES[1:])):
                if len(weights[layer]) != neuron_count or len(biases[layer]) != neuron_count:
                    return False
                if any(len(row) != input_count for row in weights[layer]):
                    return False
            if len(content["perceptron"]["weights"]) != len(data.FEATURE_NAMES):
                return False
            self.mlp.weights = weights
            self.mlp.biases = biases
            self.perceptron.weights = content["perceptron"]["weights"]
            self.perceptron.bias = content["perceptron"]["bias"]
            self.metrics = content["metrics"]
            return True
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return False

    def predict(self, feature_vector):
        """
        Predict the priority of one request from its 7-number feature vector.
        Returns the MLP class with its probabilities, plus the Perceptron's
        binary "Urgent?" answer for comparison.
        """
        if feature_vector is None or len(feature_vector) != len(data.FEATURE_NAMES):
            raise ValueError("The ANN needs exactly {} input features.".format(
                len(data.FEATURE_NAMES)))
        for value in feature_vector:
            if not isinstance(value, (int, float)) or math.isnan(value) or value < 0 or value > 1:
                raise ValueError("ANN features must be numbers scaled between 0 and 1.")
        probabilities = self.mlp.predict_probabilities(feature_vector)
        best = probabilities.index(max(probabilities))
        return {
            "priority": data.PRIORITY_LEVELS[best],
            "confidence": probabilities[best],
            "probabilities": dict(zip(data.PRIORITY_LEVELS, probabilities)),
            "perceptron_urgent": bool(self.perceptron.predict_one(feature_vector)),
            "features": dict(zip(data.FEATURE_NAMES, feature_vector)),
        }

    def report_lines(self):
        """Readable training report: data, accuracy of both networks, confusion matrix."""
        metrics = self.metrics
        levels = data.PRIORITY_LEVELS
        lines = [
            "Training examples : {}   Test examples : {}".format(
                metrics["train_size"], metrics["test_size"]),
            "Class distribution: " + ", ".join(
                "{} {}".format(level, count)
                for level, count in zip(levels, metrics["class_distribution"])),
            "",
            "PERCEPTRON (binary baseline, Urgent vs not Urgent)",
            "   train accuracy : {:.1%}".format(metrics["perceptron_train_accuracy"]),
            "   test accuracy  : {:.1%}".format(metrics["perceptron_test_accuracy"]),
            "",
            "MLP {} (final model, 4 priority classes)".format(
                "-".join(str(size) for size in MLP_LAYER_SIZES)),
            "   train accuracy : {:.1%}".format(metrics["mlp_train_accuracy"]),
            "   test accuracy  : {:.1%}".format(metrics["mlp_test_accuracy"]),
            "   same binary task as the Perceptron (Urgent vs not): {:.1%}".format(
                metrics["mlp_urgent_test_accuracy"]),
            "",
            "MLP loss during training (cross-entropy, lower is better):",
        ]
        history = metrics["loss_history"]
        checkpoints = [epoch for epoch in sorted(set([1, 5, 10, 25, 50, 100, len(history)]))
                       if epoch <= len(history)]
        for start in range(0, len(checkpoints), 4):
            lines.append("   " + "   ".join(
                "epoch {:>3}: {:.3f}".format(epoch, history[epoch - 1])
                for epoch in checkpoints[start:start + 4]))
        lines.append("")
        lines.append("MLP confusion matrix on the test set (rows = true, columns = predicted):")
        lines.append("   {:>8} ".format("") + " ".join("{:>7}".format(level) for level in levels))
        for level, row in zip(levels, metrics["confusion_matrix"]):
            lines.append("   {:>8} ".format(level) + " ".join("{:>7}".format(n) for n in row))
        return lines


_predictor = None


def get_predictor(progress=None):
    """Return the shared trained predictor (trained or loaded on first use)."""
    global _predictor
    if _predictor is None:
        _predictor = PriorityPredictor(progress=progress)
    return _predictor


def retrain(progress=None):
    """Ignore the cache, train both networks again and return the new predictor."""
    global _predictor
    _predictor = PriorityPredictor(use_cache=False, progress=progress)
    return _predictor


def predict_priority(feature_vector):
    """Operational entry point used by the Request Router."""
    return get_predictor().predict(feature_vector)
