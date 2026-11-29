import numpy as np


def minimum_risk_threshold(false_positive_cost=1.0, false_negative_cost=1.0):
    """Threshold for binary posterior risk, with zero cost for correct decisions.

    Predicting water costs C_FP * (1-p); predicting non-water costs C_FN * p.
    Ties are assigned to water, consistent with the original >= 0.5 rule.
    """
    costs = np.asarray((false_positive_cost, false_negative_cost), dtype=float)
    if not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError("Misclassification costs must be finite and positive")
    return float(costs[0] / costs.sum())


def water_posterior(scores):
    """Normalize two log joint scores ordered as non-water, water."""
    return np.exp(scores[:, 1] - np.logaddexp(scores[:, 0], scores[:, 1]))


class GaussianBayes:
    def __init__(self, epsilon=1e-4):
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Expected positive finite epsilon")
        self.epsilon = epsilon

    def fit(self, x, y):
        counts = np.bincount(y, minlength=2)
        if counts.size != 2 or np.any(counts < 2):
            raise ValueError("Gaussian Bayes requires at least two training blocks per class")
        self.log_prior_ = np.log(counts / len(y))
        self.means_ = []
        self.factors_ = []
        for label in (0, 1):
            samples = x[y == label]
            mean = samples.mean(axis=0)
            centered = samples - mean
            covariance = centered.T @ centered / len(samples)
            covariance += self.epsilon * np.eye(x.shape[1])
            self.means_.append(mean)
            self.factors_.append(np.linalg.cholesky(covariance))
        return self

    def _joint_log_scores(self, x):
        scores = np.empty((len(x), 2))
        for label, (mean, factor) in enumerate(zip(self.means_, self.factors_)):
            solved = np.linalg.solve(factor, (x - mean).T)
            scores[:, label] = (
                self.log_prior_[label]
                - np.log(factor.diagonal()).sum()
                - 0.5 * np.square(solved).sum(axis=0)
            )
        return scores

    def predict_water(self, x):
        return water_posterior(self._joint_log_scores(x))

def quantile_edges(x, bins=8):
    if bins < 2:
        raise ValueError("At least two nominal bins required")
    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    edges = []
    for column in x.T:
        cuts = np.unique(np.quantile(column, quantiles))
        edges.append(cuts[(cuts > column.min()) & (cuts < column.max())])
    return tuple(edges)


class DirichletNaiveBayes:
    def __init__(self, edges):
        self.edges = edges
        self.class_alpha = np.ones(2, dtype=np.int64)
        self.feature_alpha = [np.ones((2, len(cuts) + 1), dtype=np.int64) for cuts in edges]

    def bin_index(self, x, feature):
        return np.searchsorted(self.edges[feature], x[:, feature], side="right")

    def update(self, x, y):
        self.class_alpha += np.bincount(y, minlength=2)
        for feature, alpha in enumerate(self.feature_alpha):
            indices = self.bin_index(x, feature)
            np.add.at(alpha, (y, indices), 1)
        return self

    def _joint_log_scores(self, x):
        log_prior = np.log(self.class_alpha / self.class_alpha.sum())
        scores = np.broadcast_to(log_prior, (len(x), 2)).copy()
        for feature, alpha in enumerate(self.feature_alpha):
            likelihood = alpha / alpha.sum(axis=1, keepdims=True)
            indices = self.bin_index(x, feature)
            scores += np.log(likelihood[:, indices].T)
        return scores

    def predict_water(self, x):
        return water_posterior(self._joint_log_scores(x))

    def state(self):
        return {
            "edges": [cuts.tolist() for cuts in self.edges],
            "class_alpha": self.class_alpha.tolist(),
            "feature_alpha": [alpha.tolist() for alpha in self.feature_alpha],
        }
