"""Learning curve prediction for early stopping.

Fits a parametric model to the partial learning curve and extrapolates
the final accuracy.  If the predicted final accuracy is below a threshold,
training is stopped early to save compute.

We use a power-law model: acc(t) = a - b * t^(-c)
which is a well-known parametric form for learning curves.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def _power_law(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Power-law learning curve: acc = a - b * t^(-c)."""
    return a - b * np.power(t.astype(float), -c)


def _exponential_decay(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exponential saturation: acc = a - b * exp(-c * t)."""
    return a - b * np.exp(-c * t.astype(float))


CURVE_MODELS = {
    "power_law": _power_law,
    "exponential": _exponential_decay,
}


class LearningCurvePredictor:
    """Predict final accuracy from a partial learning curve."""

    def __init__(
        self,
        patience: int = 10,
        min_epochs: int = 20,
        extrapolation_window: int = 5,
        improvement_threshold: float = 0.001,
        model_type: str = "power_law",
    ):
        self.patience = patience
        self.min_epochs = min_epochs
        self.extrapolation_window = extrapolation_window
        self.improvement_threshold = improvement_threshold
        self.curve_fn = CURVE_MODELS.get(model_type, _power_law)

        self._history: list[float] = []
        self._no_improve_count: int = 0
        self._best_acc: float = -float("inf")

    def reset(self) -> None:
        """Reset the predictor state for a new training run."""
        self._history = []
        self._no_improve_count = 0
        self._best_acc = -float("inf")

    def update(self, epoch: int, accuracy: float) -> None:
        """Record a new accuracy measurement."""
        self._history.append(accuracy)
        if accuracy > self._best_acc + self.improvement_threshold:
            self._best_acc = accuracy
            self._no_improve_count = 0
        else:
            self._no_improve_count += 1

    def should_stop(self, target_epochs: int = 600) -> bool:
        """Determine whether to stop training early.

        Returns True if:
            1. No improvement for `patience` epochs, OR
            2. Predicted final accuracy is below the current best minus a margin.
        """
        n = len(self._history)

        # Not enough data yet
        if n < self.min_epochs:
            return False

        # Patience-based stopping
        if self._no_improve_count >= self.patience:
            logger.info(f"Early stopping: no improvement for {self.patience} epochs")
            return True

        # Extrapolation-based stopping
        predicted = self.predict_final_accuracy(target_epochs)
        if predicted is not None and predicted < self._best_acc - 0.02:
            logger.info(
                f"Early stopping: predicted final acc={predicted:.4f} < "
                f"current best={self._best_acc:.4f} - margin"
            )
            return True

        return False

    def predict_final_accuracy(self, target_epochs: int = 600) -> float | None:
        """Extrapolate the learning curve to predict final accuracy.

        Returns None if the fit is unreliable.
        """
        n = len(self._history)
        if n < self.extrapolation_window + 3:
            return None

        # Use the last `extrapolation_window` points plus a few earlier ones
        # for a more stable fit
        t = np.arange(1, n + 1)
        y = np.array(self._history)

        try:
            # Fit with reasonable bounds
            popt, pcov = curve_fit(
                self.curve_fn, t, y,
                p0=[max(y), 1.0, 0.5],
                bounds=([0, 0, 0], [2.0, 10.0, 5.0]),
                maxfev=5000,
            )
            # Predict at target_epochs
            predicted = float(self.curve_fn(np.array([target_epochs]), *popt)[0])

            # Sanity check: prediction should be between 0 and 1
            if 0 <= predicted <= 1:
                return predicted
            return None

        except (RuntimeError, ValueError) as e:
            logger.debug(f"Curve fitting failed: {e}")
            return None

    @property
    def history(self) -> list[float]:
        return list(self._history)

    @property
    def best_accuracy(self) -> float:
        return self._best_acc
