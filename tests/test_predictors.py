"""Tests for performance predictors."""

import torch
import pytest

from nas.spaces.macro import MacroSearchSpace, random_macro_genotype
from nas.predictors.zero_cost import synflow, naswot, jacob_cov, ZeroCostPredictor
from nas.predictors.learning_curve import LearningCurvePredictor


class TestSynFlow:
    def test_positive_score(self):
        geno = random_macro_genotype()
        model = MacroSearchSpace(geno, num_classes=10)
        score = synflow(model, device="cpu")
        assert score > 0, "SynFlow score should be positive"

    def test_different_architectures_different_scores(self):
        import random
        scores = []
        for seed in range(5):
            geno = random_macro_genotype(random.Random(seed))
            model = MacroSearchSpace(geno, num_classes=10)
            scores.append(synflow(model))
        assert len(set(round(s, 4) for s in scores)) > 1, "Scores should vary"


class TestNASWOT:
    def test_returns_float(self):
        geno = random_macro_genotype()
        model = MacroSearchSpace(geno, num_classes=10)
        batch = torch.randn(16, 3, 32, 32)
        score = naswot(model, batch, device="cpu")
        assert isinstance(score, float)


class TestJacobCov:
    def test_returns_float(self):
        geno = random_macro_genotype()
        model = MacroSearchSpace(geno, num_classes=10)
        batch = torch.randn(8, 3, 32, 32)
        score = jacob_cov(model, batch, device="cpu", num_classes=10)
        assert isinstance(score, float)


class TestZeroCostPredictor:
    def test_evaluate_all_proxies(self):
        geno = random_macro_genotype()
        model = MacroSearchSpace(geno, num_classes=10)
        predictor = ZeroCostPredictor(proxies=["synflow", "naswot"], device="cpu")
        results = predictor.evaluate(model, num_classes=10)
        assert "synflow" in results
        assert "naswot" in results


class TestLearningCurvePredictor:
    def test_no_stop_before_min_epochs(self):
        lcp = LearningCurvePredictor(min_epochs=10, patience=5)
        for i in range(8):
            lcp.update(i, 0.1 * (i + 1))
        assert not lcp.should_stop()

    def test_stop_on_plateau(self):
        lcp = LearningCurvePredictor(min_epochs=5, patience=5)
        # Improve then plateau
        for i in range(5):
            lcp.update(i, 0.5 + i * 0.01)
        for i in range(5, 15):
            lcp.update(i, 0.54)  # no improvement
        assert lcp.should_stop()

    def test_predict_final_accuracy(self):
        lcp = LearningCurvePredictor(min_epochs=5)
        # Simulate improving curve
        for i in range(30):
            acc = 0.9 - 0.5 * (i + 1) ** (-0.5)
            lcp.update(i, acc)
        pred = lcp.predict_final_accuracy(600)
        # Prediction should be a float (may or may not be accurate)
        if pred is not None:
            assert 0 <= pred <= 1
