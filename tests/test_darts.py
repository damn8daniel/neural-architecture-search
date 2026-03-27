"""Tests for DARTS search."""

import torch
import pytest

from nas.search.darts import DARTSSearcher


class TestDARTSSearcher:
    def test_search_runs(self):
        """DARTS search completes and returns a valid genotype."""
        searcher = DARTSSearcher(
            num_cells=4, num_nodes=2, init_channels=8,
            search_epochs=2, device="cpu",
        )
        result = searcher.search()
        assert result.architecture is not None
        assert result.search_time_seconds > 0
        assert len(result.history) == 2

    def test_bilevel_optimization(self):
        """Architecture parameters and weight parameters are updated separately."""
        searcher = DARTSSearcher(
            num_cells=4, num_nodes=2, init_channels=8,
            search_epochs=1, device="cpu",
        )
        alpha_before = searcher.model.alpha_normal.clone()
        searcher.search()
        alpha_after = searcher.model.alpha_normal
        # Architecture params should have changed
        assert not torch.allclose(alpha_before, alpha_after)

    def test_genotype_is_valid(self):
        searcher = DARTSSearcher(
            num_cells=4, num_nodes=2, init_channels=8,
            search_epochs=1, device="cpu",
        )
        searcher.search()
        geno = searcher.model.genotype()
        # Each node selects 2 edges, so 2 nodes * 2 = 4
        assert len(geno.normal) == 4
        assert len(geno.reduce) == 4
        # Operations should be real ops (not "none")
        for op, src in geno.normal:
            assert op != "none"
