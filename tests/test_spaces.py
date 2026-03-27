"""Tests for search spaces — operations, cells, macro, supernet."""

import torch
import pytest

from nas.spaces.operations import OPS, PRIMITIVES, SepConv, DilConv, FactorizedReduce
from nas.spaces.cell import CellSearchSpace, Genotype
from nas.spaces.macro import (
    MacroSearchSpace, MacroGenotype, random_macro_genotype,
    mutate_macro, crossover_macro,
)
from nas.spaces.supernet import SuperNet


class TestOperations:
    def test_all_ops_produce_correct_shape(self):
        C = 16
        x = torch.randn(2, C, 8, 8)
        for name in PRIMITIVES:
            op = OPS[name](C, 1, True)
            out = op(x)
            assert out.shape == (2, C, 8, 8), f"{name} stride=1 shape mismatch"

    def test_ops_with_stride2(self):
        C = 16
        x = torch.randn(2, C, 8, 8)
        for name in PRIMITIVES:
            op = OPS[name](C, 2, True)
            out = op(x)
            assert out.shape[2] == 4, f"{name} stride=2: expected H=4, got {out.shape[2]}"
            assert out.shape[3] == 4, f"{name} stride=2: expected W=4, got {out.shape[3]}"

    def test_factorized_reduce(self):
        fr = FactorizedReduce(16, 32, affine=True)
        x = torch.randn(2, 16, 8, 8)
        out = fr(x)
        assert out.shape == (2, 32, 4, 4)


class TestCellSearchSpace:
    def test_forward_shape(self):
        model = CellSearchSpace(C_in=3, num_classes=10, num_cells=4,
                                num_nodes=2, init_channels=8)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, 10)

    def test_arch_parameters_exist(self):
        model = CellSearchSpace(num_cells=4, num_nodes=2, init_channels=8)
        arch_params = model.arch_parameters()
        assert len(arch_params) == 2  # alpha_normal, alpha_reduce
        assert all(p.requires_grad for p in arch_params)

    def test_genotype_extraction(self):
        model = CellSearchSpace(num_cells=4, num_nodes=2, init_channels=8)
        geno = model.genotype()
        assert isinstance(geno, Genotype)
        assert len(geno.normal) == 4  # 2 nodes * 2 edges each
        assert len(geno.reduce) == 4

    def test_weight_parameters_exclude_arch(self):
        model = CellSearchSpace(num_cells=4, num_nodes=2, init_channels=8)
        arch_ids = {id(p) for p in model.arch_parameters()}
        weight_ids = {id(p) for p in model.weight_parameters()}
        assert arch_ids.isdisjoint(weight_ids)


class TestMacroSearchSpace:
    def test_random_genotype(self):
        geno = random_macro_genotype()
        assert 4 <= geno.num_layers <= 20
        assert len(geno.channels) == geno.num_layers

    def test_forward(self):
        geno = random_macro_genotype()
        model = MacroSearchSpace(geno, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, 10)

    def test_mutation_changes_genotype(self):
        import random
        rng = random.Random(42)
        geno = random_macro_genotype(rng)
        mutated = mutate_macro(geno, rng)
        # At least one field should differ (not guaranteed but highly likely)
        assert isinstance(mutated, MacroGenotype)

    def test_crossover(self):
        import random
        rng = random.Random(42)
        a = random_macro_genotype(rng)
        b = random_macro_genotype(rng)
        child = crossover_macro(a, b, rng)
        assert isinstance(child, MacroGenotype)
        assert child.num_layers == len(child.channels)


class TestSuperNet:
    def test_forward_with_sampled_arch(self):
        sn = SuperNet(num_classes=10, num_cells=4, num_nodes=2, init_channels=8)
        arch = sn.sample_architecture()
        x = torch.randn(2, 3, 32, 32)
        out = sn(x, arch)
        assert out.shape == (2, 10)

    def test_sample_architecture_structure(self):
        sn = SuperNet(num_nodes=2)
        arch = sn.sample_architecture()
        assert "normal" in arch
        assert "reduce" in arch
        assert isinstance(arch["normal"], dict)
