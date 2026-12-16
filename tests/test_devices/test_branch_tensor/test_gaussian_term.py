import itertools

import numpy as np
import pytest
import torch

from matchcake.devices.branch_tensor.gaussian_term import GaussianTerm, MonomialExpansion
from matchcake.devices.branch_tensor.monomial_term import MonomialTerm
from matchcake.devices.branch_tensor.projector_term import ProjectorTerm
from matchcake.devices.branch_tensor.wick_reduction import WickReduction

from ...configs import ATOL_MATRIX_COMPARISON, ATOL_SCALAR_COMPARISON
from .majorana_operator_oracle import MajoranaOperatorOracle

N_WIRES = 3


class TwoMonomialTerm(GaussianTerm):
    """A term with two monomials of different weights, to test the base class alone."""

    def apply_to_covariance(self, covariance: torch.Tensor) -> torch.Tensor:
        return covariance

    def monomial_expansion(self) -> MonomialExpansion:
        return ((0.5 - 0.25j, (1, 4)), (0.75j, (0, 2, 3, 5)))


class TestGaussianTerm:
    @staticmethod
    def terms():
        return [
            MonomialTerm(()),
            MonomialTerm((0, 3)),
            MonomialTerm((0, 1, 4, 5)),
            ProjectorTerm(0, 2),
            TwoMonomialTerm(),
        ]

    def test_the_base_class_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            GaussianTerm()  # type: ignore[abstract]

    @pytest.mark.parametrize("weight", range(7))
    def test_adjoint_sign_is_the_sign_of_the_reversed_product(self, weight: int) -> None:
        oracle = MajoranaOperatorOracle(4)
        monomial = oracle.monomial_matrix(range(weight))
        np.testing.assert_allclose(
            monomial.conj().T, GaussianTerm.adjoint_sign(weight) * monomial, atol=ATOL_MATRIX_COMPARISON
        )

    def test_wick_element_is_the_wick_reduction_of_one_monomial(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        gamma = torch.as_tensor(oracle.transition_covariance(oracle.gaussian_state(0), oracle.gaussian_state(1)))
        for support in ((), (0, 3), (1, 2, 4, 5)):
            torch.testing.assert_close(GaussianTerm.wick_element(support, gamma), WickReduction.element(support, gamma))

    @pytest.mark.parametrize("left_index, right_index", list(itertools.product(range(5), repeat=2)))
    def test_pair_matrix_element_matches_the_dense_ratio(self, left_index: int, right_index: int) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        bra_state, ket_state = oracle.gaussian_state(3), oracle.gaussian_state(4)
        left, right = self.terms()[left_index], self.terms()[right_index]
        gamma = torch.as_tensor(oracle.transition_covariance(bra_state, ket_state))
        expected = np.vdot(
            bra_state, oracle.term_matrix(left).conj().T @ oracle.term_matrix(right) @ ket_state
        ) / np.vdot(bra_state, ket_state)
        np.testing.assert_allclose(
            complex(left.pair_matrix_element(right, gamma)), expected, atol=ATOL_SCALAR_COMPARISON
        )

    def test_pair_matrix_element_keeps_the_leading_axes_of_the_transition_covariance(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        states = [oracle.gaussian_state(seed) for seed in range(3)]
        grid = torch.as_tensor(
            np.stack([[oracle.transition_covariance(bra, ket) for ket in states] for bra in states])
        )  # (3, 3, 2n, 2n)
        left, right = ProjectorTerm(0, 1), MonomialTerm((0, 1, 2, 3))
        values = left.pair_matrix_element(right, grid)
        assert values.shape == (3, 3)
        for row, column in itertools.product(range(3), repeat=2):
            torch.testing.assert_close(values[row, column], left.pair_matrix_element(right, grid[row, column]))

    def test_pair_matrix_element_refuses_a_product_of_odd_weight(self) -> None:
        gamma = torch.zeros(6, 6, dtype=torch.complex128)
        with pytest.raises(NotImplementedError, match="Odd Majorana support"):
            MonomialTerm((0,)).pair_matrix_element(MonomialTerm(()), gamma)

    def test_is_parity_even_reads_the_weights_of_the_expansion(self) -> None:
        assert all(term.is_parity_even for term in self.terms())
        assert not MonomialTerm((0, 1, 2)).is_parity_even

    def test_support_is_the_sorted_union_of_the_monomial_supports(self) -> None:
        assert TwoMonomialTerm().support == (0, 1, 2, 3, 4, 5)
        assert ProjectorTerm(2, 0).support == (0, 1, 4, 5)
        assert MonomialTerm(()).support == ()
