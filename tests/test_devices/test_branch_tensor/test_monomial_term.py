import numpy as np
import pytest
import torch

from matchcake.devices.branch_tensor.monomial_term import MonomialTerm

from ...configs import ATOL_MATRIX_COMPARISON
from .majorana_operator_oracle import MajoranaOperatorOracle

N_WIRES = 3
SUPPORTS = [(), (2,), (0, 3), (1, 2, 5), (0, 1, 4, 5), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5)]


class TestMonomialTerm:
    @pytest.mark.parametrize("support", SUPPORTS)
    def test_the_monomial_is_hermitian_and_involutive(self, support) -> None:
        dense = MajoranaOperatorOracle(N_WIRES).term_matrix(MonomialTerm(support))
        np.testing.assert_allclose(dense, dense.conj().T, atol=ATOL_MATRIX_COMPARISON)
        np.testing.assert_allclose(dense @ dense, np.eye(2**N_WIRES), atol=ATOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("support", SUPPORTS)
    def test_apply_to_covariance_matches_the_covariance_of_the_mapped_state(self, support) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        term = MonomialTerm(support)
        state = oracle.gaussian_state(11)
        mapped = term.apply_to_covariance(torch.as_tensor(oracle.covariance(state)))
        np.testing.assert_allclose(
            mapped.numpy(), oracle.covariance(oracle.term_matrix(term) @ state), atol=ATOL_MATRIX_COMPARISON
        )

    def test_apply_to_covariance_accepts_leading_batch_axes(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        term = MonomialTerm((0, 1, 2, 5))
        covariances = torch.as_tensor(
            np.stack([oracle.covariance(oracle.gaussian_state(seed)) for seed in range(6)])
        ).reshape(2, 3, 2 * N_WIRES, 2 * N_WIRES)
        mapped = term.apply_to_covariance(covariances)
        assert mapped.shape == covariances.shape
        for row in range(2):
            for column in range(3):
                torch.testing.assert_close(mapped[row, column], term.apply_to_covariance(covariances[row, column]))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    def test_apply_to_covariance_keeps_the_dtype(self, dtype: torch.dtype) -> None:
        covariance = torch.ones(6, 6, dtype=dtype)
        assert MonomialTerm((0, 3)).apply_to_covariance(covariance).dtype == dtype

    def test_apply_to_covariance_is_differentiable(self) -> None:
        covariance = torch.randn(6, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        covariance.requires_grad_()
        MonomialTerm((0, 3)).apply_to_covariance(covariance).sum().backward()
        signs = MonomialTerm.reflection_signs((0, 3), 6)
        torch.testing.assert_close(covariance.grad, signs[:, None] * signs[None, :])

    def test_reflection_signs_of_an_even_and_of_an_odd_monomial(self) -> None:
        torch.testing.assert_close(
            MonomialTerm.reflection_signs((1, 2), 4), torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
        )
        torch.testing.assert_close(
            MonomialTerm.reflection_signs((0,), 4), torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float64)
        )
        torch.testing.assert_close(MonomialTerm.reflection_signs((), 2), torch.ones(2, dtype=torch.float64))

    def test_a_support_outside_the_frame_is_refused(self) -> None:
        with pytest.raises(ValueError, match="does not fit"):
            MonomialTerm.reflection_signs((0, 6), 6)
        with pytest.raises(ValueError, match="does not fit"):
            MonomialTerm((0, 7)).apply_to_covariance(torch.zeros(6, 6, dtype=torch.float64))

    def test_the_support_is_sorted_at_construction(self) -> None:
        term = MonomialTerm([5, 0, 3, 2])
        assert term.monomial_support == (0, 2, 3, 5)
        assert term.support == (0, 2, 3, 5)
        assert term.weight == 4

    def test_a_repeated_or_negative_mode_is_refused(self) -> None:
        with pytest.raises(ValueError, match="repeated Majorana mode"):
            MonomialTerm((1, 2, 1))
        with pytest.raises(ValueError, match="negative Majorana mode"):
            MonomialTerm((-1, 2))

    @pytest.mark.parametrize("weight", range(7))
    def test_monomial_expansion_is_one_monomial_with_the_phase_convention(self, weight: int) -> None:
        term = MonomialTerm(range(weight))
        ((coefficient, support),) = term.monomial_expansion()
        assert support == tuple(range(weight))
        assert coefficient == MonomialTerm.phase_convention(weight) == (1j) ** (weight * (weight - 1) // 2)

    def test_only_a_bilinear_is_gaussian(self) -> None:
        assert [MonomialTerm(range(weight)).is_gaussian for weight in range(5)] == [False, False, True, False, False]

    def test_repr_shows_the_support(self) -> None:
        assert repr(MonomialTerm((3, 0))) == "MonomialTerm(support=(0, 3))"
