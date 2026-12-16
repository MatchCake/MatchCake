import numpy as np
import pytest
import torch

from matchcake.devices.branch_tensor.gaussian_sum import GaussianSum
from matchcake.devices.branch_tensor.monomial_term import MonomialTerm
from matchcake.devices.branch_tensor.projector_term import ProjectorTerm

IDENTITY = MonomialTerm(())
QUARTIC = MonomialTerm((0, 1, 2, 3))


class TestGaussianSum:
    def test_the_coefficients_and_the_terms_are_stored_in_order(self) -> None:
        gaussian_sum = GaussianSum([1.0, -2.0], [IDENTITY, ProjectorTerm(0, 1)], name="CZ")
        assert gaussian_sum.rank == len(gaussian_sum) == 2
        assert gaussian_sum.terms[0] is IDENTITY
        assert [complex(value) for value in gaussian_sum.coefficients] == [1.0, -2.0]
        assert gaussian_sum.matchgate_factor is None
        assert gaussian_sum.batch_shape == ()

    @pytest.mark.parametrize(
        "coefficient, expected_dtype",
        [
            (0.5, torch.complex128),
            (1j, torch.complex128),
            (np.float32(0.5), torch.complex128),
            (torch.tensor(0.5, dtype=torch.float32), torch.complex64),
            (torch.tensor(0.5, dtype=torch.float64), torch.complex128),
            (torch.tensor(0.5j, dtype=torch.complex64), torch.complex64),
            (torch.tensor(2), torch.complex128),
        ],
    )
    def test_a_coefficient_becomes_complex_at_its_own_precision(self, coefficient, expected_dtype) -> None:
        assert GaussianSum.as_coefficient_tensor(coefficient).dtype == expected_dtype

    def test_a_coefficient_stays_attached_to_its_graph(self) -> None:
        angle = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        gaussian_sum = GaussianSum([torch.cos(angle), 1j * torch.sin(angle)], [IDENTITY, QUARTIC])
        gaussian_sum.coefficients[1].imag.backward()
        torch.testing.assert_close(angle.grad, torch.cos(angle.detach()))

    def test_a_coefficient_with_two_axes_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at most one batch axis"):
            GaussianSum([torch.ones(2, 2)], [IDENTITY])

    def test_the_numbers_of_coefficients_and_terms_must_agree(self) -> None:
        with pytest.raises(ValueError, match="one coefficient per term"):
            GaussianSum([1.0], [IDENTITY, QUARTIC])
        with pytest.raises(ValueError, match="at least one term"):
            GaussianSum([], [])

    def test_the_matchgate_factor_is_stored_as_a_torch_tensor(self) -> None:
        from_numpy = GaussianSum([1.0], [IDENTITY], matchgate_factor=np.eye(4))
        assert isinstance(from_numpy.matchgate_factor, torch.Tensor)
        factor = torch.eye(4, dtype=torch.float32, requires_grad=True)
        assert GaussianSum([1.0], [IDENTITY], matchgate_factor=factor).matchgate_factor is factor

    @pytest.mark.parametrize("shape", [(4,), (4, 3), (2, 2, 4, 4)])
    def test_a_matchgate_factor_of_wrong_shape_is_refused(self, shape) -> None:
        with pytest.raises(ValueError, match=r"\(D, D\) or \(batch, D, D\)"):
            GaussianSum([1.0], [IDENTITY], matchgate_factor=torch.zeros(shape))

    def test_different_batch_sizes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="different batch sizes"):
            GaussianSum([torch.ones(2), torch.ones(3)], [IDENTITY, QUARTIC])
        with pytest.raises(ValueError, match="different batch sizes"):
            GaussianSum([torch.ones(2)], [IDENTITY], matchgate_factor=torch.eye(4).expand(3, 4, 4))

    def test_select_batch_restricts_the_coefficients_and_the_matchgate_factor(self) -> None:
        coefficients = [torch.tensor([0.1, 0.2, 0.3]), torch.tensor(1.0)]
        factor = torch.arange(3 * 16, dtype=torch.float64).reshape(3, 4, 4)
        gaussian_sum = GaussianSum(coefficients, [IDENTITY, QUARTIC], matchgate_factor=factor, name="batched")
        assert gaussian_sum.batch_shape == (3,)
        selected = gaussian_sum.select_batch(1)
        assert selected.batch_shape == ()
        assert selected.name == "batched"
        assert selected.terms is gaussian_sum.terms
        torch.testing.assert_close(selected.coefficients[0], gaussian_sum.coefficients[0][1])
        torch.testing.assert_close(selected.coefficients[1], gaussian_sum.coefficients[1])
        torch.testing.assert_close(selected.matchgate_factor, factor[1])

    def test_select_batch_restricts_a_matchgate_factor_batched_alone(self) -> None:
        factor = torch.arange(2 * 16, dtype=torch.float64).reshape(2, 4, 4)
        gaussian_sum = GaussianSum([1.0], [IDENTITY], matchgate_factor=factor)
        assert gaussian_sum.batch_shape == (2,)
        torch.testing.assert_close(gaussian_sum.select_batch(1).matchgate_factor, factor[1])

    def test_select_batch_keeps_a_matchgate_factor_shared_by_the_batch(self) -> None:
        factor = torch.eye(4, dtype=torch.float64)
        gaussian_sum = GaussianSum([torch.ones(2), torch.ones(2)], [IDENTITY, QUARTIC], matchgate_factor=factor)
        assert gaussian_sum.select_batch(0).matchgate_factor is factor

    def test_select_batch_returns_a_sum_without_batch_unchanged(self) -> None:
        gaussian_sum = GaussianSum([1.0], [IDENTITY], matchgate_factor=torch.eye(4))
        assert gaussian_sum.select_batch(0) is gaussian_sum

    def test_is_free_holds_for_one_identity_term_only(self) -> None:
        assert GaussianSum([1.0], [IDENTITY], matchgate_factor=torch.eye(4)).is_free
        assert not GaussianSum([1.0], [QUARTIC]).is_free
        assert not GaussianSum([1.0], [ProjectorTerm(0, 1)]).is_free
        assert not GaussianSum([1.0, 1.0], [IDENTITY, IDENTITY]).is_free

    def test_is_parity_even_needs_every_term_to_be_even(self) -> None:
        assert GaussianSum([1.0, 1.0], [IDENTITY, QUARTIC]).is_parity_even
        assert not GaussianSum([1.0, 1.0], [IDENTITY, MonomialTerm((0,))]).is_parity_even

    def test_repr_shows_the_name_the_rank_and_the_matchgate_factor(self) -> None:
        text = repr(GaussianSum([1.0], [IDENTITY], matchgate_factor=torch.eye(4), name="row"))
        assert text == "GaussianSum(name='row', rank=1, matchgate_factor=True)"
