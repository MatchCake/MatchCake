import numpy as np
import pytest
import torch

from matchcake.devices.branch_tensor.branching_event import BranchingEvent
from matchcake.devices.branch_tensor.gaussian_sum import GaussianSum
from matchcake.devices.branch_tensor.monomial_term import MonomialTerm
from matchcake.devices.branch_tensor.projector_term import ProjectorTerm


class TestBranchingEvent:
    @staticmethod
    def cz_sum() -> GaussianSum:
        return GaussianSum([1.0, -2.0], [MonomialTerm(()), ProjectorTerm(0, 1)], name="CZ")

    def test_the_event_stores_the_sum_and_the_prefix(self) -> None:
        gaussian_sum = self.cz_sum()
        prefix = torch.eye(4, dtype=torch.float64, requires_grad=True)
        event = BranchingEvent(gaussian_sum, prefix)
        assert event.gaussian_sum is gaussian_sum
        assert event.sptm_prefix is prefix
        assert BranchingEvent(gaussian_sum).sptm_prefix is None

    def test_a_prefix_that_is_not_a_torch_tensor_is_converted(self) -> None:
        event = BranchingEvent(self.cz_sum(), np.eye(4))
        assert isinstance(event.sptm_prefix, torch.Tensor)
        torch.testing.assert_close(event.sptm_prefix, torch.eye(4, dtype=torch.float64))

    @pytest.mark.parametrize("shape", [(4,), (4, 2), (2, 3, 4, 4)])
    def test_a_prefix_of_wrong_shape_is_refused(self, shape) -> None:
        with pytest.raises(ValueError, match=r"\(2n, 2n\) or \(batch, 2n, 2n\)"):
            BranchingEvent(self.cz_sum(), torch.zeros(shape))

    def test_a_prefix_with_another_batch_size_than_the_sum_is_refused(self) -> None:
        gaussian_sum = GaussianSum([torch.ones(3)], [MonomialTerm(())])
        with pytest.raises(ValueError, match="batch size 2"):
            BranchingEvent(gaussian_sum, torch.eye(4).expand(2, 4, 4))
        assert BranchingEvent(gaussian_sum, torch.eye(4).expand(3, 4, 4)).select_batch(2).rank == 1

    def test_the_rank_and_the_monomial_counts_come_from_the_sum(self) -> None:
        event = BranchingEvent(self.cz_sum())
        assert event.rank == 2
        assert event.monomial_counts == (1, 4)

    def test_select_batch_restricts_a_batched_prefix(self) -> None:
        prefix = torch.arange(3 * 16, dtype=torch.float64).reshape(3, 4, 4)
        selected = BranchingEvent(self.cz_sum(), prefix).select_batch(2)
        torch.testing.assert_close(selected.sptm_prefix, prefix[2])
        assert selected.gaussian_sum.rank == 2

    def test_select_batch_restricts_a_batched_sum_and_keeps_a_shared_prefix(self) -> None:
        gaussian_sum = GaussianSum(
            [torch.tensor([0.1, 0.2]), torch.tensor([0.3, 0.4])], [MonomialTerm(()), MonomialTerm((0, 1, 2, 3))]
        )
        prefix = torch.eye(4, dtype=torch.float64)
        selected = BranchingEvent(gaussian_sum, prefix).select_batch(1)
        assert selected.sptm_prefix is prefix
        assert selected.gaussian_sum.batch_shape == ()
        torch.testing.assert_close(selected.gaussian_sum.coefficients[1], gaussian_sum.coefficients[1][1])

    def test_select_batch_without_prefix_keeps_no_prefix(self) -> None:
        assert BranchingEvent(self.cz_sum()).select_batch(0).sptm_prefix is None

    def test_repr_shows_the_name_the_rank_and_the_prefix(self) -> None:
        assert repr(BranchingEvent(self.cz_sum())) == "BranchingEvent(name='CZ', rank=2, prefixed=False)"
        assert "prefixed=True" in repr(BranchingEvent(self.cz_sum(), torch.eye(4)))
