import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.devices.branch_tensor.projector_term import ProjectorTerm
from matchcake.utils.branch_covariance_toolbox import BranchCovarianceToolbox

from ...configs import ATOL_MATRIX_COMPARISON
from .majorana_operator_oracle import MajoranaOperatorOracle

N_WIRES = 3
QUBIT_PAIRS = [(0, 1), (0, 2), (1, 2)]


class TestProjectorTerm:
    @staticmethod
    def dense_projector(first_qubit: int, second_qubit: int) -> np.ndarray:
        """``n_j n_k`` from the PennyLane projector on ``|11>``."""
        return np.asarray(
            qml.matrix(qml.Projector([1, 1], wires=[first_qubit, second_qubit]), wire_order=range(N_WIRES))
        )

    @pytest.mark.parametrize("first_qubit, second_qubit", QUBIT_PAIRS)
    def test_the_expansion_is_the_projector_on_two_occupied_modes(self, first_qubit: int, second_qubit: int) -> None:
        dense = MajoranaOperatorOracle(N_WIRES).term_matrix(ProjectorTerm(first_qubit, second_qubit))
        np.testing.assert_allclose(dense, self.dense_projector(first_qubit, second_qubit), atol=ATOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("first_qubit, second_qubit", QUBIT_PAIRS)
    def test_apply_to_covariance_matches_the_covariance_of_the_projected_state(
        self, first_qubit: int, second_qubit: int
    ) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        state = oracle.gaussian_state(5)
        projected = self.dense_projector(first_qubit, second_qubit) @ state
        projected = projected / np.linalg.norm(projected)
        mapped = ProjectorTerm(first_qubit, second_qubit).apply_to_covariance(torch.as_tensor(oracle.covariance(state)))
        assert isinstance(mapped, torch.Tensor)
        np.testing.assert_allclose(mapped.numpy(), oracle.covariance(projected), atol=ATOL_MATRIX_COMPARISON)

    def test_apply_to_covariance_accepts_leading_batch_axes(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        term = ProjectorTerm(0, 2)
        covariances = torch.as_tensor(np.stack([oracle.covariance(oracle.gaussian_state(seed)) for seed in range(4)]))
        mapped = term.apply_to_covariance(covariances.reshape(2, 2, 2 * N_WIRES, 2 * N_WIRES))
        torch.testing.assert_close(
            mapped,
            BranchCovarianceToolbox.condition_occupied(covariances, 0, 2).reshape(2, 2, 2 * N_WIRES, 2 * N_WIRES),
        )

    def test_apply_to_covariance_is_differentiable(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        covariance = torch.as_tensor(oracle.covariance(oracle.gaussian_state(2))).requires_grad_()
        ProjectorTerm(0, 1).apply_to_covariance(covariance).sum().backward()
        assert covariance.grad is not None
        assert torch.isfinite(covariance.grad).all()

    def test_the_qubits_are_stored_in_increasing_order(self) -> None:
        term = ProjectorTerm(2, 0)
        assert (term.first_qubit, term.second_qubit) == (0, 2)
        assert term.monomial_expansion() == ProjectorTerm(0, 2).monomial_expansion()

    def test_equal_or_negative_qubits_are_refused(self) -> None:
        with pytest.raises(ValueError, match="two distinct qubits"):
            ProjectorTerm(1, 1)
        with pytest.raises(ValueError, match="negative qubit index"):
            ProjectorTerm(-1, 1)

    def test_the_term_is_parity_even_on_the_modes_of_its_two_qubits(self) -> None:
        term = ProjectorTerm(1, 2)
        assert term.is_parity_even
        assert term.support == (2, 3, 4, 5)

    def test_repr_shows_the_qubits(self) -> None:
        assert repr(ProjectorTerm(2, 1)) == "ProjectorTerm(1, 2)"
