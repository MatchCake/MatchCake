import warnings
from typing import Any

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.operations import CompRxRx, CompRyRy, CompRzRz, MatchgateOperation
from matchcake.operations.comp_rotations import CompRotation
from matchcake.operations.single_particle_transition_matrices import SptmCompRxRx, SptmCompRyRy, SptmCompRzRz

from ..configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON, TEST_SEED

BATCH_SIZE = 3
ROTATIONS = {"XX": CompRxRx, "YY": CompRyRy, "ZZ": CompRzRz}
SPTM_ROTATIONS = {"XX": SptmCompRxRx, "YY": SptmCompRyRy, "ZZ": SptmCompRzRz}
SINGLE_QUBIT_ROTATIONS = {"X": qml.RX, "Y": qml.RY, "Z": qml.RZ}
ANGLES = np.array([0.3, 1.1])
OTHER_ANGLES = np.array([0.7, 0.2])


@pytest.mark.parametrize("directions", list(ROTATIONS))
class TestCompRotations:
    @staticmethod
    def _expected_matrix(angles: np.ndarray, directions: str) -> np.ndarray:
        outer = qml.matrix(SINGLE_QUBIT_ROTATIONS[directions[1]](angles[0], wires=0))
        inner = qml.matrix(SINGLE_QUBIT_ROTATIONS[directions[0]](angles[1], wires=0))
        matrix = np.zeros((4, 4), dtype=complex)
        matrix[np.ix_([0, 3], [0, 3])] = outer
        matrix[np.ix_([1, 2], [1, 2])] = inner
        return matrix

    @pytest.fixture
    def rng(self) -> np.random.Generator:
        return np.random.default_rng(TEST_SEED)

    def test_data_is_the_two_angles(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[0, 1])

        assert gate.num_params == 2
        assert gate.ndim_params == (0, 0)
        assert len(gate.data) == 2
        assert gate.hyperparameters == {"directions": directions}
        np.testing.assert_array_equal(np.stack(gate.data), ANGLES)
        np.testing.assert_array_equal(gate.get_implicit_parameters(), ANGLES)

    @pytest.mark.parametrize(
        "make_gate",
        [
            lambda gate_class: gate_class(ANGLES.copy(), wires=[0, 1]),
            lambda gate_class: gate_class(ANGLES.copy(), [0, 1]),
            lambda gate_class: gate_class(ANGLES[0], ANGLES[1], wires=[0, 1]),
            lambda gate_class: gate_class(ANGLES[0], ANGLES[1], [0, 1]),
            lambda gate_class: gate_class(params=ANGLES.copy(), wires=[0, 1]),
            lambda gate_class: gate_class([ANGLES[0], ANGLES[1]], wires=[0, 1]),
            lambda gate_class: gate_class(torch.from_numpy(ANGLES.copy()), wires=[0, 1]),
        ],
    )
    def test_every_form_of_the_arguments_gives_the_same_matchgate(self, directions: str, make_gate):
        gate = make_gate(ROTATIONS[directions])
        matrix = gate.matrix()

        assert isinstance(matrix, torch.Tensor)
        assert matrix.dtype == torch.complex128
        assert gate.wires == qml.wires.Wires([0, 1])
        np.testing.assert_allclose(
            matrix.numpy(),
            self._expected_matrix(ANGLES, directions),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "make_gate",
        [
            lambda directions: CompRotation(ANGLES.copy(), directions, [0, 1]),
            lambda directions: CompRotation(ANGLES.copy(), list(directions), wires=[0, 1]),
            lambda directions: CompRotation(ANGLES[0], ANGLES[1], directions=directions, wires=[0, 1]),
            lambda directions: CompRotation(params=ANGLES.copy(), directions=directions, wires=[0, 1]),
        ],
    )
    def test_directions_given_to_the_base_class(self, directions: str, make_gate):
        gate = make_gate(directions)

        assert gate._directions == directions
        np.testing.assert_allclose(
            gate.matrix().numpy(),
            self._expected_matrix(ANGLES, directions),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_mixed_directions(self, directions: str):
        mixed: Any = directions[0] + {"X": "Y", "Y": "Z", "Z": "X"}[directions[1]]
        if mixed == "ZX":
            pytest.skip("M(Rz, Rx) does not satisfy the determinant constraint for generic angles")
        gate = CompRotation(ANGLES.copy(), directions=list(mixed), wires=[0, 1])

        np.testing.assert_allclose(
            gate.matrix().numpy(),
            self._expected_matrix(ANGLES, mixed),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_missing_directions_are_refused(self, directions: str):
        with pytest.raises(ValueError, match="requires two directions"):
            CompRotation(ANGLES.copy(), wires=[0, 1])

    def test_too_many_dimensions_are_refused(self, directions: str):
        with pytest.raises(ValueError, match="Invalid number of dimensions"):
            ROTATIONS[directions](np.zeros((2, 2, 2)), wires=[0, 1])

    def test_a_scalar_is_not_two_angles(self, directions: str):
        with pytest.raises(ValueError, match="requires 2 angles; got 1"):
            ROTATIONS[directions](np.array(0.3), wires=[0, 1])

    @pytest.mark.parametrize("backend", ["numpy", "torch"])
    def test_batch_of_angles(self, directions: str, backend: str, rng: np.random.Generator):
        angles = rng.uniform(0.1, 3.0, size=(BATCH_SIZE, 2))
        gate = ROTATIONS[directions](torch.from_numpy(angles) if backend == "torch" else angles, wires=[0, 1])
        split = ROTATIONS[directions](angles[:, 0], angles[:, 1], wires=[0, 1])
        broadcast = ROTATIONS[directions](angles[:, 0], angles[0, 1], wires=[0, 1])

        assert gate.batch_size == BATCH_SIZE
        assert split.batch_size == BATCH_SIZE
        assert broadcast.batch_size == BATCH_SIZE
        for index in range(BATCH_SIZE):
            expected = self._expected_matrix(angles[index], directions)
            np.testing.assert_allclose(
                gate.matrix()[index].numpy(), expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )
            np.testing.assert_allclose(
                split.matrix()[index].numpy(), expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )
            np.testing.assert_allclose(
                broadcast.matrix()[index].numpy(),
                self._expected_matrix(np.array([angles[index, 0], angles[0, 1]]), directions),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=RTOL_MATRIX_COMPARISON,
            )

    def test_matrix_is_computed_once(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[0, 1])

        assert gate.matrix() is gate.matrix()

    def test_matrix_in_another_wire_order(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[0, 1])
        swap = qml.matrix(qml.SWAP(wires=[0, 1]))

        np.testing.assert_allclose(
            np.asarray(gate.matrix(wire_order=[1, 0])),
            swap @ self._expected_matrix(ANGLES, directions) @ swap,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        assert gate.matrix(wire_order=[0, 1]) is gate.matrix()

    def test_default_dtype_is_the_dtype_of_the_matrix(self, directions: str):
        gate = ROTATIONS[directions](torch.from_numpy(ANGLES.copy()), wires=[0, 1], default_dtype=torch.complex64)

        assert gate.matrix().dtype == torch.complex64

    def test_matrix_of_torch_angles_is_differentiable(self, directions: str):
        angles = torch.from_numpy(ANGLES.copy()).requires_grad_()

        def loss(values: torch.Tensor) -> torch.Tensor:
            weights = torch.arange(16, dtype=torch.float64).reshape(4, 4)
            return (torch.real(ROTATIONS[directions](values, wires=[0, 1]).matrix()) * weights).sum()

        assert torch.autograd.gradcheck(loss, (angles,))

    def test_decomposition_is_the_qubit_unitary_of_the_matrix(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[2, 3])

        (unitary,) = gate.decomposition()

        assert isinstance(unitary, qml.QubitUnitary)
        assert unitary.wires == gate.wires
        np.testing.assert_allclose(
            qml.matrix(unitary),
            self._expected_matrix(ANGLES, directions),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_bind_new_parameters_gives_the_gate_of_the_new_angles(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[2, 3])
        gate.matrix()
        gate.single_particle_transition_matrix

        bound = qml.ops.functions.bind_new_parameters(gate, list(OTHER_ANGLES))

        assert type(bound) is ROTATIONS[directions]
        assert bound.wires == gate.wires
        np.testing.assert_array_equal(np.stack(bound.data), OTHER_ANGLES)
        np.testing.assert_allclose(
            bound.matrix().numpy(),
            self._expected_matrix(OTHER_ANGLES, directions),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        np.testing.assert_allclose(
            np.real(bound.single_particle_transition_matrix.numpy()),
            SPTM_ROTATIONS[directions].compute_sptm(OTHER_ANGLES),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        np.testing.assert_allclose(
            gate.matrix().numpy(),
            self._expected_matrix(ANGLES, directions),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_to_sptm_operation_keeps_the_angles(self, directions: str):
        theta = torch.tensor(ANGLES[0], requires_grad=True)
        gate = ROTATIONS[directions](theta, ANGLES[1], wires=[0, 1])

        sptm = gate.to_sptm_operation()

        assert type(sptm) is SPTM_ROTATIONS[directions]
        assert sptm.data[0] is theta
        assert not sptm.hyperparameters["clip_angles"]
        np.testing.assert_allclose(
            sptm.sptm_matrix().detach().numpy(),
            np.real(gate.single_particle_transition_matrix.detach().numpy()),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_the_angles_are_shifted_one_at_a_time(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[0, 1])
        identity = MatchgateOperation(np.eye(4), wires=[0, 1])

        assert gate.grad_method == "A"
        assert gate.parameter_frequencies == [(0.5, 1.0), (0.5, 1.0)]
        assert identity.grad_method is None

    def test_angles_traced_by_autograd_stay_traced(self, directions: str):
        weights = np.arange(16, dtype=float).reshape(4, 4)

        def loss(angles):
            gate = ROTATIONS[directions](angles[0], angles[1], wires=[0, 1])
            assert not isinstance(gate.matrix(), torch.Tensor)
            return qml.math.sum(qml.math.real(gate.matrix()) * weights)

        def torch_loss(angles: torch.Tensor) -> torch.Tensor:
            return (torch.real(ROTATIONS[directions](angles, wires=[0, 1]).matrix()) * torch.from_numpy(weights)).sum()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gradient = qml.grad(loss)(qml.numpy.array(ANGLES, requires_grad=True))
        torch_angles = torch.from_numpy(ANGLES.copy()).requires_grad_()
        (expected,) = torch.autograd.grad(torch_loss(torch_angles), torch_angles)

        np.testing.assert_allclose(gradient, expected.numpy(), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_repr_and_label_show_the_angles(self, directions: str):
        gate = ROTATIONS[directions](ANGLES.copy(), wires=[0, 1])

        assert repr(gate) == f"{type(gate).__name__}({ANGLES[0]!r}, {ANGLES[1]!r}, wires=[0, 1])"
        assert gate.label(decimals=2) == f"{type(gate).__name__}\n(0.30,\n1.10)"
