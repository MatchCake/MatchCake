import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.operations import Rxx

from ..configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON

THETA = 0.7
BATCH_SIZE = 3


class TestRxx:
    @pytest.mark.parametrize("theta", [THETA, np.float64(THETA), np.array(THETA), torch.tensor(THETA)])
    def test_matrix_is_that_of_ising_xx(self, theta):
        gate = Rxx(theta, wires=[0, 1])

        assert gate.num_params == 1
        assert gate.ndim_params == (0,)
        assert gate.data[0] is theta
        assert isinstance(gate.matrix(), torch.Tensor)
        assert gate.matrix().dtype == torch.complex128
        np.testing.assert_allclose(
            gate.matrix().numpy(),
            qml.matrix(qml.IsingXX(THETA, wires=[0, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_batch_of_angles(self):
        thetas = np.linspace(0.1, 1.3, BATCH_SIZE)
        gate = Rxx(thetas, wires=[0, 1])

        assert gate.batch_size == BATCH_SIZE
        np.testing.assert_allclose(
            gate.matrix().numpy(),
            qml.matrix(qml.IsingXX(thetas, wires=[0, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_default_dtype_is_the_dtype_of_the_matrix(self):
        gate = Rxx(torch.tensor(THETA), wires=[0, 1], default_dtype=torch.complex64)

        assert gate.matrix().dtype == torch.complex64

    def test_matrix_of_a_torch_angle_is_differentiable(self):
        def loss(theta: torch.Tensor) -> torch.Tensor:
            weights = torch.arange(16, dtype=torch.float64).reshape(4, 4)
            matrix = Rxx(theta, wires=[0, 1]).matrix()
            return (torch.real(matrix) * weights).sum() + (torch.imag(matrix) * weights).sum()

        assert torch.autograd.gradcheck(loss, (torch.tensor(THETA, dtype=torch.float64, requires_grad=True),))

    def test_the_angle_has_a_two_term_shift_rule(self):
        gate = Rxx(THETA, wires=[0, 1])

        assert gate.grad_method == "A"
        assert gate.parameter_frequencies == [(1.0,)]

    def test_bind_new_parameters_gives_the_gate_of_the_new_angle(self):
        gate = Rxx(THETA, wires=[1, 2])
        gate.matrix()

        bound = qml.ops.functions.bind_new_parameters(gate, [2 * THETA])

        assert type(bound) is Rxx
        assert bound.wires == gate.wires
        np.testing.assert_allclose(
            bound.matrix().numpy(),
            qml.matrix(qml.IsingXX(2 * THETA, wires=[0, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_decomposition_is_the_qubit_unitary_of_the_matrix(self):
        (unitary,) = Rxx(THETA, wires=[1, 2]).decomposition()

        assert isinstance(unitary, qml.QubitUnitary)
        np.testing.assert_allclose(
            qml.matrix(unitary),
            qml.matrix(qml.IsingXX(THETA, wires=[0, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_an_angle_traced_by_autograd_stays_traced(self):
        weights = np.arange(16, dtype=float).reshape(4, 4)

        def loss(theta):
            matrix = Rxx(theta, wires=[0, 1]).matrix()
            assert not isinstance(matrix, torch.Tensor)
            return qml.math.sum(qml.math.real(matrix) * weights) + qml.math.sum(qml.math.imag(matrix) * weights)

        gradient = qml.grad(loss)(qml.numpy.array(THETA, requires_grad=True))
        # d/dtheta of cos(theta/2) on the diagonal and of -sin(theta/2) on the anti-diagonal
        expected = -0.5 * np.sin(THETA / 2) * np.trace(weights) - 0.5 * np.cos(THETA / 2) * np.trace(weights[::-1])

        np.testing.assert_allclose(gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_random_params(self):
        assert Rxx.random_params(seed=0).shape == (1,)
        assert Rxx.random_params(batch_size=BATCH_SIZE, seed=0).shape == (BATCH_SIZE, 1)
