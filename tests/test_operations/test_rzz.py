import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.operations import Rzz

from ..configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON


class TestRzz:
    @pytest.mark.parametrize("theta", [0.0, np.pi, 2 * np.pi, torch.tensor(np.pi)])
    def test_matrix_is_that_of_ising_zz(self, theta):
        gate = Rzz(theta, wires=[0, 1])

        assert gate.num_params == 1
        assert gate.data[0] is theta
        assert isinstance(gate.matrix(), torch.Tensor)
        np.testing.assert_allclose(
            gate.matrix().numpy(),
            qml.matrix(qml.IsingZZ(float(theta), wires=[0, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_an_angle_that_does_not_give_a_matchgate_is_refused(self):
        with pytest.raises(ValueError, match="determinant constraint"):
            Rzz(0.3, wires=[0, 1])

    def test_the_angle_is_not_differentiable_by_a_gradient_transform(self):
        # the gate is a matchgate for multiples of pi only, so its angle cannot be shifted
        assert Rzz(np.pi, wires=[0, 1]).grad_method is None

    def test_an_angle_traced_by_autograd_is_checked_by_its_value(self):
        def build(theta):
            return qml.math.real(Rzz(theta, wires=[0, 1]).matrix()[0, 0])

        gradient = qml.grad(build)(qml.numpy.array(np.pi, requires_grad=True))

        # d/dtheta of cos(theta/2)
        np.testing.assert_allclose(gradient, -0.5, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)
        with pytest.raises(ValueError, match="determinant constraint"):
            qml.grad(build)(qml.numpy.array(0.3, requires_grad=True))

    def test_random_params_are_multiples_of_pi(self):
        params = Rzz.random_params(batch_size=5, seed=0)

        assert params.shape == (5, 1)
        np.testing.assert_allclose(params % np.pi, 0.0, atol=ATOL_MATRIX_COMPARISON)
