import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DecompositionUndefinedError

from matchcake.operations.single_particle_transition_matrices import SingleParticleTransitionMatrixOperation

from ...configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON, TEST_SEED


class TestSptmTracedValues:
    def test_stack_angles_broadcasts_the_angles_without_batch(self):
        thetas = torch.linspace(0.1, 0.9, 3, dtype=torch.float64, requires_grad=True)

        stacked = SingleParticleTransitionMatrixOperation.stack_angles([thetas, 0.5])
        (gradient,) = torch.autograd.grad(stacked[:, 0].sum(), thetas)

        assert stacked.shape == (3, 2)
        np.testing.assert_allclose(stacked[:, 1].detach().numpy(), 0.5, atol=ATOL_MATRIX_COMPARISON)
        np.testing.assert_array_equal(gradient.numpy(), np.ones(3))
        np.testing.assert_array_equal(
            SingleParticleTransitionMatrixOperation.stack_angles([0.1, 0.2]), np.array([0.1, 0.2])
        )

    @pytest.mark.parametrize("batch_size", [None, 3])
    @pytest.mark.parametrize("first_wire", [0, 1, 2])
    def test_pad_of_a_matrix_traced_by_autograd(self, batch_size, first_wire):
        rng = np.random.default_rng(TEST_SEED)
        shape = (4, 4) if batch_size is None else (batch_size, 4, 4)
        values = rng.normal(size=shape)
        weights = rng.normal(size=(8, 8))
        seen = []

        def loss(matrix):
            operation = SingleParticleTransitionMatrixOperation(matrix, wires=[first_wire, first_wire + 1])
            padded = operation.pad(range(4)).sptm_matrix()
            seen.append(qml.math.toarray(qml.math.unwrap(padded)))
            return qml.math.sum(padded * weights)

        gradient = qml.grad(loss)(qml.numpy.array(values, requires_grad=True))

        expected = np.zeros((*shape[:-2], 8, 8))
        expected[...] = np.eye(8)
        block = slice(2 * first_wire, 2 * first_wire + 4)
        expected[..., block, block] = values
        np.testing.assert_allclose(seen[0], expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)
        np.testing.assert_allclose(
            gradient,
            np.broadcast_to(weights[block, block], shape),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_decomposition_of_a_matrix_traced_by_autograd_is_undefined(self):
        def loss(matrix):
            SingleParticleTransitionMatrixOperation(matrix, wires=[0, 1]).decomposition()
            return qml.math.sum(matrix)

        with pytest.raises(DecompositionUndefinedError, match="traced outside torch"):
            qml.grad(loss)(qml.numpy.array(np.eye(4), requires_grad=True))
