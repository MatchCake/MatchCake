import numpy as np
import pennylane as qml
import torch

from matchcake.matchgate_parameter_sets import MatchgateStandardParams

from ..configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON

BATCH_SIZE = 3


class TestMatchgateStandardParams:
    def test_matrix_layout(self):
        matrix = MatchgateStandardParams(a=1, b=2, c=3, d=4, w=5, x=6, y=7, z=8).matrix()

        assert isinstance(matrix, torch.Tensor)
        assert matrix.dtype == torch.complex128
        np.testing.assert_array_equal(
            matrix.numpy(), np.array([[1, 0, 0, 2], [0, 5, 6, 0], [0, 7, 8, 0], [3, 0, 0, 4]], dtype=complex)
        )

    def test_missing_entries_are_zero(self):
        matrix = MatchgateStandardParams(a=1, d=1).matrix()

        np.testing.assert_array_equal(matrix.numpy(), np.diag([1, 0, 0, 1]).astype(complex))

    def test_batch_of_entries(self):
        values = np.linspace(0.1, 0.9, BATCH_SIZE)

        matrix = MatchgateStandardParams(a=values, d=1.0, w=torch.from_numpy(values)).matrix()

        assert matrix.shape == (BATCH_SIZE, 4, 4)
        np.testing.assert_allclose(matrix[:, 0, 0].numpy(), values, atol=ATOL_MATRIX_COMPARISON)
        np.testing.assert_allclose(matrix[:, 1, 1].numpy(), values, atol=ATOL_MATRIX_COMPARISON)
        np.testing.assert_allclose(matrix[:, 3, 3].numpy(), np.ones(BATCH_SIZE), atol=ATOL_MATRIX_COMPARISON)

    def test_matrix_keeps_the_gradient_of_torch_entries(self):
        entry = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

        matrix = MatchgateStandardParams(a=entry, d=2 * entry).matrix()
        (gradient,) = torch.autograd.grad(torch.real(matrix).sum(), entry)

        assert float(gradient) == 3.0

    def test_entries_traced_by_autograd_stay_traced(self):
        weights = np.arange(16, dtype=float).reshape(4, 4)
        seen = []

        def loss(entries):
            matrix = MatchgateStandardParams(a=entries[0], x=1j * entries[1], z=2.0).matrix()
            seen.append((type(matrix), qml.math.shape(matrix)))
            return qml.math.sum(qml.math.real(matrix) * weights) + qml.math.sum(qml.math.imag(matrix) * weights)

        gradient = qml.grad(loss)(qml.numpy.array([0.3, 0.4], requires_grad=True))

        assert seen[0][0] is not torch.Tensor
        assert seen[0][1] == (4, 4)
        np.testing.assert_allclose(
            gradient, [weights[0, 0], weights[1, 2]], atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    def test_batch_of_entries_traced_by_autograd(self):
        def loss(entries):
            matrix = MatchgateStandardParams(a=entries, d=1.0).matrix(dtype=torch.complex64)
            assert qml.math.shape(matrix) == (BATCH_SIZE, 4, 4)
            assert qml.math.get_dtype_name(matrix) == "complex64"
            return qml.math.sum(qml.math.real(matrix)[:, 0, 0] * np.arange(1, BATCH_SIZE + 1))

        gradient = qml.grad(loss)(qml.numpy.array(np.linspace(0.1, 0.9, BATCH_SIZE), requires_grad=True))

        np.testing.assert_allclose(
            gradient, np.arange(1, BATCH_SIZE + 1), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
