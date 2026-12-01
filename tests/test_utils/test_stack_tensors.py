import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.utils.operators import stack_tensors

from ..configs import ATOL_SCALAR_COMPARISON


class TestStackTensors:
    def test_numbers_and_arrays_give_an_array(self):
        stacked = stack_tensors([0.1, np.float64(0.2), np.array(0.3)])

        assert isinstance(stacked, np.ndarray)
        np.testing.assert_array_equal(stacked, [0.1, 0.2, 0.3])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_a_number_takes_the_dtype_of_the_torch_tensors(self, dtype: torch.dtype):
        tensor = torch.tensor(0.3, dtype=dtype)

        stacked = stack_tensors([tensor, 1.1, 2])

        assert stacked.dtype == dtype
        torch.testing.assert_close(stacked, torch.tensor([0.3, 1.1, 2.0], dtype=dtype))

    def test_a_number_is_not_rounded_to_single_precision(self):
        stacked = stack_tensors([torch.tensor(0.3, dtype=torch.float64), 1.1])

        assert float(stacked[1]) == 1.1

    def test_an_array_keeps_its_precision(self):
        stacked = stack_tensors([torch.tensor(0.3, dtype=torch.float32), np.float64(1.1)])

        assert stacked.dtype == torch.float64
        assert float(stacked[1]) == 1.1

    def test_a_number_next_to_an_integer_tensor_is_double_precision(self):
        stacked = stack_tensors([torch.tensor(1), 1.1])

        assert stacked.dtype == torch.float64
        assert float(stacked[1]) == 1.1

    def test_complex_and_real_tensors_are_promoted(self):
        stacked = stack_tensors([torch.tensor(1j, dtype=torch.complex128), torch.tensor(0.5, dtype=torch.float64)])

        assert stacked.dtype == torch.complex128

    def test_axis_and_gradient(self):
        tensor = torch.tensor([0.3, 0.4], dtype=torch.float64, requires_grad=True)

        stacked = stack_tensors([tensor, np.array([1.0, 2.0])], axis=-1)
        (gradient,) = torch.autograd.grad((stacked[:, 0] * torch.tensor([2.0, 3.0])).sum(), tensor)

        assert stacked.shape == (2, 2)
        np.testing.assert_array_equal(gradient.numpy(), [2.0, 3.0])
        np.testing.assert_array_equal(stacked[:, 1].detach().numpy(), [1.0, 2.0])

    def test_values_traced_by_autograd_stay_traced(self):
        def function(parameters):
            return qml.math.sum(stack_tensors([parameters[0], 3.0 * parameters[1]], axis=-1) ** 2)

        gradient = qml.grad(function)(qml.numpy.array([0.3, 0.4], requires_grad=True))

        np.testing.assert_allclose(gradient, [0.6, 7.2], atol=ATOL_SCALAR_COMPARISON)

    def test_numpy_batch_next_to_a_torch_scalar(self):
        scalar = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)

        for values in ([np.array([0.1, 0.2, 0.3]), scalar], [scalar, np.array([0.1, 0.2, 0.3])]):
            stacked = stack_tensors(values, axis=-1)
            (gradient,) = torch.autograd.grad(stacked.sum(), scalar)

            assert stacked.shape == (3, 2)
            assert float(gradient) == 3.0

    def test_numpy_batch_next_to_a_value_traced_by_autograd(self):
        batch = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        def function(scalar):
            first, second = stack_tensors([batch, scalar], axis=-1), stack_tensors([scalar, batch], axis=-1)
            assert qml.math.shape(first) == qml.math.shape(second) == (3, 2)
            return qml.math.sum(first[:, 1] * np.array([1.0, 2.0, 3.0])) + qml.math.sum(second[:, 0])

        gradient = qml.grad(function)(qml.numpy.array(0.4, requires_grad=True))

        np.testing.assert_allclose(gradient, 9.0, atol=ATOL_SCALAR_COMPARISON)

    def test_a_batch_of_one_is_broadcast_on_either_side(self):
        batch, single = np.array([0.1, 0.2, 0.3]), np.array([0.5])

        np.testing.assert_array_equal(stack_tensors([single, batch], axis=-1)[:, 0], np.full(3, 0.5))
        np.testing.assert_array_equal(stack_tensors([batch, single], axis=-1)[:, 1], np.full(3, 0.5))
        assert stack_tensors([torch.from_numpy(single), torch.from_numpy(batch)], axis=-1).shape == (3, 2)
        assert stack_tensors([np.float32(0.5), np.zeros(3, dtype=np.float32)]).dtype == np.float32
