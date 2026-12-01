import numpy as np
import pennylane as qml
import torch

from matchcake.utils.operators import stack_nested


class TestStackNested:
    def test_a_tensor_is_returned_as_it_is(self):
        tensor = torch.tensor([0.3, 0.4])
        array = np.array([0.3, 0.4])

        assert stack_nested(tensor) is tensor
        assert stack_nested(array) is array
        assert stack_nested(0.3) == 0.3

    def test_nested_lists_of_numbers_give_an_array(self):
        stacked = stack_nested([[0.1, 0.2], (0.3, 0.4)])

        np.testing.assert_array_equal(stacked, np.array([[0.1, 0.2], [0.3, 0.4]]))

    def test_torch_scalars_keep_their_gradient(self):
        theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

        stacked = stack_nested([theta, 0.4])
        (gradient,) = torch.autograd.grad(stacked.sum(), theta)

        assert isinstance(stacked, torch.Tensor)
        assert stacked.shape == (2,)
        assert float(gradient) == 1.0

    def test_values_traced_by_autograd_stay_traced(self):
        def function(parameters):
            return qml.math.sum(stack_nested([[parameters[0], 2.0 * parameters[1]], [parameters[1], 1.0]]) ** 2)

        gradient = qml.grad(function)(qml.numpy.array([0.3, 0.4], requires_grad=True))

        np.testing.assert_array_equal(gradient, [2 * 0.3, 8 * 0.4 + 2 * 0.4])
