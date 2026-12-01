import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.utils.torch_utils import is_traced_outside_torch


class TestIsTracedOutsideTorch:
    @pytest.mark.parametrize(
        "value",
        [
            0.3,
            1,
            1j,
            np.float64(0.3),
            np.array([0.3, 0.4]),
            qml.numpy.array([0.3, 0.4], requires_grad=True),
            torch.tensor([0.3, 0.4]),
            torch.tensor([0.3, 0.4], requires_grad=True),
            [0.3, 0.4],
            None,
        ],
    )
    def test_values_that_torch_can_take(self, value):
        assert is_traced_outside_torch(value) is False

    def test_value_traced_by_autograd(self):
        seen = []

        def function(parameter):
            seen.append(is_traced_outside_torch(parameter))
            seen.append(is_traced_outside_torch(qml.math.cos(parameter) * np.ones((2, 2))))
            return parameter**2

        qml.grad(function)(qml.numpy.array(0.3, requires_grad=True))
        assert seen == [True, True]
