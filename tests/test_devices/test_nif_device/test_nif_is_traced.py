import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.devices.nif_device import _is_traced


class TestIsTraced:
    @pytest.mark.parametrize(
        "parameter",
        [
            0.3,
            np.float64(0.3),
            np.array([0.3, 0.4]),
            qml.numpy.array([0.3, 0.4], requires_grad=True),
            qml.numpy.array([0.3, 0.4], requires_grad=False),
            torch.tensor([0.3, 0.4]),
        ],
    )
    def test_untraced_parameters(self, parameter):
        assert _is_traced(parameter) is False

    def test_torch_tensor_that_requires_a_gradient(self):
        assert _is_traced(torch.tensor([0.3, 0.4], requires_grad=True)) is True

    def test_torch_tensor_that_requires_a_gradient_without_gradients_enabled(self):
        with torch.no_grad():
            assert _is_traced(torch.tensor([0.3, 0.4], requires_grad=True)) is False

    def test_value_traced_by_autograd(self):
        seen = []

        def function(parameter):
            seen.append(_is_traced(parameter))
            return parameter**2

        qml.grad(function)(qml.numpy.array(0.3, requires_grad=True))
        assert seen == [True]
