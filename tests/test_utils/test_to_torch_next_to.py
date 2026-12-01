import warnings

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.utils.torch_utils import to_torch_next_to

from ..configs import ATOL_SCALAR_COMPARISON


class TestToTorchNextTo:
    @pytest.mark.parametrize(
        "value",
        [np.arange(4.0, dtype=np.float32), qml.numpy.arange(4.0)],
        ids=["numpy", "pennylane-numpy"],
    )
    def test_array_next_to_a_torch_tensor_becomes_a_torch_tensor(self, value):
        out = to_torch_next_to(value, torch.zeros(2, dtype=torch.float64))
        assert isinstance(out, torch.Tensor)
        assert qml.math.get_dtype_name(out) == qml.math.get_dtype_name(value)
        np.testing.assert_allclose(out.numpy(), np.arange(4.0), atol=ATOL_SCALAR_COMPARISON)

    @pytest.mark.parametrize("reference", [np.zeros(2), qml.numpy.zeros(2), 1.0], ids=["numpy", "pennylane", "float"])
    def test_array_next_to_another_array_is_left_as_it_is(self, reference):
        value = qml.numpy.arange(4.0)
        assert to_torch_next_to(value, reference) is value

    def test_torch_tensor_is_left_as_it_is(self):
        value = torch.arange(4.0, requires_grad=True)
        assert to_torch_next_to(value, torch.zeros(2)) is value

    def test_value_traced_by_autograd_is_left_as_it_is(self):
        def loss(x):
            assert to_torch_next_to(x, torch.zeros(2)) is x
            return qml.math.sum(x)

        qml.grad(loss)(qml.numpy.arange(4.0, requires_grad=True))

    def test_product_with_a_torch_tensor_does_not_warn(self):
        reference = torch.eye(2, dtype=torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = qml.math.einsum("ij,jk->ik", to_torch_next_to(qml.numpy.eye(2), reference), reference)
        assert isinstance(out, torch.Tensor)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")
    def test_array_goes_to_the_device_of_the_torch_tensor(self):  # pragma: no cover
        out = to_torch_next_to(np.arange(4.0), torch.zeros(2, device="cuda"))
        assert out.device.type == "cuda"
