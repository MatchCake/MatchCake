import warnings

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.utils.torch_utils import cast_keeping_trace

from ..configs import ATOL_SCALAR_COMPARISON


class TestCastKeepingTrace:
    @pytest.mark.parametrize(
        "value",
        [np.array([0.5, 1.5], dtype=np.float32), qml.numpy.array([0.5, 1.5]), torch.tensor([0.5, 1.5])],
        ids=["numpy", "pennylane-numpy", "torch"],
    )
    def test_value_that_is_not_traced_is_cast_in_its_library(self, value):
        out = cast_keeping_trace(value, "complex128")
        assert type(out) is type(value)
        assert qml.math.get_dtype_name(out) == "complex128"
        np.testing.assert_allclose(np.asarray(out), [0.5, 1.5], atol=ATOL_SCALAR_COMPARISON)

    def test_torch_tensor_keeps_its_gradient(self):
        value = torch.tensor([0.5, 1.5], dtype=torch.float64, requires_grad=True)
        out = cast_keeping_trace(value, "complex128")
        assert out.dtype == torch.complex128
        assert out.requires_grad

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("shape", [(), (2,), (3, 2)])
    def test_traced_value_takes_the_dtype(self, dtype, shape):
        def loss(x):
            out = cast_keeping_trace(x, "complex128")
            assert qml.math.get_dtype_name(out) == "complex128"
            assert qml.math.shape(out) == shape
            return qml.math.sum(qml.math.real(out))

        qml.grad(loss)(qml.numpy.array(np.full(shape, 0.5, dtype=dtype), requires_grad=True))

    def test_gradient_through_a_complex_cast_does_not_warn(self):
        def loss(x):
            return qml.math.sum(qml.math.real((1.0 + 2.0j) * cast_keeping_trace(qml.math.sin(x), "complex128")))

        x = qml.numpy.array([0.5, 1.5], requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gradient = qml.grad(loss)(x)
        np.testing.assert_allclose(gradient, np.cos([0.5, 1.5]), atol=ATOL_SCALAR_COMPARISON)
