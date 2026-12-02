import warnings

import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.math import expm
from scipy.linalg import logm as scipy_logm
from torch.autograd import gradcheck

from matchcake.utils.logm import TorchLogm, logm
from matchcake.utils.torch_utils import to_tensor

from ..configs import (
    ATOL_MATRIX_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    GRADCHECK_NONDET_TOL,
    N_RANDOM_TESTS_PER_CASE,
    RTOL_MATRIX_COMPARISON,
    TEST_SEED,
)

NEAR_ZERO, NEAR_INF = 1e-16, 1e0
ROUNDTRIP_RANGES = [
    (-NEAR_INF, NEAR_INF),
    (-NEAR_ZERO, NEAR_ZERO),
    (NEAR_INF / 10, NEAR_INF),
    (-NEAR_INF, -NEAR_INF / 10),
]
TORCH_DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
NUMPY_DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def random_matrix(low: float, high: float, is_complex: bool, seed: int, size: int = 4) -> np.ndarray:
    """Return a matrix whose entries, or their real and imaginary parts, are uniform in [low, high]."""
    draws = np.random.default_rng(seed).uniform(low, high, size=(2, size, size))
    return draws[0] + 1j * draws[1] if is_complex else draws[0]


def orthogonal_matrix(size: int = 6, angle: float = 1.0, seed: int = TEST_SEED) -> np.ndarray:
    """Return a random rotation whose eigenvalues sit within ``angle`` of 1, so none of them is -1."""
    noise = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size))
    generator = noise - noise.T
    return np.asarray(expm(angle * generator / np.linalg.norm(generator, 2)))


def unitary_matrix(size: int = 6, phase: float = 1.0, seed: int = TEST_SEED) -> np.ndarray:
    r"""Return a random unitary whose eigenvalues sit within ``phase`` radians of 1, so none is -1."""
    draws = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(2, size, size))
    noise = draws[0] + 1j * draws[1]
    hermitian = noise + noise.conj().T
    return np.asarray(expm(1j * phase * hermitian / np.linalg.norm(hermitian, 2)))


def non_normal_matrix(size: int = 6, seed: int = TEST_SEED) -> np.ndarray:
    """Return a real matrix that does not commute with its transpose, with eigenvalues near 1."""
    noise = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size))
    return np.asarray(expm(noise / np.linalg.norm(noise, 2)))


def complex_non_normal_matrix(size: int = 6, seed: int = TEST_SEED) -> np.ndarray:
    """Return a complex matrix that does not commute with its adjoint, with eigenvalues near 1."""
    draws = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(2, size, size))
    noise = draws[0] + 1j * draws[1]
    return np.asarray(expm(noise / np.linalg.norm(noise, 2)))


def singular_matrix(size: int = 6) -> np.ndarray:
    """Return a rank deficient matrix, which has no logarithm."""
    return np.linspace(0, 1, num=size**2).reshape(size, size)


def negative_axis_matrix(size: int = 6, seed: int = TEST_SEED) -> np.ndarray:
    """Return an invertible diagonalizable matrix with simple eigenvalues on the negative real axis."""
    eigenvalues = np.linspace(-0.9, 1.4, num=size)
    eigenbasis, _ = np.linalg.qr(np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size)))
    return eigenbasis @ np.diag(eigenvalues) @ eigenbasis.T


def repeated_negative_matrix(size: int = 6, seed: int = TEST_SEED) -> np.ndarray:
    """Return a rotation by a half turn in one plane, whose eigenvalue -1 is repeated."""
    eigenvalues = np.ones(size)
    eigenvalues[:2] = -1.0
    eigenbasis, _ = np.linalg.qr(np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size)))
    return eigenbasis @ np.diag(eigenvalues) @ eigenbasis.T


class TestLogm:
    @pytest.mark.parametrize("seed", range(N_RANDOM_TESTS_PER_CASE))
    @pytest.mark.parametrize("low, high", ROUNDTRIP_RANGES)
    @pytest.mark.parametrize(
        "interface, is_complex",
        [("numpy", False), ("numpy", True), ("torch", False), ("torch", True)],
    )
    def test_roundtrip_with_expm(self, interface, is_complex, low, high, seed):
        x = random_matrix(low, high, is_complex, TEST_SEED + seed)
        tensor = torch.from_numpy(x) if interface == "torch" else x
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            exp_of_log, log_of_exp = expm(logm(tensor)), logm(expm(tensor))
        for result in (exp_of_log, log_of_exp):
            np.testing.assert_allclose(
                np.asarray(result),
                x,
                atol=ATOL_MATRIX_COMPARISON,
                rtol=RTOL_MATRIX_COMPARISON,
            )

    @pytest.mark.parametrize(
        "build_matrix, dtype",
        [
            (orthogonal_matrix, torch.float64),
            (unitary_matrix, torch.complex128),
            (non_normal_matrix, torch.float64),
            (complex_non_normal_matrix, torch.complex128),
            (negative_axis_matrix, torch.float64),
        ],
        ids=["orthogonal", "unitary", "non_normal", "complex_non_normal", "negative_axis"],
    )
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 2)])
    def test_backward(self, build_matrix, dtype, batch_shape):
        n_matrices = int(np.prod(batch_shape))
        matrices = np.stack([build_matrix(size=4, seed=TEST_SEED + index) for index in range(n_matrices)])
        torch_x = torch.tensor(matrices.reshape(*batch_shape, 4, 4), dtype=dtype, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert gradcheck(
                logm,
                (torch_x,),
                eps=GRADCHECK_EPS,
                atol=GRADCHECK_ATOL,
                nondet_tol=GRADCHECK_NONDET_TOL,
                raise_exception=True,
            )

    def test_double_backward_raises(self):
        x = torch.tensor(non_normal_matrix(), requires_grad=True)
        (gradient,) = torch.autograd.grad(logm(x).sum(), x)
        assert not gradient.requires_grad
        with pytest.raises(RuntimeError, match="does not support higher order derivatives"):
            torch.autograd.grad(logm(x).sum(), x, create_graph=True)

    def test_autograd_differentiation_raises(self):
        x = qml.numpy.array(non_normal_matrix(), requires_grad=True)
        np.testing.assert_allclose(
            logm(x),
            scipy_logm(non_normal_matrix()),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        with pytest.raises(TypeError, match="not differentiable with Autograd"):
            qml.grad(lambda matrix: qml.math.sum(qml.math.real(logm(matrix))))(x)

    def test_forward(self):
        x = np.linspace(0, 100, num=6**2).reshape(6, 6) + 50 * np.eye(6)
        x = to_tensor(x)
        res = expm(logm(x))
        torch.testing.assert_close(res, x, check_dtype=False)

    @pytest.mark.parametrize("interface", ["numpy", "torch"])
    @pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
    def test_batch_dimensions(self, interface, batch_shape):
        n_matrices = int(np.prod(batch_shape))
        matrices = np.stack([non_normal_matrix(seed=TEST_SEED + index) for index in range(n_matrices)])
        x = matrices.reshape(*batch_shape, 6, 6)
        result = logm(torch.from_numpy(x) if interface == "torch" else x)
        expected = np.stack([scipy_logm(matrix) for matrix in matrices]).reshape(x.shape)
        np.testing.assert_allclose(
            np.asarray(result),
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("dtype", TORCH_DTYPES)
    @pytest.mark.parametrize("batch_shape", [(), (2,)])
    def test_torch_dtype_is_preserved(self, dtype, batch_shape):
        x = torch.from_numpy(np.broadcast_to(non_normal_matrix(), (*batch_shape, 6, 6)).copy()).to(dtype)
        result = logm(x)
        assert result.dtype == dtype
        torch.testing.assert_close(
            expm(result),
            x,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "dtype, expected_dtype",
        [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
    )
    def test_complex_logarithm_of_real_torch_input_keeps_precision(self, dtype, expected_dtype):
        x = torch.from_numpy(negative_axis_matrix()).to(dtype)
        result = logm(x)
        assert result.dtype == expected_dtype
        torch.testing.assert_close(
            expm(result),
            x.to(expected_dtype),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("dtype", NUMPY_DTYPES)
    @pytest.mark.parametrize("batch_shape", [(), (2,)])
    def test_numpy_dtype_is_preserved(self, dtype, batch_shape):
        x = np.broadcast_to(non_normal_matrix(), (*batch_shape, 6, 6)).astype(dtype)
        result = logm(x)
        assert isinstance(result, np.ndarray)
        assert result.dtype == dtype
        np.testing.assert_allclose(
            expm(result),
            x,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "dtype, expected_dtype",
        [(np.float32, np.complex64), (np.float64, np.complex128)],
    )
    def test_complex_logarithm_of_real_numpy_input_keeps_precision(self, dtype, expected_dtype):
        clean, negative = orthogonal_matrix().astype(dtype), negative_axis_matrix().astype(dtype)
        x = np.stack([clean, negative])
        result = logm(x)
        assert result.dtype == expected_dtype
        np.testing.assert_allclose(
            expm(result),
            x,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_integer_numpy_input_gives_double_precision(self):
        result = logm(2 * np.eye(3, dtype=int))
        assert result.dtype == np.float64
        np.testing.assert_allclose(
            result,
            np.log(2) * np.eye(3),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_object_numpy_input_gives_double_precision_complex(self):
        x = non_normal_matrix()
        result = logm(x.astype(object))
        assert result.dtype == np.complex128
        np.testing.assert_allclose(
            result,
            scipy_logm(x),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("shape", [(), (3,), (3, 4), (6, 3)])
    def test_numpy_input_that_is_not_square_raises(self, shape):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError):
                logm(np.ones(shape))

    @pytest.mark.parametrize("shape", [(3,), (3, 4)])
    def test_torch_input_that_is_not_square_raises(self, shape):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(AssertionError):
                logm(torch.ones(shape))

    @pytest.mark.parametrize("dtype", TORCH_DTYPES)
    def test_torch_gradient_dtype_is_preserved(self, dtype):
        x = torch.from_numpy(non_normal_matrix()).to(dtype).requires_grad_()
        logm(x).abs().sum().backward()
        assert x.grad.dtype == dtype
        assert torch.isfinite(torch.view_as_real(x.grad) if x.grad.is_complex() else x.grad).all()

    @pytest.mark.parametrize("interface", ["numpy", "torch"])
    def test_singular_input_warns(self, interface):
        x = singular_matrix()
        if interface == "torch":
            x = to_tensor(x)
        with pytest.warns(RuntimeWarning, match="undefined for the numerically singular input matrix"):
            logm(x)

    def test_singular_batch_warns_with_its_indices(self):
        clean, defective = orthogonal_matrix(), singular_matrix()
        with pytest.warns(RuntimeWarning, match=r"singular input matrices at batch indices 1, 3"):
            logm(np.stack([clean, defective, clean, defective]))

    def test_singular_threshold_follows_the_input_precision(self):
        x = np.diag([1.0, 1e-7])
        with pytest.warns(RuntimeWarning, match="numerically singular"):
            logm(x.astype(np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            logm(x)

    @pytest.mark.filterwarnings("ignore:The logm input matrix is exactly singular")
    def test_singular_input_gets_a_single_warning(self):
        x = torch.tensor(np.diag([0.0, -1.0, -1.0]), requires_grad=True)
        with pytest.warns(RuntimeWarning) as records:
            logm(x)
        messages = [str(record.message) for record in records if "matrix logarithm" in str(record.message)]
        assert len(messages) == 1
        assert "numerically singular" in messages[0]

    @pytest.mark.parametrize("interface", ["numpy", "torch"])
    def test_ill_conditioned_invertible_input_is_accepted(self, interface):
        eigenvalues = np.array([1.0, 1e-13])
        x = np.diag(eigenvalues)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = logm(torch.from_numpy(x) if interface == "torch" else x)
        np.testing.assert_allclose(
            np.asarray(result),
            np.diag(np.log(eigenvalues)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.filterwarnings("ignore:The logm input matrix is exactly singular")
    def test_integer_input_is_checked(self):
        with pytest.warns(RuntimeWarning, match="numerically singular"):
            logm(np.ones((3, 3), dtype=int))

    @pytest.mark.parametrize(
        "build_matrix, dtype",
        [(repeated_negative_matrix, torch.float64), (negative_axis_matrix, torch.complex128)],
        ids=["real_repeated", "complex_simple"],
    )
    def test_negative_axis_warns_when_differentiating(self, build_matrix, dtype):
        x = torch.tensor(build_matrix(), dtype=dtype, requires_grad=True)
        with pytest.warns(RuntimeWarning, match="is not differentiable for the input matrix") as records:
            logm(x)
        assert records[0].filename == __file__

    def test_negative_axis_batch_warns_with_its_indices(self):
        clean, simple, repeated = orthogonal_matrix(), negative_axis_matrix(), repeated_negative_matrix()
        x = torch.tensor(np.stack([clean, repeated, simple, repeated]), requires_grad=True)
        with pytest.warns(RuntimeWarning, match=r"input matrices at batch indices 1, 3,"):
            logm(x)

    def test_simple_negative_eigenvalue_of_real_input_is_silent_when_differentiating(self):
        x = torch.tensor(negative_axis_matrix(), requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            logm(x).abs().sum().backward()
        assert torch.isfinite(x.grad).all()

    @pytest.mark.parametrize("interface", ["numpy", "torch", "torch_no_grad"])
    def test_negative_axis_is_silent_without_gradient(self, interface):
        x = repeated_negative_matrix()
        tensor = x if interface == "numpy" else torch.tensor(x, requires_grad=interface == "torch_no_grad")
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("error", RuntimeWarning)
            result = logm(tensor)
        np.testing.assert_allclose(
            np.asarray(expm(result)),
            x,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("build_matrix", [singular_matrix, repeated_negative_matrix], ids=["singular", "negative"])
    def test_spectrum_check_can_be_skipped(self, build_matrix):
        x = torch.tensor(build_matrix(), requires_grad=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="The (principal )?matrix logarithm", category=RuntimeWarning)
            assert logm(x, check_spectrum=False).shape == x.shape

    @pytest.mark.parametrize("dtype", TORCH_DTYPES)
    def test_adjoint_dtype(self, dtype):
        torch_x = torch.from_numpy(non_normal_matrix()).to(dtype)
        grads = torch.from_numpy(non_normal_matrix(seed=TEST_SEED + 1)).to(dtype)
        res = TorchLogm._torch_adjoint(torch_x, grads, TorchLogm._torch_logm_scipy)
        assert res.dtype == dtype
