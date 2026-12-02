import warnings
from typing import Callable, Optional

import numpy as np
import pennylane as qml
import torch
from autograd.extend import Box as AutogradBox
from scipy.linalg import logm as scipy_logm

from ..typing import TensorLike


def _numpy_logm(array: np.ndarray) -> np.ndarray:
    """Compute the principal logarithm of a (batch of) matrix/matrices with SciPy.

    The result keeps the precision of the input. It is complex when the input is complex or when the
    logarithm of a real input is, which happens when an eigenvalue is real and negative. An integer
    input is treated as double precision, and any other non floating input as double precision complex.

    :param array: The square matrix/matrices, shape (..., n, n).
    :type array: np.ndarray
    :return: The logarithm(s), shape (..., n, n).
    :rtype: np.ndarray
    """
    real_dtype = array.real.dtype if array.dtype.kind in "fc" else np.dtype(float)
    is_complex = array.dtype.kind not in "fiub"
    # SciPy leaves a spurious imaginary part on single precision inputs, so compute in double.
    batch = array.astype(complex if is_complex else float).reshape(-1, *array.shape[-2:])
    result = np.stack([np.asarray(scipy_logm(matrix)) for matrix in batch]).reshape(array.shape)
    is_complex = is_complex or np.iscomplexobj(result)
    return result.astype(np.result_type(real_dtype, np.complex64) if is_complex else real_dtype)


class TorchLogm(torch.autograd.Function):
    """
    Computes the matrix logarithm of input tensors and supports the computation of gradients
    through the operation.

    This class implements a custom torch.autograd.Function to compute the
    matrix logarithm for square matrices or batches of square matrices. The
    forward and backward passes are explicitly defined, utilizing functions
    provided by SciPy for numerical stability. This implementation supports real
    and complex data types.

    See: https://github.com/pytorch/pytorch/issues/9983#issuecomment-891777620
    """

    @staticmethod
    def _torch_logm_scipy(tensor: torch.Tensor) -> torch.Tensor:
        """Compute the principal logarithm of a (batch of) matrix/matrices with SciPy.

        The result keeps the precision of the input. It is complex when the input is complex or when
        the logarithm of a real input is, which happens when an eigenvalue is real and negative.

        :param tensor: The square matrix/matrices, shape (..., n, n).
        :type tensor: torch.Tensor
        :return: The logarithm(s), shape (..., n, n), on the device of the input.
        :rtype: torch.Tensor
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, message="logm result may be inaccurate")
            result = _numpy_logm(tensor.detach().cpu().numpy())
        return torch.from_numpy(result).to(tensor.device)

    @staticmethod
    def _torch_adjoint(
        inputs: torch.Tensor,
        grads: torch.Tensor,
        function: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        r"""Pull the gradient of the output of a matrix function back to its input.

        The adjoint of the Fréchet derivative of :math:`f` at :math:`A` applied to :math:`G` is the
        conjugate of the upper right block of

        .. math::
            f\begin{pmatrix} A^T & \overline{G} \\ 0 & A^T \end{pmatrix}.

        Conjugating around the call, rather than using :math:`A^\dagger` and :math:`G` directly, keeps
        the result right when an eigenvalue sits on a branch cut of :math:`f`, where
        :math:`f(\overline{z}) \neq \overline{f(z)}`. This is the case of a real matrix with a
        negative eigenvalue, whose logarithm is complex.

        :param inputs: The input(s) :math:`A` of the function, shape (..., n, n).
        :type inputs: torch.Tensor
        :param grads: The gradient(s) :math:`G` with respect to the output, shape (..., n, n).
        :type grads: torch.Tensor
        :param function: The matrix function :math:`f`, applied to tensors of shape (..., 2n, 2n).
        :type function: Callable[[torch.Tensor], torch.Tensor]
        :return: The gradient(s) with respect to the input, with its shape and dtype.
        :rtype: torch.Tensor
        """
        size = inputs.size(-1)
        transposed_inputs = inputs.mT.to(grads.dtype)
        block_matrix = torch.zeros(
            *inputs.shape[:-2],
            2 * size,
            2 * size,
            dtype=grads.dtype,
            device=grads.device,
        )
        block_matrix[..., :size, :size] = transposed_inputs
        block_matrix[..., size:, size:] = transposed_inputs
        block_matrix[..., :size, size:] = grads.conj()
        adjoint = function(block_matrix)[..., :size, size:].conj().resolve_conj()
        if adjoint.is_complex() and not inputs.is_complex():
            # the gradient with respect to a real input is the real part
            adjoint = adjoint.real
        return adjoint.to(inputs.dtype)

    @staticmethod
    def forward(ctx, tensor):
        assert tensor.ndim >= 2 and tensor.size(-2) == tensor.size(-1)  # Square matrix, maybe batched
        assert tensor.dtype in (
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
        ctx.save_for_backward(tensor)
        return TorchLogm._torch_logm_scipy(tensor)

    @staticmethod
    def backward(ctx, grads):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "The matrix logarithm does not support higher order derivatives: its backward pass relies on "
                "SciPy and cannot be differentiated."
            )
        (inputs,) = ctx.saved_tensors
        return TorchLogm._torch_adjoint(inputs, grads, TorchLogm._torch_logm_scipy)


torch_logm = TorchLogm.apply


def _batch_location(flags: np.ndarray) -> str:
    """Return a noun phrase naming the flagged entries of a batch of matrices.

    :param flags: The boolean mask over a batch, shape (batch,).
    :type flags: np.ndarray
    :return: "input matrix" for a batch of one, else the batch indices of the flags.
    :rtype: str
    """
    if flags.size == 1:
        return "input matrix"
    return "input matrices at batch indices " + ", ".join(str(int(index)) for index in np.flatnonzero(flags))


def _spectrum_defects(array: np.ndarray, rtol: float, is_real: bool) -> tuple[np.ndarray, np.ndarray]:
    r"""Flag the matrices of a batch that have no logarithm or no differentiable logarithm.

    A matrix has no logarithm when 0 is one of its eigenvalues. Its principal logarithm is not
    differentiable when a perturbation can move an eigenvalue across the negative real axis, the
    branch cut of the logarithm. Any eigenvalue on that axis can cross it under a complex
    perturbation. Under a real perturbation of a real matrix a simple real eigenvalue stays real, so
    only a repeated one, which can split into a conjugate pair, is a defect. Rounding splits a
    repeated eigenvalue by about the square root of the rounding error, which sets the distance under
    which two eigenvalues count as repeated. All thresholds are relative to the spectral radius of the
    matrix, so a well conditioned matrix of small norm is not flagged.

    :param array: The batch of square matrices, shape (batch, n, n).
    :type array: np.ndarray
    :param rtol: The distance, relative to the spectral radius, under which an eigenvalue is taken to
        be 0 or to be on the real axis.
    :type rtol: float
    :param is_real: Whether the matrices are real and only perturbed by real matrices.
    :type is_real: bool
    :return: The masks of the singular matrices and of the nonsingular matrices whose logarithm is not
        differentiable, both of shape (batch,).
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    eigenvalues = np.linalg.eigvals(array)
    radius = np.abs(eigenvalues).max(axis=-1, keepdims=True)
    singular = np.abs(eigenvalues).min(axis=-1) <= rtol * radius[:, 0]
    on_negative_axis = (eigenvalues.real < 0) & (np.abs(eigenvalues.imag) <= rtol * radius)
    if not is_real:
        return singular, np.any(on_negative_axis, axis=-1) & ~singular
    # NaN marks the eigenvalues off the axis: it sorts last and compares False.
    sorted_negatives = np.sort(np.where(on_negative_axis, eigenvalues.real, np.nan), axis=-1)
    repeated = np.diff(sorted_negatives, axis=-1) <= np.sqrt(rtol) * radius
    return singular, np.any(repeated, axis=-1) & ~singular


def _check_logm_domain(tensor: TensorLike) -> None:
    """Warn about the matrices of the input whose principal logarithm is undefined or not differentiable.

    A matrix is taken as singular when its smallest eigenvalue is within the rounding error of its
    eigendecomposition, the size of the matrix times the machine epsilon of its dtype times its
    spectral radius. An ill conditioned matrix above that level has an accurate logarithm and is not
    reported. An eigenvalue on the negative real axis only breaks differentiation, see
    :func:`_spectrum_defects`, so it is reported only for a torch input whose gradient is being
    recorded. An input that is not a (batch of) square matrix/matrices is left for the computation
    of the logarithm to reject.

    :param tensor: The (batch of) square matrix/matrices about to be logarithmed.
    :type tensor: TensorLike
    """
    array = np.asarray(qml.math.to_numpy(tensor))
    if array.ndim < 2 or array.shape[-1] != array.shape[-2] or array.size == 0:
        return
    size = array.shape[-1]
    epsilon = np.finfo(array.dtype if array.dtype.kind in "fc" else float).eps
    singular, not_differentiable = _spectrum_defects(
        array.astype(complex).reshape(-1, size, size),
        size * epsilon,
        is_real=array.dtype.kind in "fiub",
    )
    if np.any(singular):
        warnings.warn(
            f"The matrix logarithm is undefined for the numerically singular {_batch_location(singular)}, "
            "0 is an eigenvalue up to rounding. The result is not reliable.",
            RuntimeWarning,
            stacklevel=4,
        )
    is_differentiated = isinstance(tensor, torch.Tensor) and tensor.requires_grad and torch.is_grad_enabled()
    if np.any(not_differentiable) and is_differentiated:
        warnings.warn(
            f"The principal matrix logarithm is not differentiable for the {_batch_location(not_differentiable)}, "
            "an eigenvalue can cross the negative real axis.",
            RuntimeWarning,
            stacklevel=4,
        )


@qml.math.multi_dispatch(argnum=0, tensor_list=0)
def logm(tensor: TensorLike, like: Optional[str] = None, check_spectrum: bool = True) -> TensorLike:
    """Compute the principal matrix logarithm of an array :math:`\\ln{X}`.

    .. note::
        This function is not differentiable with Autograd, as it
        relies on the scipy implementation.

    :param tensor: The (batch of) square matrix/matrices.
    :type tensor: TensorLike
    :param like: The interface of the array, filled by the multi dispatch wrapper.
    :type like: Optional[str]
    :param check_spectrum: Whether to emit a RuntimeWarning when a matrix is numerically singular, so
        that its logarithm does not exist, or when a torch input whose gradient is being recorded has
        an eigenvalue that can cross the negative real axis, where the logarithm is not
        differentiable. Set it to False to skip the eigendecomposition of the check when the spectrum
        is known to be clean.
    :type check_spectrum: bool
    :return: The logarithm(s), with the backend and the precision of the input. They are complex when
        the input is complex or when the logarithm of a real input is.
    :rtype: TensorLike
    :raises TypeError: If the input is being differentiated by Autograd.
    """
    if isinstance(tensor, AutogradBox):
        raise TypeError("The matrix logarithm is not differentiable with Autograd, use torch instead.")
    if check_spectrum:
        _check_logm_domain(tensor)
    if like == "torch":
        return torch_logm(tensor)
    if like in ["jax", "tensorflow"]:  # pragma: no cover
        return qml.math.logm(tensor)  # pragma: no cover

    return _numpy_logm(np.asarray(qml.math.to_numpy(tensor)))
