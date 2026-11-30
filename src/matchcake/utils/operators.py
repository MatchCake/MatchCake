import functools
import importlib
from typing import Any, Callable, Generator, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.typing import TensorLike
from pennylane.wires import WiresLike


def recursive_kron(__inputs: List[Any], lib=np, recursive: bool = True) -> Any:
    if isinstance(lib, str):
        lib = importlib.import_module(lib)
    return recursive_2in_operator(lib.kron, __inputs, recursive=recursive)


def recursive_2in_operator(
    operator: Callable[[Any, Any], Any],
    __inputs: List[Any],
    recursive: bool = True,
) -> Any:
    r"""
    Apply an operator recursively to a list of inputs. The operator must accept two inputs. The inputs are applied
    from left to right.

    :param operator: Operator to apply
    :type operator: Callable[[Any, Any], Any]
    :param __inputs: Inputs to apply the operator to
    :type __inputs: List[Any]
    :param recursive: If True, apply the operator recursively. If False, apply the operator iteratively using
        functools.reduce.
    :type recursive: bool
    :return: Result of the operator applied to the inputs
    :rtype: Any
    """
    if len(__inputs) == 1:
        return __inputs[0]
    elif len(__inputs) == 2:
        return operator(__inputs[0], __inputs[1])
    elif len(__inputs) > 2:
        if recursive:
            rec = recursive_2in_operator(operator, __inputs[:-1])
            return operator(rec, __inputs[-1])
        else:
            return functools.reduce(operator, __inputs)
    else:
        raise ValueError("Invalid shape for input array")


def adjoint_generator(
    op_iterator: Generator[qml.operation.Operation, None, None], **kwargs
) -> Iterator[qml.operation.Operation]:
    """
    This function will reverse the order of the operations in the iterator and return the adjoint operations.

    :param op_iterator: The iterator of operations.
    :type op_iterator: Iterable[qml.operation.Operation]
    :param kwargs: Additional keyword arguments.
    :return: The iterator of adjoint operations.
    """
    return (op.adjoint() for op in reversed(list(op_iterator)))


def stack_tensors(values: Sequence[Any], axis: int = 0) -> TensorLike:
    """Stack scalars or tensors, broadcast to one shape, in the backend of the tensors.

    With a torch tensor among them, the other values are converted without losing precision: a Python
    number takes the dtype of the floating-point torch tensors, where ``torch.as_tensor`` would make
    it single precision, and an array keeps its own dtype. The dtypes are then promoted together.

    :param values: The values to stack.
    :type values: Sequence[Any]
    :param axis: The position of the new axis.
    :type axis: int
    :return: The stacked tensor.
    :rtype: TensorLike
    """
    values = list(values)
    torch_values = [value for value in values if isinstance(value, torch.Tensor)]
    if not torch_values:
        shapes = [qml.math.shape(value) for value in values]
        if any(shape != shapes[0] for shape in shapes):
            # the value is on the left, so that a value traced by autograd keeps its trace
            zeros = np.zeros(np.broadcast_shapes(*shapes), dtype=bool)
            values = [value + zeros for value in values]
        return qml.math.stack(values, axis=axis)
    reference = next(
        (value for value in torch_values if value.is_floating_point() or value.is_complex()), torch_values[0]
    )
    number_dtype = reference.dtype if reference.is_floating_point() or reference.is_complex() else torch.float64
    tensors = [
        value
        if isinstance(value, torch.Tensor)
        else torch.as_tensor(value, dtype=number_dtype, device=reference.device)
        if type(value) in (int, float)
        else torch.as_tensor(np.asarray(value), device=reference.device)
        for value in values
    ]
    dtype = functools.reduce(torch.promote_types, [tensor.dtype for tensor in tensors])
    return torch.stack([tensor.to(dtype) for tensor in torch.broadcast_tensors(*tensors)], dim=axis)


def stack_nested(values: Any) -> TensorLike:
    """Stack nested lists of scalars or tensors into one tensor, in the backend of its entries.

    Unlike ``numpy.asarray``, this keeps the entries that a library traces, such as autograd boxes
    and torch tensors that require a gradient.

    :param values: A tensor, or nested lists and tuples of scalars or tensors.
    :type values: Any
    :return: The stacked tensor. A value that is neither a list nor a tuple is returned as it is.
    :rtype: TensorLike
    """
    if isinstance(values, (list, tuple)):
        return stack_tensors([stack_nested(value) for value in values])
    return values


def split_angle_arguments(
    arguments: Sequence[Any], wires: Optional[WiresLike], n_angles: int
) -> Tuple[Optional[TensorLike], Optional[Tuple[TensorLike, ...]], Optional[WiresLike]]:
    """Read the positional arguments of the constructor of a gate with several angles.

    The angles are given either as one array, whose last dimension holds them, or one by one, as
    PennyLane does when it builds a gate from its parameters. The wires may follow them. The
    accepted forms are ``(params,)``, ``(params, wires)``, ``(angle_0, ..., angle_n)`` with the
    wires given by keyword, and ``(angle_0, ..., angle_n, wires)``.

    :param arguments: The positional arguments of the constructor.
    :type arguments: Sequence[Any]
    :param wires: The wires given by keyword, None when they are not.
    :type wires: Optional[WiresLike]
    :param n_angles: The number of angles of the gate, at least two.
    :type n_angles: int
    :return: The array of the angles, shape (..., n_angles), or None when they are given one by
        one, then the angles given one by one, each of shape () or (batch,), or None when they are
        given as one array, and the wires.
    :rtype: Tuple[Optional[TensorLike], Optional[Tuple[TensorLike, ...]], Optional[WiresLike]]
    :raises ValueError: If the number of arguments matches none of the accepted forms.
    """
    arguments = list(arguments)
    if len(arguments) == n_angles + 1 and wires is None:
        return None, tuple(stack_nested(angle) for angle in arguments[:-1]), arguments[-1]
    if len(arguments) == n_angles and wires is not None:
        return None, tuple(stack_nested(angle) for angle in arguments), wires
    if len(arguments) == 2 and wires is None:
        return stack_nested(arguments[0]), None, arguments[1]
    if len(arguments) == 1:
        return stack_nested(arguments[0]), None, wires
    raise ValueError(
        f"Expected one array of {n_angles} angles or {n_angles} angles, optionally followed by the wires. "
        f"Got {len(arguments)} positional arguments."
    )
