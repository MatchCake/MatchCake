from typing import Any, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.typing import TensorLike
from pennylane.wires import Wires

from .. import utils
from ..utils.operators import split_angle_arguments
from ..utils.torch_utils import cast_keeping_trace
from .matchgate_operation import MatchgateOperation
from .single_particle_transition_matrices.single_particle_transition_matrix import (
    SingleParticleTransitionMatrixOperation,
)
from .single_particle_transition_matrices.sptm_comp_rxrx import SptmCompRxRx
from .single_particle_transition_matrices.sptm_comp_ryry import SptmCompRyRy
from .single_particle_transition_matrices.sptm_comp_rzrz import SptmCompRzRz


def _make_rot_matrix(param, direction: Literal["X", "Y", "Z"]):
    """Return the matrix of the rotation of an angle around an axis, in the backend of the angle.

    The entries are stacked and not written into a buffer, so that the angle can be traced by any library.

    :param param: The angle, shape () or (batch,).
    :param direction: The axis of the rotation.
    :return: The rotation, shape (2, 2) or (batch, 2, 2), of dtype complex128.
    """
    ndim = len(qml.math.shape(param))
    if ndim not in [0, 1]:
        raise ValueError(f"Invalid number of dimensions {ndim}.")
    half_angle = param / 2
    cos, sin = qml.math.cos(half_angle), qml.math.sin(half_angle)
    if direction == "X":
        rows = [[cos, -1j * sin], [-1j * sin, cos]]
    elif direction == "Y":
        rows = [[cos, -sin], [sin, cos]]
    elif direction == "Z":
        zero = qml.math.zeros_like(cos)
        rows = [[qml.math.exp(-1j * half_angle), zero], [zero, qml.math.exp(1j * half_angle)]]
    else:
        raise ValueError(f"Invalid direction {direction}.")
    return SingleParticleTransitionMatrixOperation.matrix_from_rows(
        [[cast_keeping_trace(entry, "complex128") for entry in row] for row in rows]
    )


def _make_complete_rot_matrix(
    params,
    directions: Sequence[Literal["X", "Y", "Z"]],
):
    """Return the matchgate made of two rotations, in the backend of the angles.

    :param params: The angles of the outer and of the inner rotation, shape (2,) or (batch, 2).
    :param directions: The axes of the inner and of the outer rotation.
    :return: The matchgate, shape (4, 4) or (batch, 4, 4), of dtype complex128.
    """
    params_shape = qml.math.shape(params)
    ndim = len(params_shape)
    if ndim not in [1, 2]:
        raise ValueError(f"Invalid number of dimensions {ndim}.")
    if params_shape[-1] != len(directions) and params_shape[-1] != 2:
        raise ValueError(f"Number of parameters ({params_shape[-1]}) and directions ({len(directions)}) must be equal.")
    outer = _make_rot_matrix(params[..., 0], directions[1])
    inner = _make_rot_matrix(params[..., 1], directions[0])
    zero = qml.math.zeros_like(outer[..., 0, 0])
    return SingleParticleTransitionMatrixOperation.matrix_from_rows(
        [
            [outer[..., 0, 0], zero, zero, outer[..., 0, 1]],
            [zero, inner[..., 0, 0], inner[..., 0, 1], zero],
            [zero, inner[..., 1, 0], inner[..., 1, 1], zero],
            [outer[..., 1, 0], zero, zero, outer[..., 1, 1]],
        ]
    )


class CompRotation(MatchgateOperation):
    r"""
    Composition of rotations

    .. math::
        U = M(R_{P0}(\theta), R_{P1}(\phi))

    where :math:`M` is a matchgate, :math:`P0` and :math:`P1` are the paulis.
    """

    num_wires = 2
    num_params = 2
    ndim_params = (0, 0)
    grad_method = "A"

    @staticmethod
    def compute_matrix(*params, **hyperparams):
        """Compute the matrix of the gate from its two angles.

        :param params: The angles of the outer and of the inner rotation, each of shape () or (batch,).
        :param hyperparams: The hyperparameters of the gate: ``directions``, the axes of the inner and
            of the outer rotation.
        :return: The matchgate, shape (4, 4) or (batch, 4, 4), in the backend of the angles.
        """
        angles = SingleParticleTransitionMatrixOperation.stack_angles(params)
        return _make_complete_rot_matrix(angles, hyperparams["directions"])

    @staticmethod
    def _is_directions(value: Any) -> bool:
        """Return whether a positional argument of the constructor is the directions of the gate.

        :param value: A positional argument.
        :type value: Any
        :return: True for a string, or a list or tuple of strings.
        :rtype: bool
        """
        if isinstance(value, str):
            return True
        return isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(axis, str) for axis in value)

    @classmethod
    def random_params(cls, batch_size=None, **kwargs):
        params_shape = ([batch_size] if batch_size is not None else []) + [2]
        seed = kwargs.pop("seed", None)
        rn_gen = np.random.default_rng(seed)
        return rn_gen.uniform(0, 2 * np.pi, params_shape)

    @classmethod
    def random(
        cls,
        wires: Wires,
        *,
        batch_size: Optional[int] = None,
        dtype: torch.dtype = torch.complex128,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> "CompRotation":
        params = cls.random_params(batch_size=batch_size, dtype=dtype, device=device, seed=seed, **kwargs)
        return cls(params, wires=wires, dtype=dtype, device=device, **kwargs)

    def __init__(self, *params, directions: Optional[Sequence[Literal["X", "Y", "Z"]]] = None, wires=None, **kwargs):
        """Build the gate from its two angles and the axes of its two rotations.

        :param params: The angles, as one array of shape (2,) or (batch, 2), or one by one, each of
            shape () or (batch,). The directions and the wires may follow them.
        :param directions: The axes of the inner and of the outer rotation.
        :param wires: The two consecutive wires the gate acts on.
        :param kwargs: Keyword arguments of :class:`MatchgateOperation`.
        :raises ValueError: If the gate is not given two angles and two directions.
        """
        arguments = list(params)
        if not arguments and "params" in kwargs:
            arguments = [kwargs.pop("params")]
        if directions is None and len(arguments) > 1 and self._is_directions(arguments[1]):
            directions = arguments.pop(1)
        if directions is None or len(directions) != 2:
            raise ValueError(f"{self.__class__.__name__} requires two directions; got {directions}.")
        params_array, angles, wires = split_angle_arguments(arguments, wires, 2)
        if params_array is not None:
            shape = qml.math.shape(params_array)
            n_angles = shape[-1] if shape else 1
            if n_angles != 2:
                raise ValueError(f"{self.__class__.__name__} requires 2 angles; got {n_angles}.")
            if len(shape) > 2:
                raise ValueError(f"Invalid number of dimensions {len(shape)}.")
            angles = (params_array[..., 0], params_array[..., 1])
        self._hyperparameters = {"directions": "".join(directions)}
        self._init_from_gate_parameters(*(angles or ()), wires=wires, **kwargs)

    def get_implicit_parameters(self):
        with torch.no_grad():
            params = qml.math.unwrap(self._given_params)
            is_real = utils.check_if_imag_is_zero(params)
            if is_real:
                params = qml.math.cast(params, dtype=float)
        return params

    def __repr__(self):
        """Constructor-call-like representation."""
        if self.parameters:
            params = ", ".join([repr(p) for p in self.get_implicit_parameters()])
            return f"{self.name}({params}, wires={self.wires.tolist()})"
        return f"{self.name}(wires={self.wires.tolist()})"

    def label(self, decimals=None, base_label=None, cache=None):
        r"""A customizable string representation of the operator.

        Args:
            decimals=None (int): If ``None``, no parameters are included. Else,
                specifies how to round the parameters.
            base_label=None (str): overwrite the non-parameter component of the label
            cache=None (dict): dictionary that carries information between label calls
                in the same drawing

        Returns:
            str: label to use in drawings

        **Example:**

        >>> op = qml.RX(1.23456, wires=0)
        >>> op.label()
        "RX"
        >>> op.label(decimals=2)
        "RX\n(1.23)"
        >>> op.label(base_label="my_label")
        "my_label"
        >>> op.label(decimals=2, base_label="my_label")
        "my_label\n(1.23)"

        If the operation has a matrix-valued parameter and a cache dictionary is provided,
        unique matrices will be cached in the ``'matrices'`` key list. The label will contain
        the index of the matrix in the ``'matrices'`` list.

        >>> op2 = qml.QubitUnitary(np.eye(2), wires=0)
        >>> cache = {'matrices': []}
        >>> op2.label(cache=cache)
        'U(M0)'
        >>> cache['matrices']
        [tensor([[1., 0.],
         [0., 1.]], requires_grad=True)]
        >>> op3 = qml.QubitUnitary(np.eye(4), wires=(0,1))
        >>> op3.label(cache=cache)
        'U(M1)'
        >>> cache['matrices']
        [tensor([[1., 0.],
                [0., 1.]], requires_grad=True),
        tensor([[1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.]], requires_grad=True)]

        """
        if self.draw_label_params is not None:  # pragma: no cover
            return super().label(decimals=decimals, base_label=base_label, cache=cache)  # pragma: no cover

        op_label = base_label or self.__class__.__name__

        if self.num_params == 0:  # pragma: no cover
            return op_label  # pragma: no cover

        params = self.get_implicit_parameters()

        if len(qml.math.shape(params[0])) != 0:
            # assume that if the first parameter is matrix-valued, there is only a single parameter
            # this holds true for all current operations and templates unless parameter broadcasting
            # is used
            # TODO[dwierichs]: Implement a proper label for broadcasted operators
            if cache is None or not isinstance(cache.get("matrices", None), list) or len(params) != 1:
                return op_label

            for i, mat in enumerate(cache["matrices"]):
                if qml.math.shape(params[0]) == qml.math.shape(mat) and qml.math.allclose(params[0], mat):
                    return f"{op_label}(M{i})"

            # matrix not in cache
            mat_num = len(cache["matrices"])
            cache["matrices"].append(params[0])
            return f"{op_label}(M{mat_num})"

        if decimals is None:
            return op_label

        def _format(x):
            try:
                return format(qml.math.toarray(x), f".{decimals}f")
            except ValueError:  # pragma: no cover
                return format(x)  # pragma: no cover

        param_string = ",\n".join(_format(p) for p in params)
        return f"{op_label}\n({param_string})"

    @property
    def parameter_frequencies(self) -> List[Tuple[float, float]]:
        r"""The frequencies of the gate in each of its angles, for the parameter-shift rule.

        Each angle rotates one of the two parity sectors and leaves the other one unchanged, so its
        generator has the eigenvalues :math:`\pm 1/2` and :math:`0`.

        :return: The frequencies of each angle.
        :rtype: List[Tuple[float, float]]
        """
        return [(0.5, 1.0), (0.5, 1.0)]

    @property
    def _given_params(self) -> TensorLike:
        """The two angles of the gate as one array.

        :return: The angles, shape (2,) or (batch, 2).
        :rtype: TensorLike
        """
        return SingleParticleTransitionMatrixOperation.stack_angles(self.data)

    @property
    def _directions(self) -> str:
        """The axes of the inner and of the outer rotation, such as ``"XX"``.

        :return: The two axes.
        :rtype: str
        """
        return self.hyperparameters["directions"]


class CompRxRx(CompRotation):
    r"""
    Composition of rotation XX which mean a matchgate

    .. math::
        U = M(R_X(\theta), R_X(\phi))
    """

    def __init__(self, *params, wires=None, **kwargs):
        kwargs.pop("directions", None)
        super().__init__(*params, directions=["X", "X"], wires=wires, **kwargs)

    def to_sptm_operation(self) -> SingleParticleTransitionMatrixOperation:
        return SptmCompRxRx(*self.data, wires=self.wires, clip_angles=False)


class CompRyRy(CompRotation):
    r"""
    Composition of rotation YY which mean a matchgate

    .. math::
        U = M(R_Y(\theta), R_Y(\phi))
    """

    def __init__(self, *params, wires=None, **kwargs):
        kwargs.pop("directions", None)
        super().__init__(*params, directions=["Y", "Y"], wires=wires, **kwargs)

    def to_sptm_operation(self) -> SingleParticleTransitionMatrixOperation:
        return SptmCompRyRy(*self.data, wires=self.wires, clip_angles=False)


class CompRzRz(CompRotation):
    r"""
    Composition of rotation ZZ which mean a matchgate

    .. math::
        U = M(R_Z(\theta), R_Z(\phi))
    """

    def __init__(self, *params, wires=None, **kwargs):
        kwargs.pop("directions", None)
        super().__init__(*params, directions=["Z", "Z"], wires=wires, **kwargs)

    def to_sptm_operation(self) -> SingleParticleTransitionMatrixOperation:
        return SptmCompRzRz(*self.data, wires=self.wires, clip_angles=False)
