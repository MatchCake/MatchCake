from typing import List, Optional, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.typing import TensorLike

from .. import matchgate_parameter_sets as mgp
from .matchgate_operation import MatchgateOperation


class Rxx(MatchgateOperation):
    r"""
    This operation implements the following as a MatchgateOperation:

    .. math::
        U = e^{-i\theta/2 X_{j} \otimes X_{j+1}} \\
         = \begin{bmatrix}
            \cos(\theta/2) & 0 & 0 & -i\sin(\theta/2) \\
            0 & \cos(\theta/2) & -i\sin(\theta/2) & 0 \\
            0 & -i\sin(\theta/2) & \cos(\theta/2) & 0 \\
            -i\sin(\theta/2) & 0 & 0 & \cos(\theta/2)
        \end{bmatrix}

    where :math:`\theta` is a parameter, :math:`X_{j}` is the Pauli-X operator applied on the wire :math:`j`,
    and :math:`i` is the imaginary unit.
    """

    num_params = 1
    ndim_params = (0,)
    grad_method = "A"

    @staticmethod
    def compute_matrix(*params, **hyperparams):
        """Compute the matrix of the gate from its angle.

        :param params: The angle, shape () or (batch,).
        :param hyperparams: Unused.
        :return: The matchgate, shape (4, 4) or (batch, 4, 4), in the backend of the angle.
        """
        theta = params[0]
        return mgp.MatchgateStandardParams(
            a=qml.math.cos(theta / 2),
            b=-1j * qml.math.sin(theta / 2),
            w=qml.math.cos(theta / 2),
            x=-1j * qml.math.sin(theta / 2),
            y=-1j * qml.math.sin(theta / 2),
            z=qml.math.cos(theta / 2),
            c=-1j * qml.math.sin(theta / 2),
            d=qml.math.cos(theta / 2),
        ).matrix()

    @classmethod
    def random_params(cls, batch_size=None, **kwargs):
        params_shape = ([batch_size] if batch_size is not None else []) + [1]
        seed = kwargs.pop("seed", None)
        rn_gen = np.random.default_rng(seed)
        return rn_gen.uniform(0, 2 * np.pi, params_shape)

    def __init__(
        self,
        theta: TensorLike,
        wires=None,
        default_dtype: torch.dtype = torch.complex128,
        default_device: Optional[torch.device] = None,
        **kwargs,
    ):
        self._init_from_gate_parameters(
            theta, wires=wires, default_dtype=default_dtype, default_device=default_device, **kwargs
        )

    @property
    def parameter_frequencies(self) -> List[Tuple[float]]:
        r"""The frequencies of the gate in its angle, for the parameter-shift rule.

        The generator :math:`X \otimes X / 2` has the eigenvalues :math:`\pm 1/2`.

        :return: The frequencies of the angle.
        :rtype: List[Tuple[float]]
        """
        return [(1.0,)]
