from typing import Optional

import numpy as np
import pennylane as qml
import torch
from pennylane.typing import TensorLike

from .. import matchgate_parameter_sets as mgp
from .matchgate_operation import MatchgateOperation


class Rzz(MatchgateOperation):
    r"""
    This operation implements the following as a MatchgateOperation:

    .. math::
        U = e^{-i\theta/2 Z_{j} \otimes Z_{j+1}} \\
         = \begin{bmatrix}
            e^{-i\theta/2} & 0 & 0 & 0 \\
            0 & e^{i\theta/2} & 0 & 0 \\
            0 & 0 & e^{i\theta/2} & 0 \\
            0 & 0 & 0 & e^{-i\theta/2}
        \end{bmatrix}

    where :math:`\theta` is a parameter, :math:`Z_{j}` is the Pauli-Z operator applied on the wire :math:`j`,
    and :math:`i` is the imaginary unit. Since the determinant constraint needs to be fulfilled, theta needs to be
    :math:`\theta = k\pi` for :math:`k \in \mathbf{Z}`.
    """

    num_params = 1
    ndim_params = (0,)

    @staticmethod
    def compute_matrix(*params, **hyperparams):
        """Compute the matrix of the gate from its angle.

        :param params: The angle, shape () or (batch,).
        :param hyperparams: Unused.
        :return: The matchgate, shape (4, 4) or (batch, 4, 4), in the backend of the angle.
        """
        theta = params[0]
        return mgp.MatchgateStandardParams(
            a=qml.math.exp(-1j * theta / 2),
            w=qml.math.exp(1j * theta / 2),
            z=qml.math.exp(1j * theta / 2),
            d=qml.math.exp(-1j * theta / 2),
        ).matrix()

    @classmethod
    def random_params(cls, batch_size=None, **kwargs):
        params_shape = ([batch_size] if batch_size is not None else []) + [1]
        seed = kwargs.pop("seed", None)
        rn_gen = np.random.default_rng(seed)
        return np.pi * rn_gen.choice([0, 1], size=params_shape)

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

    # TODO: Add constraints to the angle as n*pi/2
