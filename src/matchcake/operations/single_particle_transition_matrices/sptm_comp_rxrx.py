from typing import List, Tuple

import numpy as np
import pennylane as qml

from ...utils.operators import split_angle_arguments
from .single_particle_transition_matrix import SingleParticleTransitionMatrixOperation


class SptmCompRxRx(SingleParticleTransitionMatrixOperation):
    r"""
    This class represents the single-particle transition matrix for the composition Rx, Rx rotation gates.

    This matrix is defined as

    .. math::
        \begin{align}
            M(Rx(2\theta), Rx(2\phi)) = U(2\theta, 2\phi) = \begin{pmatrix}
                \cos(\phi - \theta) & 0 & 0 & -\sin(\phi - \theta) \\
                0 & \cos(\phi + \theta) & \sin(\phi + \theta) & 0 \\
                0 & -\sin(\phi + \theta) & \cos(\phi + \theta) & 0 \\
                \sin(\phi - \theta) & 0 & 0 & \cos(\phi - \theta)
            \end{pmatrix}.
        \end{align}
    """

    HAS_BULK_FORMULA = True
    num_params = 2
    ndim_params = (0, 0)
    grad_method = "A"

    @staticmethod
    def compute_sptm(params):
        """Compute the single-particle transition matrices of gates of this class from their angles.

        :param params: The angles, shape (..., 2).
        :return: The matrices, shape (..., 4, 4).
        """
        theta, phi = params[..., 0] / 2, params[..., 1] / 2
        cos_difference, sin_difference = qml.math.cos(phi - theta), qml.math.sin(phi - theta)
        cos_sum, sin_sum = qml.math.cos(phi + theta), qml.math.sin(phi + theta)
        zero = qml.math.zeros_like(cos_sum)
        return SingleParticleTransitionMatrixOperation.matrix_from_rows(
            [
                [cos_difference, zero, zero, -sin_difference],
                [zero, cos_sum, sin_sum, zero],
                [zero, -sin_sum, cos_sum, zero],
                [sin_difference, zero, zero, cos_difference],
            ]
        )

    @classmethod
    def random_params(cls, batch_size=None, **kwargs):
        params_shape = ([batch_size] if batch_size is not None else []) + [2]
        seed = kwargs.pop("seed", None)
        rn_gen = np.random.default_rng(seed)
        return rn_gen.uniform(0, 2 * np.pi, params_shape)

    def __init__(self, *params, wires=None, **kwargs):
        """Build the gate from its two angles.

        :param params: The angles, as one array of shape (2,) or (batch, 2), or one by one, each of
            shape () or (batch,). The wires may follow them.
        :param wires: The two wires the gate acts on.
        :param kwargs: Hyperparameters of :class:`SingleParticleTransitionMatrixOperation`.
        """
        if not params and "params" in kwargs:
            params = (kwargs.pop("params"),)
        params_array, angles, wires = split_angle_arguments(params, wires, self.num_params)
        self._init_from_params(params_array, angles, wires=wires, **kwargs)

    def to_matchgate(self):
        from ..comp_rotations import CompRxRx

        return CompRxRx(self._params, wires=self.wires)

    @property
    def parameter_frequencies(self) -> List[Tuple[float, float]]:
        r"""The frequencies of the gate in each of its angles, for the parameter-shift rule.

        Each angle rotates one of the two parity sectors and leaves the other one unchanged, so its
        generator has the eigenvalues :math:`\pm 1/2` and :math:`0`.

        :return: The frequencies of each angle.
        :rtype: List[Tuple[float, float]]
        """
        return [(0.5, 1.0), (0.5, 1.0)]
