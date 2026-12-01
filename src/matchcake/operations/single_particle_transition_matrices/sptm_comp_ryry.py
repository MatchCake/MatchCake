from typing import List, Tuple

import numpy as np
import pennylane as qml

from ...utils.operators import split_angle_arguments
from .single_particle_transition_matrix import SingleParticleTransitionMatrixOperation


class SptmCompRyRy(SingleParticleTransitionMatrixOperation):
    r"""
    Single Particle Transition Matrix (Sptm) Composition of rotations YY of a matchgate

    .. math::
        U = M(R_Y(\theta), R_Y(\phi))

    where M is the matchgate. The current class represent

    .. math::
        R_{\mu\nu} = \frac{1}{4} \text{Tr}{\left(U c_\mu U^\dagger\right)c_\nu}

    where R is the Sptm and c are the majoranas.
    """

    DEFAULT_CLIP_ANGLES = False
    ALLOWED_ANGLES = [np.pi, 3 * np.pi]
    EQUAL_ALLOWED_ANGLES = [0, np.pi, 2 * np.pi, 3 * np.pi]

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
        theta, phi = params[..., 0], params[..., 1]
        half_sum, half_difference = (theta + phi) / 2, (theta - phi) / 2
        cos_sum, sin_sum = qml.math.cos(half_sum), qml.math.sin(half_sum)
        cos_difference, sin_difference = qml.math.cos(half_difference), qml.math.sin(half_difference)
        zero = qml.math.zeros_like(cos_sum)
        return SingleParticleTransitionMatrixOperation.matrix_from_rows(
            [
                [cos_sum, zero, -sin_sum, zero],
                [zero, cos_difference, zero, sin_difference],
                [sin_sum, zero, cos_sum, zero],
                [zero, -sin_difference, zero, cos_difference],
            ]
        )

    @classmethod
    def random_params(cls, batch_size=None, **kwargs):
        params_shape = ([batch_size] if batch_size is not None else []) + [2]
        seed = kwargs.pop("seed", None)
        rn_gen = np.random.default_rng(seed)
        return rn_gen.choice(cls.ALLOWED_ANGLES, size=params_shape)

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
        from ..comp_rotations import CompRyRy

        return CompRyRy(self._params, wires=self.wires)

    @property
    def parameter_frequencies(self) -> List[Tuple[float, float]]:
        r"""The frequencies of the gate in each of its angles, for the parameter-shift rule.

        Each angle rotates one of the two parity sectors and leaves the other one unchanged, so its
        generator has the eigenvalues :math:`\pm 1/2` and :math:`0`.

        :return: The frequencies of each angle.
        :rtype: List[Tuple[float, float]]
        """
        return [(0.5, 1.0), (0.5, 1.0)]
