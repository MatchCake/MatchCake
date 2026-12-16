from typing import Optional, Sequence

import numpy as np
import pennylane as qml
import scipy.linalg
import torch

from matchcake.devices.branch_tensor.gaussian_sum import GaussianSum
from matchcake.devices.branch_tensor.gaussian_term import GaussianTerm
from matchcake.utils.majorana import MajoranaGetter


class MajoranaOperatorOracle:
    r"""Dense :math:`2^n \times 2^n` reconstruction of Gaussian terms, sums and states.

    Every operator is built from its Majorana monomial expansion with the Jordan-Wigner matrices of
    :class:`~matchcake.utils.majorana.MajoranaGetter`, so a registry row can be compared with the
    dense matrix of its gate. The cost is exponential in the number of qubits: this is a validation
    oracle for the tests.

    :param n_wires: Number of qubits the dense operators act on.
    """

    def __init__(self, n_wires: int):
        self.n_wires = int(n_wires)
        getter = MajoranaGetter(self.n_wires)
        self.majoranas = [np.asarray(qml.math.toarray(getter[mode]), dtype=complex) for mode in range(2 * self.n_wires)]

    def covariance(self, state: np.ndarray) -> np.ndarray:
        r"""Covariance matrix :math:`\Lambda_{\mu\nu} = i \langle c_\mu c_\nu \rangle` (:math:`\mu \neq \nu`).

        :param state: Normalized state vector of size ``2^n``.
        :return: Real antisymmetric matrix of shape ``(2n, 2n)``.
        """
        return np.real(self.transition_covariance(state, state))

    def gaussian_state(self, seed: int) -> np.ndarray:
        r"""A random parity-even Gaussian state :math:`e^{\frac{1}{4} \sum h_{\mu\nu} c_\mu c_\nu} |0\rangle`.

        :param seed: Seed of the random real antisymmetric matrix ``h``.
        :return: Normalized state vector of size ``2^n``.
        """
        dim = 2 * self.n_wires
        generator_matrix = np.random.default_rng(seed).normal(size=(dim, dim))
        generator_matrix = generator_matrix - generator_matrix.T
        hamiltonian = np.zeros((2**self.n_wires, 2**self.n_wires), dtype=complex)
        for mu in range(dim):
            for nu in range(dim):
                hamiltonian = hamiltonian + generator_matrix[mu, nu] * self.majoranas[mu] @ self.majoranas[nu] / 4
        vacuum = np.zeros(2**self.n_wires, dtype=complex)
        vacuum[0] = 1.0
        return scipy.linalg.expm(hamiltonian) @ vacuum

    def gaussian_sum_matrix(self, gaussian_sum: GaussianSum, batch_index: Optional[int] = None) -> np.ndarray:
        r"""Dense matrix of :math:`\sum_a c_a G_a`, without the matchgate factor.

        :param gaussian_sum: The sum to reconstruct.
        :param batch_index: Batch element of the coefficients to use, or ``None`` without batch.
        :return: Complex matrix of shape ``(2^n, 2^n)``.
        """
        total = np.zeros((2**self.n_wires, 2**self.n_wires), dtype=complex)
        for coefficient, term in zip(gaussian_sum.coefficients, gaussian_sum.terms):
            value = coefficient if batch_index is None or coefficient.ndim == 0 else coefficient[batch_index]
            total = total + complex(value.detach()) * self.term_matrix(term)
        return total

    def monomial_matrix(self, support: Sequence[int]) -> np.ndarray:
        r"""Dense matrix of the raw Majorana product :math:`c_{s_1} \cdots c_{s_w}`.

        :param support: Majorana mode indices, in the order of the product.
        :return: Complex matrix of shape ``(2^n, 2^n)``.
        """
        matrix = np.eye(2**self.n_wires, dtype=complex)
        for mode in support:
            matrix = matrix @ self.majoranas[int(mode)]
        return matrix

    def planar_rotation_gate(self, mode_a: int, mode_b: int, angle: float) -> np.ndarray:
        r"""Dense matchgate :math:`e^{(\phi/2) c_a c_b}`, the rotation by :math:`\phi` of a Majorana plane.

        :param mode_a: First mode of the plane.
        :param mode_b: Second mode of the plane.
        :param angle: The rotation angle :math:`\phi`.
        :return: Complex unitary matrix of shape ``(2^n, 2^n)``.
        """
        bilinear = self.majoranas[mode_a] @ self.majoranas[mode_b]
        return np.cos(angle / 2) * np.eye(2**self.n_wires) + np.sin(angle / 2) * bilinear

    def term_matrix(self, term: GaussianTerm) -> np.ndarray:
        """Dense matrix of a term, summed over its monomial expansion.

        :param term: The term to reconstruct.
        :return: Complex matrix of shape ``(2^n, 2^n)``.
        """
        total = np.zeros((2**self.n_wires, 2**self.n_wires), dtype=complex)
        for coefficient, support in term.monomial_expansion():
            total = total + complex(coefficient) * self.monomial_matrix(support)
        return total

    def transition_covariance(self, bra_state: np.ndarray, ket_state: np.ndarray) -> np.ndarray:
        r"""Transition covariance of two states, normalized by their overlap.

        .. math::
            \Gamma_{\mu\nu} = i \langle a | c_\mu c_\nu | b \rangle / \langle a | b \rangle
            \qquad (\mu \neq \nu)

        :param bra_state: State vector of the bra.
        :param ket_state: State vector of the ket.
        :return: Complex antisymmetric matrix of shape ``(2n, 2n)``.
        """
        dim = 2 * self.n_wires
        overlap = np.vdot(bra_state, ket_state)
        gamma = np.zeros((dim, dim), dtype=complex)
        for mu in range(dim):
            for nu in range(dim):
                if mu != nu:
                    gamma[mu, nu] = 1j * np.vdot(bra_state, self.majoranas[mu] @ self.majoranas[nu] @ ket_state)
        return gamma / overlap

    def transition_matrix_action(self, sptm: torch.Tensor) -> np.ndarray:
        r"""Majorana operators rotated by a transition matrix: the stack :math:`\sum_\nu Q_{\mu\nu} c_\nu`.

        This is the right-hand side of :math:`G c_\mu G^\dagger = \sum_\nu Q_{\mu\nu} c_\nu`.

        :param sptm: Real orthogonal transition matrix of shape ``(2n, 2n)``.
        :return: Complex array of shape ``(2n, 2^n, 2^n)``.
        """
        matrix = np.asarray(sptm.detach().cpu().numpy(), dtype=float)
        return np.einsum("mn,nij->mij", matrix, np.stack(self.majoranas))
