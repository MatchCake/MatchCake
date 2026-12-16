from abc import ABC, abstractmethod
from typing import List, Tuple

import torch

from ...utils.jordan_wigner import JordanWigner
from .wick_reduction import WickReduction

MonomialExpansion = Tuple[Tuple[complex, Tuple[int, ...]], ...]


class GaussianTerm(ABC):
    r"""One term :math:`G_a` of the canonical form :math:`U = G \sum_a c_a G_a` of a gate.

    A term is an operator that maps a fermionic Gaussian state to a Gaussian state. A subclass gives
    two things:

    1. the map of a covariance matrix :math:`\Lambda \mapsto \Lambda^{(a)}`
       (:meth:`apply_to_covariance`), and
    2. the expansion :math:`G_a = \sum_t \lambda_t\, c_{S_t}` in Majorana monomials
       (:meth:`monomial_expansion`).

    From the expansion, :meth:`pair_matrix_element` computes

    .. math::
        g^{(ab)}_{\alpha\beta}
        = \frac{\langle \Phi_\alpha | G_a^\dagger G_b | \Phi_\beta \rangle}
        {\langle \Phi_\alpha | \Phi_\beta \rangle}

    with the two-state Wick theorem,

    .. math::
        \frac{\langle \Phi_\alpha | c_{\mu_1} \cdots c_{\mu_w} | \Phi_\beta \rangle}
        {\langle \Phi_\alpha | \Phi_\beta \rangle}
        = i^{-w/2}\, \mathrm{Pf}\bigl(\Gamma_{\alpha\beta}|_S\bigr),

    where :math:`\Gamma_{\alpha\beta}` is the transition covariance and :math:`S` is sorted. A term is
    not required to be parity-even. The restriction to the even sector is enforced where a gate is
    decomposed, see :class:`~matchcake.devices.branch_tensor.pauli_majorana_fallback.PauliMajoranaFallback`.

    References: fermionic linear optics and the two-state Wick theorem (Bravyi,
    arXiv:quant-ph/0404180); Gaussian-rank simulators (Dias-Koenig, arXiv:2307.12912; Cudby-Strelchuk,
    arXiv:2307.08551).
    """

    @staticmethod
    def adjoint_sign(weight: int) -> int:
        r"""Sign of :math:`(c_{s_1} \cdots c_{s_w})^\dagger = (-1)^{w(w-1)/2} c_{s_1} \cdots c_{s_w}`.

        The reversal of a product of ``w`` distinct Hermitian Majorana operators that anticommute
        takes ``w(w-1)/2`` transpositions.

        :param weight: Number of Majorana factors in the monomial.
        :return: ``+1`` or ``-1``.
        :rtype: int
        """
        return (-1) ** ((weight * (weight - 1) // 2) % 2)

    @staticmethod
    def wick_element(support: Tuple[int, ...], transition_covariance: torch.Tensor) -> torch.Tensor:
        r"""Two-state Wick value :math:`i^{-w/2} \mathrm{Pf}(\Gamma|_S)` of a sorted Majorana monomial.

        The empty support gives the constant 1, broadcast over the leading axes of
        ``transition_covariance``.

        :param support: Sorted Majorana mode indices ``S``, without repetition.
        :param transition_covariance: Complex antisymmetric ``(..., D, D)`` transition covariance.
        :return: Complex tensor of shape ``(...)`` (the leading axes of ``transition_covariance``).
        :rtype: torch.Tensor
        :raises NotImplementedError: if ``len(support)`` is odd.
        """
        return WickReduction.element(support, transition_covariance)

    @abstractmethod
    def apply_to_covariance(self, covariance: torch.Tensor) -> torch.Tensor:
        r"""Map a covariance matrix through this term: :math:`\Lambda \mapsto \Lambda^{(a)}`.

        An implementation must accept arbitrary leading batch dimensions, shape ``(..., D, D)``.

        :param covariance: Real antisymmetric covariance matrices of shape ``(..., D, D)``.
        :return: Mapped covariance matrices of shape ``(..., D, D)``.
        :rtype: torch.Tensor
        """

    @abstractmethod
    def monomial_expansion(self) -> MonomialExpansion:
        r"""Expansion :math:`G_a = \sum_t \lambda_t\, c_{S_t}` in raw sorted Majorana monomials.

        Raw means that no phase convention is folded in: each entry is the plain product
        ``c_{s_1} c_{s_2} ... c_{s_w}`` with the modes in increasing order, times a complex
        coefficient.

        :return: Tuple of ``(coefficient, sorted_support)`` pairs.
        :rtype: MonomialExpansion
        """

    def pair_matrix_element(self, other: "GaussianTerm", transition_covariance: torch.Tensor) -> torch.Tensor:
        r"""Matrix element :math:`g^{(ab)}_{\alpha\beta}` of ``self`` (as :math:`G_a`) and ``other``.

        Both terms are expanded in Majorana monomials and the left one is conjugated. Every product
        ``c_{S_t} c_{S_u}`` is reduced to the sorted monomial on the symmetric difference
        :math:`S_t \triangle S_u`, and the Wick values are summed.

        :param other: The right-hand term :math:`G_b`.
        :param transition_covariance: Complex ``(..., D, D)`` transition covariance
            :math:`\Gamma_{\alpha\beta}`, typically the full ``(chi, chi, ..., D, D)`` grid of branch
            pairs.
        :return: Complex tensor of shape ``(...)``, the leading axes of ``transition_covariance``.
        :rtype: torch.Tensor
        :raises NotImplementedError: if a product of monomials has odd weight.
        """
        supports: List[Tuple[int, ...]] = []
        coefficients: List[complex] = []
        for left_coefficient, left_support in self.monomial_expansion():
            adjoint_coefficient = complex(left_coefficient).conjugate() * self.adjoint_sign(len(left_support))
            for right_coefficient, right_support in other.monomial_expansion():
                merged, permutation_sign = JordanWigner._sort_and_cancel(list(left_support) + list(right_support))
                supports.append(tuple(int(mode) for mode in merged))
                coefficients.append(adjoint_coefficient * complex(right_coefficient) * permutation_sign)
        return WickReduction.sum_monomials(supports, coefficients, transition_covariance)

    @property
    def is_parity_even(self) -> bool:
        """Whether every monomial of the expansion has even Majorana weight.

        A parity-even term keeps the fermion parity of every branch it acts on, which the
        overlap-normalized update requires.

        :return: True when the term is parity-even.
        :rtype: bool
        """
        return all(len(support) % 2 == 0 for _, support in self.monomial_expansion())

    @property
    def support(self) -> Tuple[int, ...]:
        """Union of the Majorana modes of the monomials of the expansion.

        :return: Sorted Majorana mode indices.
        :rtype: Tuple[int, ...]
        """
        modes: set = set()
        for _, monomial_support in self.monomial_expansion():
            modes.update(monomial_support)
        return tuple(sorted(modes))
