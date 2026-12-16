import torch

from ...utils.branch_covariance_toolbox import BranchCovarianceToolbox
from .gaussian_term import GaussianTerm, MonomialExpansion


class ProjectorTerm(GaussianTerm):
    r"""Gaussian projector :math:`Q = n_j n_k` on two occupied modes.

    Its map of a covariance matrix is the Schur complement of
    :meth:`~matchcake.utils.branch_covariance_toolbox.BranchCovarianceToolbox.condition_occupied`:
    with :math:`S_4 = \{2j, 2j{+}1, 2k, 2k{+}1\}` and :math:`R` the other modes,

    .. math::
        \Lambda'|_{S_4} = \Lambda_{\mathrm{occ}}, \quad \Lambda'|_{S_4, R} = 0, \quad
        \Lambda'|_R = C + B^\top (A + \Lambda_{\mathrm{occ}})^{+} B .

    Its monomial expansion has four terms,

    .. math::
        n_j n_k = \tfrac{1}{4}\bigl(I - Z_j - Z_k + Z_j Z_k\bigr),
        \qquad Z_q = -i\, c_{2q} c_{2q+1},

    so the pair matrix element of
    :class:`~matchcake.devices.branch_tensor.gaussian_term.GaussianTerm` gives the cross-occupation

    .. math::
        q_{\alpha\beta} = \tfrac{1}{4}\bigl(1 + \Gamma_{2j,2j+1} + \Gamma_{2k,2k+1}
        + \mathrm{Pf}(\Gamma|_{S_4})\bigr)

    without a second closed form.

    The projector is not unitary, and this is what makes this form of ``CZ`` cheap: a branch on which
    the two modes are not both occupied gets zero weight and is removed at once, so the rank does not
    grow on the branches where the gate acts trivially. The form of ``CZ`` made of unitary monomials
    has no such cut.

    References: branch reweighting in non-orthogonal configuration interaction (Thom-Head-Gordon, JCP
    2009; Boutin et al., arXiv:2105.01088); fermionic linear optics (Bravyi, arXiv:quant-ph/0404180).

    :param first_qubit: Index of the first projected qubit.
    :param second_qubit: Index of the second projected qubit, different from ``first_qubit``.
    :raises ValueError: if the two qubits are equal, or if one of them is negative.
    """

    def __init__(self, first_qubit: int, second_qubit: int):
        if int(first_qubit) == int(second_qubit):
            raise ValueError(
                f"ProjectorTerm needs two distinct qubits, got ({first_qubit}, {second_qubit}); "
                f"n_j n_j = n_j is a projector on one mode, not on two."
            )
        if min(int(first_qubit), int(second_qubit)) < 0:
            raise ValueError(f"ProjectorTerm got a negative qubit index in ({first_qubit}, {second_qubit}).")
        self.first_qubit = min(int(first_qubit), int(second_qubit))
        self.second_qubit = max(int(first_qubit), int(second_qubit))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.first_qubit}, {self.second_qubit})"

    def apply_to_covariance(self, covariance: torch.Tensor) -> torch.Tensor:
        """Condition the covariance matrix on the two modes being occupied.

        The work is done by
        :meth:`~matchcake.utils.branch_covariance_toolbox.BranchCovarianceToolbox.condition_occupied`,
        which accepts arbitrary leading batch dimensions. When the projection annihilates the branch,
        the result is a finite matrix without physical meaning, for a branch of zero weight that the
        caller must discard.

        :param covariance: Real antisymmetric covariance matrices of shape ``(..., D, D)``.
        :return: Conditioned covariance matrices of shape ``(..., D, D)``.
        :rtype: torch.Tensor
        :raises ValueError: if ``covariance`` is complex, or if a qubit is outside its frame.
        """
        return torch.as_tensor(
            BranchCovarianceToolbox.condition_occupied(covariance, self.first_qubit, self.second_qubit)
        )

    def monomial_expansion(self) -> MonomialExpansion:
        r"""The four monomials of :math:`n_j n_k`.

        With :math:`Z_q = -i c_{2q} c_{2q+1}`, the identity has the coefficient :math:`1/4`, each
        :math:`-Z_q / 4` has the coefficient :math:`i/4` on :math:`\{2q, 2q{+}1\}`, and
        :math:`Z_j Z_k / 4 = -c_{S_4} / 4`.

        :return: The four ``(coefficient, sorted_support)`` pairs.
        :rtype: MonomialExpansion
        """
        first_modes = (2 * self.first_qubit, 2 * self.first_qubit + 1)
        second_modes = (2 * self.second_qubit, 2 * self.second_qubit + 1)
        return (
            (0.25 + 0.0j, ()),
            (0.0 + 0.25j, first_modes),
            (0.0 + 0.25j, second_modes),
            (-0.25 + 0.0j, first_modes + second_modes),
        )
