from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from ...typing import TensorLike
from ...utils.torch_utils import infer_complex_dtype
from .gaussian_term import GaussianTerm


class GaussianSum:
    r"""A gate in the canonical form :math:`U = G \cdot \sum_{a=1}^{r} c_a\, G_a`.

    :math:`G` is a matchgate, the matchgate factor of the gate. It is stored as its single-particle
    transition matrix :math:`Q`, defined by :math:`G c_\mu G^\dagger = \sum_\nu Q_{\mu\nu} c_\nu`, and
    it is applied to a state as any other matchgate. Each :math:`G_a` is a
    :class:`~matchcake.devices.branch_tensor.gaussian_term.GaussianTerm`, and the rank :math:`r` is the
    number of branches that every branch is split into.

    The rank belongs to the form and not to the gate: one gate can have several exact forms of
    different ranks, and the matchgate factor is what lowers the rank. No form is claimed to be
    minimal.

    The coefficients and the matchgate factor are kept as torch tensors, attached to the graph of the
    gate parameters, so that the gradient of a parameter goes through them.

    References: matchgate simulability (Valiant 2002; Jozsa-Miyake, arXiv:0804.4050); matchgates and
    SWAP are universal (Hebenstreit et al., arXiv:1908.08833); Gaussian-rank simulators (Dias-Koenig,
    arXiv:2307.12912).

    :param coefficients: The ``r`` complex coefficients :math:`c_a`. Each one is a scalar or has one
        batch axis, of a size shared by all the batched coefficients.
    :param terms: The ``r`` terms :math:`G_a`, in the order of ``coefficients``.
    :param matchgate_factor: Real orthogonal single-particle transition matrix of ``G``, of shape
        ``(D, D)``, or ``(batch, D, D)`` with the batch size of the coefficients. ``None`` means
        :math:`G = I`.
    :param name: Label of the form, used in diagnostics and in error messages.
    :raises ValueError: if the numbers of coefficients and terms differ, if there is no term, or if
        the batch sizes are not consistent.
    """

    @staticmethod
    def as_coefficient_tensor(coefficient: TensorLike) -> torch.Tensor:
        """Return a coefficient as a complex torch tensor, attached to its graph.

        A torch tensor keeps its precision and its device: a real tensor is cast to the complex dtype
        of the same precision. Any other value is converted to ``complex128``.

        :param coefficient: A python number, a numpy value or a torch tensor.
        :return: Complex torch tensor with zero or one axis.
        :rtype: torch.Tensor
        :raises ValueError: if the coefficient has more than one axis.
        """
        if isinstance(coefficient, torch.Tensor):
            tensor = coefficient if torch.is_complex(coefficient) else coefficient.to(infer_complex_dtype(coefficient))
        else:
            tensor = torch.as_tensor(np.asarray(coefficient), dtype=torch.complex128)
        if tensor.ndim > 1:
            raise ValueError(
                f"A GaussianSum coefficient accepts at most one batch axis, got the shape {tuple(tensor.shape)}."
            )
        return tensor

    @staticmethod
    def as_matchgate_factor(matchgate_factor: Optional[TensorLike]) -> Optional[torch.Tensor]:
        """Return a matchgate factor as a torch tensor, attached to its graph.

        :param matchgate_factor: Single-particle transition matrix of shape ``(D, D)`` or
            ``(batch, D, D)``, or ``None``.
        :return: The matrix as a torch tensor, or ``None``.
        :rtype: Optional[torch.Tensor]
        :raises ValueError: if the matrix is not square, or has more than one batch axis.
        """
        if matchgate_factor is None:
            return None
        if isinstance(matchgate_factor, torch.Tensor):
            tensor = matchgate_factor
        else:
            tensor = torch.as_tensor(np.asarray(matchgate_factor))
        if tensor.ndim not in (2, 3) or tensor.shape[-1] != tensor.shape[-2]:
            raise ValueError(
                f"A matchgate factor must have the shape (D, D) or (batch, D, D), got {tuple(tensor.shape)}."
            )
        return tensor

    def __init__(
        self,
        coefficients: Sequence[TensorLike],
        terms: Sequence[GaussianTerm],
        matchgate_factor: Optional[TensorLike] = None,
        name: str = "",
    ):
        coefficient_tensors = tuple(self.as_coefficient_tensor(value) for value in coefficients)
        term_tuple = tuple(terms)
        if len(coefficient_tensors) != len(term_tuple):
            raise ValueError(
                f"GaussianSum needs one coefficient per term, got {len(coefficient_tensors)} "
                f"coefficients and {len(term_tuple)} terms."
            )
        if not term_tuple:
            raise ValueError("GaussianSum needs at least one term.")
        factor_tensor = self.as_matchgate_factor(matchgate_factor)
        batch_sizes = {int(tensor.shape[0]) for tensor in coefficient_tensors if tensor.ndim == 1}
        if factor_tensor is not None and factor_tensor.ndim == 3:
            batch_sizes.add(int(factor_tensor.shape[0]))
        if len(batch_sizes) > 1:
            raise ValueError(
                f"The coefficients and the matchgate factor of a GaussianSum have different batch sizes "
                f"{sorted(batch_sizes)}."
            )
        self.coefficients = coefficient_tensors
        self.terms = term_tuple
        self.matchgate_factor = factor_tensor
        self.name = name

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, rank={self.rank}, "
            f"matchgate_factor={self.matchgate_factor is not None})"
        )

    def select_batch(self, index: int) -> "GaussianSum":
        """One element of a batched sum, with scalar coefficients and one matchgate factor.

        A sum without batch axis is returned unchanged, so this is safe to call on any sum.

        :param index: Index on the batch axis.
        :return: The sum restricted to one batch element.
        :rtype: GaussianSum
        """
        if not self.batch_shape:
            return self
        matchgate_factor = self.matchgate_factor
        if matchgate_factor is not None and matchgate_factor.ndim == 3:
            matchgate_factor = matchgate_factor[index]
        return GaussianSum(
            [coefficient[index] if coefficient.ndim else coefficient for coefficient in self.coefficients],
            self.terms,
            matchgate_factor=matchgate_factor,
            name=self.name,
        )

    @property
    def batch_shape(self) -> Tuple[int, ...]:
        """Batch shape shared by the coefficients and the matchgate factor.

        :return: ``(batch,)`` when a coefficient or the matchgate factor has a batch axis, else ``()``.
        :rtype: Tuple[int, ...]
        """
        for tensor in self.coefficients:
            if tensor.ndim == 1:
                return (int(tensor.shape[0]),)
        if self.matchgate_factor is not None and self.matchgate_factor.ndim == 3:
            return (int(self.matchgate_factor.shape[0]),)
        return ()

    @property
    def is_free(self) -> bool:
        """Whether the sum costs no branching, which holds when it is a matchgate factor alone.

        :return: True when the rank is 1 and the only term is the identity monomial.
        :rtype: bool
        """
        if self.rank != 1:
            return False
        expansion = self.terms[0].monomial_expansion()
        return len(expansion) == 1 and expansion[0][1] == ()

    @property
    def is_parity_even(self) -> bool:
        """Whether every term is parity-even, which the state needs to stay in the even sector.

        :return: True when no term has a monomial of odd weight.
        :rtype: bool
        """
        return all(term.is_parity_even for term in self.terms)

    @property
    def rank(self) -> int:
        r"""The rank :math:`r`, the number of branches that every branch is split into.

        :return: The number of terms.
        :rtype: int
        """
        return len(self.terms)
