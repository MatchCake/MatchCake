from typing import Optional, Tuple

import numpy as np
import torch

from ...typing import TensorLike
from .gaussian_sum import GaussianSum


class BranchingEvent:
    r"""One sum applied to a state, recorded with the frame it acted in.

    A gate in the canonical form :math:`U = G \sum_a c_a G_a` is applied at a definite point of the
    circuit. The evaluation of the same circuit in the operator picture needs the gate and also the
    matchgates that came before it, since every Majorana factor of :math:`G_a` has to be transported
    to the frame of the final state. This class is that record, kept for the overlap-free evaluator.

    ``sptm_prefix`` is the single-particle transition matrix of the matchgates applied before the
    sum. The matchgate factor :math:`G` belongs to the matchgates applied after it: a caller that
    records the events in circuit order stores the prefix as it is when the event occurs, and
    composes :math:`G` into the running prefix afterwards.

    :param gaussian_sum: The gate in canonical form.
    :param sptm_prefix: Real transition matrix of every matchgate applied before this event, of shape
        ``(2n, 2n)`` or ``(batch, 2n, 2n)``, or ``None`` when no matchgate came before it.
    :raises ValueError: if the prefix is not square, has more than one batch axis, or has a batch
        size different from the one of the sum.
    """

    def __init__(self, gaussian_sum: GaussianSum, sptm_prefix: Optional[TensorLike] = None):
        self.gaussian_sum = gaussian_sum
        self.sptm_prefix: Optional[torch.Tensor] = None
        if sptm_prefix is None:
            return
        prefix = sptm_prefix if isinstance(sptm_prefix, torch.Tensor) else torch.as_tensor(np.asarray(sptm_prefix))
        if prefix.ndim not in (2, 3) or prefix.shape[-1] != prefix.shape[-2]:
            raise ValueError(
                f"The prefix of a BranchingEvent must have the shape (2n, 2n) or (batch, 2n, 2n), got "
                f"{tuple(prefix.shape)}."
            )
        if prefix.ndim == 3 and gaussian_sum.batch_shape not in ((), (int(prefix.shape[0]),)):
            raise ValueError(
                f"The prefix of a BranchingEvent has the batch size {int(prefix.shape[0])}, and its sum has "
                f"the batch size {gaussian_sum.batch_shape[0]}."
            )
        self.sptm_prefix = prefix

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.gaussian_sum.name!r}, rank={self.rank}, "
            f"prefixed={self.sptm_prefix is not None})"
        )

    def select_batch(self, index: int) -> "BranchingEvent":
        """One element of a batched event, in the gate and in the transition matrix.

        Each part can be batched alone: a batched gate parameter batches the sum, and a batched
        matchgate elsewhere in the circuit batches the prefix. A part shared by the batch is passed
        unchanged.

        :param index: Index on the batch axis.
        :return: The event restricted to one batch element.
        :rtype: BranchingEvent
        """
        prefix = self.sptm_prefix
        if prefix is not None and prefix.ndim == 3:
            prefix = prefix[index]
        return BranchingEvent(self.gaussian_sum.select_batch(index), prefix)

    @property
    def monomial_counts(self) -> Tuple[int, ...]:
        """Number of Majorana monomials in the expansion of each term of the sum.

        A term gives one operator string per monomial, so the size of the operator expansion is a
        product of these counts.

        :return: One count per term, in the order of the terms.
        :rtype: Tuple[int, ...]
        """
        return tuple(len(term.monomial_expansion()) for term in self.gaussian_sum.terms)

    @property
    def rank(self) -> int:
        r"""The rank :math:`r` of the sum.

        :return: The number of terms.
        :rtype: int
        """
        return self.gaussian_sum.rank
