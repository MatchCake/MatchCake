from typing import Any, Optional, Tuple

import numpy as np
from pennylane.wires import Wires

from .register_operation import RegisterOperation


class InsertWires(RegisterOperation):
    r"""
    Insert wires in :math:`|0\rangle` next to a wire of a non-interacting fermionic device.

    With ``after=w``, the ``n_wires`` new wires take the labels ``w + 1, ..., w + n_wires`` and every
    label above ``w`` moves up by ``n_wires``. With ``before=w``, the new wires take the labels
    ``w, ..., w + n_wires - 1`` and every label from ``w`` on moves up by ``n_wires``.

    A wire in :math:`|0\rangle` has :math:`Z = 1`, so the Jordan-Wigner strings that run through it
    are unchanged: the insertion is exact at any position and leaves no gate barrier. On the
    covariance matrix, it adds the block of the vacuum, without entries towards the other wires.

    .. code-block:: python

        @qml.qnode(qml.device("nif.qubit", wires=3))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[1, 2])
            mc.operations.InsertWires(after=1)
            # the register is now 0, 1, 2, 3: the new wire is 2 and the former wire 2 is 3
            mc.operations.CompRyRy([0.1, 0.2], wires=[2, 3])
            return qml.probs()

    :param n_wires: Number of wires to insert.
    :type n_wires: int
    :param after: Label of the wire after which the wires are inserted.
    :type after: Optional[int]
    :param before: Label of the wire before which the wires are inserted.
    :type before: Optional[int]
    :param id: Identifier of the operation.
    :type id: Optional[str]
    :raises ValueError: If not exactly one of ``after`` and ``before`` is given, if the anchor is not
        an integer label, or if ``n_wires`` is not a positive integer.
    """

    num_wires = 1
    SIDES = ("after", "before")

    @classmethod
    def _unflatten(cls, data: Tuple[Any, ...], metadata: Tuple[Wires, Tuple[Tuple[str, Any], ...]]) -> "InsertWires":
        hyperparameters = dict(metadata[1])
        return cls(int(hyperparameters["n_wires"]), **{str(hyperparameters["side"]): metadata[0][0]})

    def __init__(
        self,
        n_wires: int = 1,
        *,
        after: Optional[int] = None,
        before: Optional[int] = None,
        id: Optional[str] = None,
    ):
        if (after is None) == (before is None):
            raise ValueError("InsertWires needs exactly one of the keywords after and before.")
        anchor = after if before is None else before
        if not isinstance(anchor, (int, np.integer)):
            raise ValueError(f"InsertWires needs the integer label of a wire as its anchor, got {anchor!r}.")
        if isinstance(n_wires, bool) or not isinstance(n_wires, (int, np.integer)) or n_wires < 1:
            raise ValueError(f"InsertWires needs a positive number of wires to insert, got {n_wires!r}.")
        self._hyperparameters = {"n_wires": int(n_wires), "side": self.SIDES[0] if before is None else self.SIDES[1]}
        super().__init__(wires=[int(anchor)], id=id)

    def relabel_before(self, label: int) -> Optional[int]:
        r"""
        Return the label that a wire had before the insertion.

        :param label: The label of a wire after the insertion.
        :type label: int
        :return: The label of the same wire before the insertion, None for an inserted wire.
        :rtype: Optional[int]
        """
        first_new_label = self.new_labels[0]
        if label < first_new_label:
            return label
        if label < first_new_label + self.n_wires:
            return None
        return label - self.n_wires

    @property
    def anchor(self) -> int:
        r"""
        Label, before the insertion, of the wire next to which the wires are inserted.

        :return: The label of the anchor wire.
        :rtype: int
        """
        return int(self.wires[0])

    @property
    def n_wires(self) -> int:
        r"""
        Number of inserted wires.

        :return: The number of inserted wires.
        :rtype: int
        """
        return int(self.hyperparameters["n_wires"])

    @property
    def side(self) -> str:
        r"""
        Side of the anchor wire on which the wires are inserted.

        :return: ``"after"`` or ``"before"``.
        :rtype: str
        """
        return str(self.hyperparameters["side"])

    @property
    def new_labels(self) -> Tuple[int, ...]:
        r"""
        Labels of the inserted wires, after the insertion.

        :return: The consecutive labels of the inserted wires.
        :rtype: Tuple[int, ...]
        """
        first_new_label = self.anchor + 1 if self.side == self.SIDES[0] else self.anchor
        return tuple(range(first_new_label, first_new_label + self.n_wires))
