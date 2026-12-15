from typing import Optional

import numpy as np
from pennylane.wires import Wires, WiresLike

from .register_operation import RegisterOperation


class FermionicReset(RegisterOperation):
    r"""
    Reset wires of a non-interacting fermionic device to :math:`|0\rangle`, whatever their state.

    The wires are traced out, and fresh wires in :math:`|0\rangle` take their places: the register and
    its labels do not change. On the covariance matrix, the rows and the columns of the Majorana
    operators of a reset wire are set to zero, and the block of the vacuum is written on its
    diagonal. The other wires are left in the state that
    :class:`~matchcake.operations.TraceOut` leaves them in, with the same choice of fSWAP routing.

    This is not the reset of a qubit. A reset wire that is entangled with wires on both of its sides
    leaves its Jordan-Wigner string in the Majorana operators of the wires on its right. Without
    fSWAP routing, the device puts a gate barrier there. With fSWAP routing, the wire is moved to the
    end of the register with fSWAP gates, discarded, and a fresh wire is moved back to its place:
    the results are then the ones of the circuit with these fSWAP gates.

    .. code-block:: python

        @qml.qnode(qml.device("nif.qubit", wires=3, fswap_routing=True))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[0, 1])
            mc.operations.CompRxRx([0.2, 0.5], wires=[1, 2])
            mc.operations.FermionicReset(wires=1)
            mc.operations.CompRyRy([0.1, 0.2], wires=[1, 2])
            return qml.probs()

    :param wires: Labels of the wires to reset.
    :type wires: WiresLike
    :param fswap_routing: Whether the discarded wires are moved with fSWAP gates so that they leave no
        gate barrier. ``None`` takes the value given to the device.
    :type fswap_routing: Optional[bool]
    :param id: Identifier of the operation.
    :type id: Optional[str]
    :raises ValueError: If no wire is given or if a label is not an integer.
    """

    def __init__(self, wires: WiresLike, fswap_routing: Optional[bool] = None, id: Optional[str] = None):
        wires = Wires(wires)
        if len(wires) == 0:
            raise ValueError(f"{type(self).__name__} needs at least one wire.")
        if any(not isinstance(label, (int, np.integer)) for label in wires):
            raise ValueError(f"{type(self).__name__} needs integer wire labels, got {wires.tolist()}.")
        self._hyperparameters = {"fswap_routing": None if fswap_routing is None else bool(fswap_routing)}
        super().__init__(wires=wires, id=id)

    def relabel_before(self, label: int) -> Optional[int]:
        r"""
        Return the label that a wire had before the reset, which is the same.

        :param label: The label of a wire after the reset.
        :type label: int
        :return: The same label.
        :rtype: Optional[int]
        """
        return label

    @property
    def fswap_routing(self) -> Optional[bool]:
        r"""
        Whether the discarded wires are moved with fSWAP gates.

        :return: The value given to the operation, None to take the one given to the device.
        :rtype: Optional[bool]
        """
        return self.hyperparameters["fswap_routing"]
