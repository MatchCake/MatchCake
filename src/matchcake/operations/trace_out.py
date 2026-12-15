from typing import Optional

import numpy as np
from pennylane.wires import Wires, WiresLike

from .register_operation import RegisterOperation


class TraceOut(RegisterOperation):
    r"""
    Trace out wires of a non-interacting fermionic device and remove them from its register.

    The matrices of the device shrink, and the labels above a removed wire move down, so that the
    register stays made of consecutive integers.

    A removed wire that has kept wires on both sides leaves its Jordan-Wigner string in the Majorana
    operators of the wires on its right. Without fSWAP routing, the device continues from the
    reduced state with a gate barrier there, and refuses the gates and the observables that the
    barrier forbids, see ``reduced_state`` of ``nif.qubit``. With fSWAP routing, the wire is first
    moved to the end of the register with fSWAP gates and removed there, which leaves no barrier:
    the results are then the ones of the circuit with these fSWAP gates.

    .. code-block:: python

        @qml.qnode(qml.device("nif.qubit", wires=4, fswap_routing=True))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[1, 2])
            mc.operations.TraceOut(wires=1)
            # the register is now 0, 1, 2: the former wires 2 and 3 are 1 and 2
            mc.operations.CompRyRy([0.1, 0.2], wires=[0, 1])
            return qml.probs()

    :param wires: Labels of the wires to remove.
    :type wires: WiresLike
    :param fswap_routing: Whether the removed wires are moved with fSWAP gates so that they leave no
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
        Return the label that a wire had before the removal.

        :param label: The label of a wire after the removal.
        :type label: int
        :return: The label of the same wire before the removal.
        :rtype: Optional[int]
        """
        for removed_label in sorted(int(removed_label) for removed_label in self.wires):
            if label >= removed_label:
                label += 1
        return label

    @property
    def fswap_routing(self) -> Optional[bool]:
        r"""
        Whether the removed wires are moved with fSWAP gates.

        :return: The value given to the operation, None to take the one given to the device.
        :rtype: Optional[bool]
        """
        return self.hyperparameters["fswap_routing"]
