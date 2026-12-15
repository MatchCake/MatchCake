from abc import abstractmethod
from typing import Any, Iterable, List, Optional

import numpy as np
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires


class RegisterOperation(Operation):
    r"""
    Base class of the operations that change the register of a non-interacting fermionic device.

    Such an operation inserts wires, removes wires or resets wires in the middle of a circuit. It is
    not a gate: the device reads its current covariance matrix, edits it, and continues from the
    result.

    The wire labels of the device are integers that stay sorted and consecutive. Inserting wires
    moves the labels above them up, and removing wires moves the labels above them down. A label in
    a circuit therefore designates the wire that has this label at the point where the label
    appears. :meth:`relabel_before` gives the label that a wire had before the operation, and
    :meth:`initial_wires` uses it to find the register that a circuit starts from.

    :Note: The transforms that reorder the gates of a circuit, such as
        :func:`pennylane.transforms.cancel_inverses`, must not be applied to a circuit with register
        operations. They consider that two operations on different wires commute, while an operation
        that inserts or removes wires changes the meaning of every label above them: two gates with
        the same labels on each side of it do not act on the same wires.
    """

    num_params = 0
    grad_method = None

    @staticmethod
    def initial_wires(operations: Iterable[Operator], later_wires: Iterable[Any] = ()) -> Wires:
        r"""
        Return the wires that the register must hold before the first of the given operations.

        The label of every wire that an operation acts on is followed back through the register
        operations that come before it. The wires that a register operation created are left out.
        Without register operation, the result holds the wires of the operations. With one, the
        integer labels are completed into consecutive integers, since a register that changes is made
        of consecutive integers: a wire that no gate acts on before it is traced out is then part of
        the result.

        :param operations: The operations of a circuit, in the order they are applied.
        :type operations: Iterable[Operator]
        :param later_wires: Labels that are read after the last operation, such as the wires of the
            measurements.
        :type later_wires: Iterable[Any]
        :return: The wires of the initial register. Integer labels are sorted.
        :rtype: Wires
        """
        register_operations: List[RegisterOperation] = []
        labels: List[Any] = []

        def add_label(label: Any) -> None:
            initial_label = label
            if isinstance(label, (int, np.integer)):
                initial_label = int(label)
                for register_operation in reversed(register_operations):
                    initial_label = register_operation.relabel_before(initial_label)
                    if initial_label is None:
                        return
            if initial_label not in labels:
                labels.append(initial_label)

        for operation in operations:
            for label in operation.wires:
                add_label(label)
            if isinstance(operation, RegisterOperation):
                register_operations.append(operation)
        for label in later_wires:
            add_label(label)
        if all(isinstance(label, int) for label in labels):
            labels = sorted(labels)
            if register_operations and labels:
                labels = list(range(labels[0], labels[-1] + 1))
        return Wires(labels)

    @abstractmethod
    def relabel_before(self, label: int) -> Optional[int]:
        r"""
        Return the label that a wire had before this operation.

        :param label: The label of a wire after this operation.
        :type label: int
        :return: The label of the same wire before this operation, None for a wire that this
            operation created.
        :rtype: Optional[int]
        """
