import copy

import pennylane as qml
import pytest
from pennylane.wires import Wires

from matchcake.operations import InsertWires


class TestInsertWires:
    def test_insertion_after_a_wire(self):
        operation = InsertWires(2, after=3)
        assert operation.wires == Wires([3])
        assert operation.anchor == 3
        assert operation.n_wires == 2
        assert operation.side == "after"
        assert operation.new_labels == (4, 5)

    def test_insertion_before_a_wire(self):
        operation = InsertWires(before=3)
        assert operation.n_wires == 1
        assert operation.side == "before"
        assert operation.new_labels == (3,)

    @pytest.mark.parametrize("keywords", [{}, {"after": 0, "before": 1}])
    def test_exactly_one_anchor_is_needed(self, keywords):
        with pytest.raises(ValueError, match="exactly one of the keywords after and before"):
            InsertWires(**keywords)

    def test_anchor_must_be_an_integer_label(self):
        with pytest.raises(ValueError, match="integer label"):
            InsertWires(after="a")

    @pytest.mark.parametrize("n_wires", [0, -2, 1.5, True])
    def test_number_of_wires_must_be_a_positive_integer(self, n_wires):
        with pytest.raises(ValueError, match="positive number of wires"):
            InsertWires(n_wires, after=0)

    @pytest.mark.parametrize(
        "operation, labels_before",
        [
            (InsertWires(2, after=1), [0, 1, None, None, 2, 3]),
            (InsertWires(2, before=1), [0, None, None, 1, 2, 3]),
            (InsertWires(before=0), [None, 0, 1, 2, 3, 4]),
        ],
    )
    def test_relabel_before(self, operation, labels_before):
        assert [operation.relabel_before(label) for label in range(6)] == labels_before

    @pytest.mark.parametrize("operation", [InsertWires(2, after=1), InsertWires(before=4)])
    def test_copies_keep_the_anchor_and_the_number_of_wires(self, operation):
        data, metadata = operation._flatten()
        rebuilt = InsertWires._unflatten(data, metadata)
        for other in (rebuilt, copy.copy(operation), copy.deepcopy(operation)):
            assert (other.anchor, other.n_wires, other.side) == (operation.anchor, operation.n_wires, operation.side)
        assert qml.equal(rebuilt, operation)

    def test_queuing_in_a_tape(self):
        with qml.tape.QuantumTape() as tape:
            InsertWires(after=1)
        assert len(tape.operations) == 1
        assert isinstance(tape.operations[0], InsertWires)
