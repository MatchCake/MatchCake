import pennylane as qml
import pytest
from pennylane.wires import Wires

from matchcake.operations import (
    CompRxRx,
    FermionicReset,
    InsertWires,
    RegisterOperation,
    TraceOut,
)


class TestRegisterOperation:
    def test_base_class_is_abstract(self):
        with pytest.raises(TypeError):
            RegisterOperation(wires=[0])

    @pytest.mark.parametrize("operation", [InsertWires(after=0), TraceOut(wires=[0]), FermionicReset(wires=[0])])
    def test_subclasses_have_no_parameters_and_no_gradient(self, operation):
        assert isinstance(operation, RegisterOperation)
        assert operation.num_params == 0
        assert operation.grad_method is None

    def test_initial_wires_without_register_operation_are_the_wires_of_the_operations(self):
        operations = [CompRxRx([0.1, 0.2], wires=[2, 3]), CompRxRx([0.1, 0.2], wires=[0, 1])]
        assert RegisterOperation.initial_wires(operations) == Wires([0, 1, 2, 3])
        assert RegisterOperation.initial_wires(operations, later_wires=[5]) == Wires([0, 1, 2, 3, 5])

    def test_initial_wires_keep_the_order_of_other_labels(self):
        operations = [qml.X("b"), qml.Y("a"), qml.Z("c"), qml.X("a")]
        assert RegisterOperation.initial_wires(operations) == Wires(["b", "a", "c"])

    def test_initial_wires_follow_the_labels_back_through_the_register_operations(self):
        operations = [
            CompRxRx([0.1, 0.2], wires=[1, 2]),
            InsertWires(after=1),
            CompRxRx([0.1, 0.2], wires=[2, 3]),
            FermionicReset(wires=1),
            TraceOut(wires=0),
        ]
        assert RegisterOperation.initial_wires(operations) == Wires([0, 1, 2])
        assert RegisterOperation.initial_wires(operations, later_wires=[0, 2]) == Wires([0, 1, 2])
        # the label 3 after the trace-out is the wire 4 before it, and the wire 3 before the insertion
        assert RegisterOperation.initial_wires(operations, later_wires=[3]) == Wires([0, 1, 2, 3])

    def test_initial_wires_go_back_through_the_register_operations_in_reverse_order(self):
        operations = [InsertWires(2, after=0), TraceOut(wires=0)]
        # the label 2 after the trace-out is the wire 3 before it, and the wire 1 before the insertion
        assert RegisterOperation.initial_wires(operations, later_wires=[2]) == Wires([0, 1])
        # the label 1 after the trace-out is the wire 2 before it, which was inserted
        assert RegisterOperation.initial_wires(operations, later_wires=[1]) == Wires([0])

    def test_initial_wires_are_completed_into_consecutive_integers(self):
        assert RegisterOperation.initial_wires([TraceOut(wires=0)], later_wires=[1]) == Wires([0, 1, 2])
        assert RegisterOperation.initial_wires([qml.Z(0), qml.Z(3)]) == Wires([0, 3])

    def test_initial_wires_leave_out_the_inserted_wires(self):
        operations = [InsertWires(2, before=0), CompRxRx([0.1, 0.2], wires=[0, 1]), CompRxRx([0.1, 0.2], wires=[2, 3])]
        assert RegisterOperation.initial_wires(operations) == Wires([0, 1])
