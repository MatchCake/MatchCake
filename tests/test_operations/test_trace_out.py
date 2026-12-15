import copy

import pennylane as qml
import pytest
from pennylane.wires import Wires

from matchcake.operations import TraceOut


class TestTraceOut:
    def test_wires_and_fswap_routing(self):
        operation = TraceOut(wires=[2, 0])
        assert operation.wires == Wires([2, 0])
        assert operation.fswap_routing is None
        assert TraceOut(wires=1, fswap_routing=True).fswap_routing is True
        assert TraceOut(wires=1, fswap_routing=0).fswap_routing is False

    def test_at_least_one_wire_is_needed(self):
        with pytest.raises(ValueError, match="at least one wire"):
            TraceOut(wires=[])

    def test_labels_must_be_integers(self):
        with pytest.raises(ValueError, match="integer wire labels"):
            TraceOut(wires=["a", 1])

    def test_relabel_before(self):
        operation = TraceOut(wires=[3, 1])
        assert [operation.relabel_before(label) for label in range(4)] == [0, 2, 4, 5]

    @pytest.mark.parametrize("fswap_routing", [None, False, True])
    def test_copies_keep_the_wires_and_fswap_routing(self, fswap_routing):
        operation = TraceOut(wires=[1, 2], fswap_routing=fswap_routing)
        data, metadata = operation._flatten()
        rebuilt = TraceOut._unflatten(data, metadata)
        for other in (rebuilt, copy.copy(operation), copy.deepcopy(operation)):
            assert other.wires == operation.wires
            assert other.fswap_routing is fswap_routing
        assert qml.equal(rebuilt, operation)
        assert not qml.equal(operation, TraceOut(wires=[1, 2], fswap_routing=not fswap_routing))

    def test_queuing_in_a_tape(self):
        with qml.tape.QuantumTape() as tape:
            TraceOut(wires=1)
        assert len(tape.operations) == 1
        assert isinstance(tape.operations[0], TraceOut)
