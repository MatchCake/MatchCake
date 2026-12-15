import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import CompRxRx, CompRyRy, TraceOut
from matchcake.operations.state_preparation import ProductState

from ...configs import (
    ATOL_MATRIX_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    GRADCHECK_NONDET_TOL,
    RTOL_MATRIX_COMPARISON,
    TEST_SEED,
)
from .register_oracle import DenseRegisterOracle


class TestNonInteractingFermionicDeviceTraceOut:
    r"""
    Removal of wires from the register of ``nif.qubit`` in the middle of a circuit.

    The references are the dense simulations of :class:`DenseRegisterOracle`: with fSWAP routing, the
    qubit circuit with the fSWAP gates written out, and without it, the reduced state of the qubits.
    """

    N_WIRES = 5

    @classmethod
    def prepare(cls, is_displaced: bool, fswap_routing: bool = False, seed: int = TEST_SEED):
        """Run a first circuit on a device and on the dense reference.

        :param is_displaced: Whether the initial product state has superposed qubits.
        :type is_displaced: bool
        :param fswap_routing: The flag given to the device.
        :type fswap_routing: bool
        :param seed: Seed of the state and of the gates.
        :type seed: int
        :return: The device and the dense reference.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(cls.N_WIRES, is_displaced, seed)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(cls.N_WIRES), seed + 1)
        device = mc.NonInteractingFermionicDevice(wires=cls.N_WIRES, fswap_routing=fswap_routing)
        device.apply([ProductState(amplitudes, wires=range(cls.N_WIRES)), *operations])
        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(operations)
        return device, oracle

    @pytest.mark.parametrize("position", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_trace_out_with_fswap_routing_is_the_circuit_with_the_fswap_gates(self, position, is_displaced):
        device, oracle = self.prepare(is_displaced, fswap_routing=True)
        device.trace_out(position)
        oracle.trace_out(position, fswap_routing=True)
        assert device.barriers == ()
        assert device.wires.tolist() == list(range(self.N_WIRES - 1))
        assert oracle.compare(device) == (4 ** (self.N_WIRES - 1) - 1, 0)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES - 1), TEST_SEED + 2)
        device.apply(operations)
        oracle.apply(operations)
        assert oracle.compare(device) == (4 ** (self.N_WIRES - 1) - 1, 0)

    @pytest.mark.parametrize("position, barriers", [(0, ()), (1, (1,)), (3, (3,)), (4, ())])
    def test_trace_out_without_fswap_routing_is_the_reduced_state_behind_barriers(self, position, barriers):
        device, oracle = self.prepare(False)
        device.trace_out(position)
        oracle.trace_out(position, fswap_routing=False)
        assert device.barriers == barriers
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0
        assert (n_refused > 0) == bool(barriers)
        operations = DenseRegisterOracle.random_gates(
            DenseRegisterOracle.neighbours(self.N_WIRES - 1, barriers), TEST_SEED + 2
        )
        device.apply(operations)
        oracle.apply(operations)
        assert oracle.compare(device)[0] > 0

    @pytest.mark.parametrize("position", [0, 2, 4])
    def test_trace_out_of_a_displaced_state_without_fswap_routing_is_exact_or_refused(self, position):
        device, oracle = self.prepare(True)
        device.trace_out(position)
        oracle.trace_out(position, fswap_routing=False)
        assert oracle.compare(device)[0] > 0

    def test_gate_across_the_barrier_of_a_trace_out_is_refused(self):
        device, _ = self.prepare(False)
        device.trace_out(2)
        with pytest.raises(DeviceError, match="both sides of the gate barrier"):
            device.apply([CompRxRx([0.1, 0.2], wires=[1, 2])])

    def test_keyword_overrides_the_flag_of_the_device(self):
        device, _ = self.prepare(False, fswap_routing=False)
        device.trace_out(2, fswap_routing=True)
        assert device.barriers == ()
        device, _ = self.prepare(False, fswap_routing=True)
        device.trace_out(2, fswap_routing=False)
        assert device.barriers == (2,)

    def test_several_wires_are_removed_together(self):
        device, oracle = self.prepare(True, fswap_routing=True)
        device.trace_out([3, 1])
        oracle.trace_out(3, fswap_routing=True)
        oracle.trace_out(1, fswap_routing=True)
        assert device.wires.tolist() == [0, 1, 2]
        assert oracle.compare(device) == (4**3 - 1, 0)

    def test_barrier_of_the_current_state_is_kept_with_fswap_routing(self):
        device, _ = self.prepare(False)
        device.trace_out(3)
        assert device.barriers == (3,)
        device.trace_out(0, fswap_routing=True)
        assert device.barriers == (2,)
        device.trace_out(1, fswap_routing=True)
        assert device.barriers == (1,)

    def test_matrices_shrink_with_the_register(self):
        device, _ = self.prepare(False, fswap_routing=True)
        device.trace_out([1, 2])
        assert device.num_wires == self.N_WIRES - 2
        assert qml.math.shape(device.covariance_matrix) == (2 * self.N_WIRES - 4, 2 * self.N_WIRES - 4)
        assert device.majorana_getter.n == self.N_WIRES - 2
        device.apply([CompRxRx([0.1, 0.2], wires=[1, 2])])
        assert qml.math.shape(device.global_sptm.sptm_matrix(device.wires)) == (
            2 * self.N_WIRES - 4,
            2 * self.N_WIRES - 4,
        )

    def test_labels_above_the_removed_wire_move_down(self):
        device, oracle = self.prepare(False, fswap_routing=True)
        expected = oracle.expval("ZIIII"), oracle.expval("IIZII"), oracle.expval("IIIIZ")
        device.trace_out(1)
        np.testing.assert_allclose(
            [float(device.exact_expval(qml.Z(wire))) for wire in (0, 1, 3)],
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_register_that_does_not_start_at_zero(self):
        device = mc.NonInteractingFermionicDevice(wires=range(3, 8), fswap_routing=True)
        reference = mc.NonInteractingFermionicDevice(wires=5, fswap_routing=True)
        for other, shift in ((device, 3), (reference, 0)):
            other.apply(
                [CompRxRx([0.3, 0.7], wires=[shift + 1, shift + 2]), CompRyRy([0.2, 0.5], wires=[shift, shift + 1])]
            )
            other.trace_out(shift + 1)
            other.insert_wires_after(shift, 2)
            other.freset(shift + 3)
        assert device.wires.tolist() == [3, 4, 5, 6, 7, 8]
        np.testing.assert_allclose(
            qml.math.toarray(device.covariance_matrix),
            qml.math.toarray(reference.covariance_matrix),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_reset_of_the_device_brings_back_its_register(self):
        device, _ = self.prepare(True, fswap_routing=True)
        device.trace_out([0, 4])
        device.insert_wires_after(1, 4)
        assert device.num_wires == self.N_WIRES + 2
        device.reset()
        assert device.wires.tolist() == list(range(self.N_WIRES))
        assert device.majorana_getter.n == self.N_WIRES
        assert qml.math.shape(device.covariance_matrix) == (2 * self.N_WIRES, 2 * self.N_WIRES)
        for wire in range(self.N_WIRES):
            np.testing.assert_allclose(
                float(device.exact_expval(qml.Z(wire))), 1.0, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )

    @pytest.mark.parametrize("fswap_routing", [False, True])
    def test_gradients_flow_through_a_trace_out(self, fswap_routing):
        def circuit(angles):
            device = mc.NonInteractingFermionicDevice(wires=4, fswap_routing=fswap_routing)
            device.apply([CompRxRx(angles[0], wires=[0, 1]), CompRxRx(angles[1], wires=[1, 2])])
            device.trace_out(1)
            device.apply([CompRyRy(angles[2], wires=[1, 2])])
            return qml.math.real(device.exact_expval(qml.Z(0) @ qml.Z(1)))

        angles = torch.tensor(
            np.random.default_rng(TEST_SEED).normal(size=(3, 2)), dtype=torch.float64, requires_grad=True
        )
        assert torch.autograd.gradcheck(
            circuit, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, nondet_tol=GRADCHECK_NONDET_TOL
        )

    def test_trace_out_inside_a_qnode(self):
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        first_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 1)
        last_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES - 2), TEST_SEED + 2)

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=self.N_WIRES))
        def circuit():
            ProductState(amplitudes, wires=range(self.N_WIRES))
            for gate in first_gates:
                qml.apply(gate)
            TraceOut(wires=[1, 3], fswap_routing=True)
            for gate in last_gates:
                qml.apply(gate)
            return qml.expval(qml.X(0) @ qml.X(2)), qml.expval(qml.Z(1)), qml.expval(qml.Y(1) @ qml.X(2))

        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(first_gates)
        oracle.trace_out(3, fswap_routing=True)
        oracle.trace_out(1, fswap_routing=True)
        oracle.apply(last_gates)
        np.testing.assert_allclose(
            np.asarray(circuit(), dtype=float),
            [oracle.expval("XIX"), oracle.expval("IZI"), oracle.expval("IYX")],
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_at_least_two_wires_must_be_left(self):
        device, _ = self.prepare(False)
        with pytest.raises(ValueError, match="at least two wires are required"):
            device.trace_out([0, 1, 2, 3])

    def test_unknown_wire_is_refused(self):
        device, _ = self.prepare(False)
        with pytest.raises(ValueError, match="not wires of the device"):
            device.trace_out(9)

    def test_other_labels_than_consecutive_integers_are_refused(self):
        with pytest.raises(DeviceError, match="consecutive integers"):
            mc.NonInteractingFermionicDevice(wires=["a", "b", "c"]).trace_out("a")
