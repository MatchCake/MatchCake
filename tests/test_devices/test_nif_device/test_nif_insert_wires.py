import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import CompRxRx, CompRyRy, InsertWires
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


class TestNonInteractingFermionicDeviceInsertWires:
    r"""
    Insertion of wires in :math:`|0\rangle` in the register of ``nif.qubit``.

    The reference is the dense state with fresh qubits in :math:`|0\rangle` at the same positions, see
    :class:`DenseRegisterOracle`.
    """

    N_WIRES = 3

    @classmethod
    def prepare(cls, is_displaced: bool, seed: int = TEST_SEED):
        """Run a first circuit on a device and on the dense reference.

        :param is_displaced: Whether the initial product state has superposed qubits.
        :type is_displaced: bool
        :param seed: Seed of the state and of the gates.
        :type seed: int
        :return: The device and the dense reference.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(cls.N_WIRES, is_displaced, seed)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(cls.N_WIRES), seed + 1)
        device = mc.NonInteractingFermionicDevice(wires=cls.N_WIRES)
        device.apply([ProductState(amplitudes, wires=range(cls.N_WIRES)), *operations])
        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(operations)
        return device, oracle

    @pytest.mark.parametrize("wire", [0, 1, 2])
    @pytest.mark.parametrize("side", ["after", "before"])
    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_inserted_wire_is_a_fresh_qubit_at_its_position(self, wire, side, is_displaced):
        device, oracle = self.prepare(is_displaced)
        getattr(device, f"insert_wires_{side}")(wire)
        oracle.insert_zero(wire + 1 if side == "after" else wire)
        assert device.wires.tolist() == list(range(self.N_WIRES + 1))
        assert device.barriers == ()
        assert oracle.compare(device) == (4 ** (self.N_WIRES + 1) - 1, 0)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES + 1), TEST_SEED + 2)
        device.apply(operations)
        oracle.apply(operations)
        assert oracle.compare(device) == (4 ** (self.N_WIRES + 1) - 1, 0)

    def test_several_wires_are_inserted_together(self):
        device, oracle = self.prepare(True)
        device.insert_wires_after(0, 2)
        oracle.insert_zero(1)
        oracle.insert_zero(2)
        assert device.wires.tolist() == [0, 1, 2, 3, 4]
        assert oracle.compare(device) == (4**5 - 1, 0)

    def test_matrices_grow_with_the_register(self):
        device, _ = self.prepare(False)
        device.insert_wires_before(0, 2)
        assert device.num_wires == self.N_WIRES + 2
        assert qml.math.shape(device.covariance_matrix) == (2 * self.N_WIRES + 4, 2 * self.N_WIRES + 4)
        assert device.majorana_getter.n == self.N_WIRES + 2
        device.apply([CompRxRx([0.1, 0.2], wires=[3, 4])])
        assert qml.math.shape(device.global_sptm.sptm_matrix(device.wires)) == (
            2 * self.N_WIRES + 4,
            2 * self.N_WIRES + 4,
        )

    def test_labels_above_the_inserted_wire_move_up(self):
        device, oracle = self.prepare(False)
        expected = oracle.expval("IZI"), oracle.expval("IIZ")
        device.insert_wires_after(0)
        np.testing.assert_allclose(
            [float(device.exact_expval(qml.Z(2))), float(device.exact_expval(qml.Z(3)))],
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        np.testing.assert_allclose(
            float(device.exact_expval(qml.Z(1))), 1.0, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize(
        "side, wire, barriers, allowed_gate_wires",
        [
            ("after", 1, (3,), [1, 2]),
            ("before", 2, (3,), [1, 2]),
            ("before", 1, (3,), [0, 1]),
            ("after", 2, (2,), [2, 3]),
        ],
    )
    def test_barrier_of_the_current_state_stays_before_its_wire(self, side, wire, barriers, allowed_gate_wires):
        first_device, _ = self.prepare(False)
        first_device.insert_wires_after(2)
        device = mc.NonInteractingFermionicDevice(wires=3)
        device.apply([first_device.reduced_state([0, 1, 3])])
        assert device.barriers == (2,)
        getattr(device, f"insert_wires_{side}")(wire)
        assert device.barriers == barriers
        device.apply([CompRxRx([0.1, 0.2], wires=allowed_gate_wires)])
        with pytest.raises(DeviceError, match="both sides of the gate barrier"):
            device.apply([CompRxRx([0.1, 0.2], wires=[barriers[0] - 1, barriers[0]])])

    def test_insertion_in_front_of_a_leading_barrier(self):
        first_device, _ = self.prepare(True)
        device = mc.NonInteractingFermionicDevice(wires=2)
        device.apply([first_device.reduced_state([1, 2])])
        assert device.barriers == (0,)
        assert device.state_prep_op.odd_part_dropped
        device.insert_wires_before(0)
        assert device.barriers == (1,)
        assert device.state_prep_op.odd_part_dropped

    def test_gradients_flow_through_an_insertion(self):
        def circuit(angles):
            device = mc.NonInteractingFermionicDevice(wires=self.N_WIRES)
            device.apply([CompRxRx(angles[0], wires=[0, 1]), CompRxRx(angles[1], wires=[1, 2])])
            device.insert_wires_after(1)
            device.apply([CompRyRy(angles[2], wires=[2, 3])])
            return qml.math.real(device.exact_expval(qml.Z(1) @ qml.Z(3)))

        angles = torch.tensor(
            np.random.default_rng(TEST_SEED).normal(size=(3, 2)), dtype=torch.float64, requires_grad=True
        )
        assert torch.autograd.gradcheck(
            circuit, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, nondet_tol=GRADCHECK_NONDET_TOL
        )

    def test_insertion_inside_a_qnode(self):
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        first_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 1)
        last_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES + 2), TEST_SEED + 2)

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=self.N_WIRES))
        def circuit():
            ProductState(amplitudes, wires=range(self.N_WIRES))
            for gate in first_gates:
                qml.apply(gate)
            InsertWires(2, before=1)
            for gate in last_gates:
                qml.apply(gate)
            return qml.expval(qml.X(0) @ qml.X(4)), qml.expval(qml.Z(2)), qml.expval(qml.Y(1) @ qml.X(3))

        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(first_gates)
        oracle.insert_zero(1)
        oracle.insert_zero(2)
        oracle.apply(last_gates)
        np.testing.assert_allclose(
            np.asarray(circuit(), dtype=float),
            [oracle.expval("XIIIX"), oracle.expval("IIZII"), oracle.expval("IYIXI")],
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("n_wires", [0, -1, 1.5, True])
    def test_number_of_wires_must_be_a_positive_integer(self, n_wires):
        device, _ = self.prepare(False)
        with pytest.raises(ValueError, match="positive integer"):
            device.insert_wires_after(0, n_wires)

    def test_unknown_anchor_is_refused(self):
        device, _ = self.prepare(False)
        with pytest.raises(ValueError, match="not wires of the device"):
            device.insert_wires_before(5)

    def test_other_labels_than_consecutive_integers_are_refused(self):
        with pytest.raises(DeviceError, match="consecutive integers"):
            mc.NonInteractingFermionicDevice(wires=["a", "b", "c"]).insert_wires_after("a")
        device = mc.NonInteractingFermionicDevice()
        device.apply([CompRxRx([0.1, 0.2], wires=[0, 1]), CompRxRx([0.1, 0.2], wires=[3, 4])])
        with pytest.raises(DeviceError, match="consecutive integers"):
            device.insert_wires_after(0)
