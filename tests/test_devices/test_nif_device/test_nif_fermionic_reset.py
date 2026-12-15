import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import CompRxRx, CompRyRy, FermionicReset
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


class TestNonInteractingFermionicDeviceFermionicReset:
    r"""
    Reset of wires of ``nif.qubit`` in the middle of a circuit.

    The references are the dense simulations of :class:`DenseRegisterOracle`: with fSWAP routing, the
    qubit circuit with the fSWAP gates written out, and without it, the reset of the qubits.
    """

    N_WIRES = 4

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

    @pytest.mark.parametrize("position", [0, 1, 2, 3])
    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_reset_with_fswap_routing_is_the_circuit_with_the_fswap_gates(self, position, is_displaced):
        device, oracle = self.prepare(is_displaced, fswap_routing=True)
        device.freset(position)
        oracle.reset(position, fswap_routing=True)
        assert device.barriers == ()
        assert device.wires.tolist() == list(range(self.N_WIRES))
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 2)
        device.apply(operations)
        oracle.apply(operations)
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("position, barriers", [(0, ()), (1, (2,)), (2, (3,)), (3, ())])
    def test_reset_without_fswap_routing_is_the_reset_of_the_qubits_behind_barriers(self, position, barriers):
        device, oracle = self.prepare(False)
        device.freset(position)
        oracle.reset(position, fswap_routing=False)
        assert device.barriers == barriers
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0
        assert (n_refused > 0) == bool(barriers)
        operations = DenseRegisterOracle.random_gates(
            DenseRegisterOracle.neighbours(self.N_WIRES, barriers), TEST_SEED + 2
        )
        device.apply(operations)
        oracle.apply(operations)
        assert oracle.compare(device)[0] > 0

    @pytest.mark.parametrize("position", [0, 1, 2, 3])
    def test_reset_of_a_displaced_state_without_fswap_routing_is_exact_or_refused(self, position):
        device, oracle = self.prepare(True)
        device.freset(position)
        oracle.reset(position, fswap_routing=False)
        assert oracle.compare(device)[0] > 0

    def test_gate_across_the_barrier_of_a_reset_is_refused(self):
        device, _ = self.prepare(False)
        device.freset(1)
        with pytest.raises(DeviceError, match="both sides of the gate barrier"):
            device.apply([CompRxRx([0.1, 0.2], wires=[1, 2])])

    def test_keyword_overrides_the_flag_of_the_device(self):
        device, _ = self.prepare(False, fswap_routing=False)
        device.freset(1, fswap_routing=True)
        assert device.barriers == ()
        device, _ = self.prepare(False, fswap_routing=True)
        device.freset(1, fswap_routing=False)
        assert device.barriers == (2,)

    def test_reset_of_several_wires(self):
        device, oracle = self.prepare(True, fswap_routing=True)
        device.freset([2, 1])
        oracle.reset(1, fswap_routing=True)
        oracle.reset(2, fswap_routing=True)
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    def test_reset_of_every_wire_is_the_zero_state(self):
        device, _ = self.prepare(True)
        device.freset(range(self.N_WIRES))
        assert device.barriers == ()
        for wire in range(self.N_WIRES):
            np.testing.assert_allclose(
                float(device.exact_expval(qml.Z(wire))), 1.0, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )
        device.apply([CompRxRx([0.1, 0.2], wires=[1, 2])])
        assert abs(float(device.exact_expval(qml.Z(1)))) < 1.0

    def test_reset_wire_is_in_the_zero_state(self):
        device, _ = self.prepare(True, fswap_routing=True)
        device.freset(2)
        np.testing.assert_allclose(
            float(device.exact_expval(qml.Z(2))), 1.0, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    def test_reset_then_idle_is_a_trace_out(self):
        device, _ = self.prepare(False, fswap_routing=True)
        expected = qml.math.toarray(device.reduced_state([0, 1, 3]).covariance_matrix)
        device.freset(2)
        np.testing.assert_allclose(
            qml.math.toarray(device.reduced_covariance_matrix([0, 1, 3])),
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_reset_keeps_a_batch_of_parameters(self):
        rng = np.random.default_rng(TEST_SEED)
        angles = rng.normal(size=(3, 2))
        batched_device = mc.NonInteractingFermionicDevice(wires=self.N_WIRES, fswap_routing=True)
        batched_device.apply([CompRxRx(angles, wires=[0, 1]), CompRxRx(angles, wires=[1, 2])])
        batched_device.freset(1)
        batched_device.apply([CompRyRy(angles, wires=[1, 2])])
        covariance = qml.math.toarray(batched_device.covariance_matrix)
        assert covariance.shape == (3, 2 * self.N_WIRES, 2 * self.N_WIRES)
        for index in range(3):
            device = mc.NonInteractingFermionicDevice(wires=self.N_WIRES, fswap_routing=True)
            device.apply([CompRxRx(angles[index], wires=[0, 1]), CompRxRx(angles[index], wires=[1, 2])])
            device.freset(1)
            device.apply([CompRyRy(angles[index], wires=[1, 2])])
            np.testing.assert_allclose(
                covariance[index],
                qml.math.toarray(device.covariance_matrix),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=RTOL_MATRIX_COMPARISON,
            )

    @pytest.mark.parametrize("fswap_routing", [False, True])
    def test_gradients_flow_through_a_reset(self, fswap_routing):
        def circuit(angles):
            device = mc.NonInteractingFermionicDevice(wires=self.N_WIRES, fswap_routing=fswap_routing)
            device.apply([CompRxRx(angles[0], wires=[0, 1]), CompRxRx(angles[1], wires=[1, 2])])
            device.freset(1)
            device.apply([CompRyRy(angles[2], wires=[0, 1])])
            return qml.math.real(device.exact_expval(qml.Z(0) @ qml.Z(1)))

        angles = torch.tensor(
            np.random.default_rng(TEST_SEED).normal(size=(3, 2)), dtype=torch.float64, requires_grad=True
        )
        assert torch.autograd.gradcheck(
            circuit, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, nondet_tol=GRADCHECK_NONDET_TOL
        )

    @pytest.mark.parametrize("fswap_routing", [None, True])
    def test_reset_inside_a_qnode(self, fswap_routing):
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, False, TEST_SEED)
        first_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 1)
        last_gates = DenseRegisterOracle.random_gates([[0, 1]], TEST_SEED + 2)

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=self.N_WIRES, fswap_routing=True))
        def circuit():
            ProductState(amplitudes, wires=range(self.N_WIRES))
            for gate in first_gates:
                qml.apply(gate)
            FermionicReset(wires=2, fswap_routing=fswap_routing)
            for gate in last_gates:
                qml.apply(gate)
            return qml.expval(qml.X(0) @ qml.X(3)), qml.expval(qml.Z(2)), qml.expval(qml.Y(1) @ qml.X(3))

        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(first_gates)
        oracle.reset(2, fswap_routing=True)
        oracle.apply(last_gates)
        np.testing.assert_allclose(
            np.asarray(circuit(), dtype=float),
            [oracle.expval("XIIX"), oracle.expval("IIZI"), oracle.expval("IYIX")],
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_unknown_wire_is_refused(self):
        device, _ = self.prepare(False)
        with pytest.raises(ValueError, match="not wires of the device"):
            device.freset(7)

    def test_other_labels_than_consecutive_integers_are_refused(self):
        device = mc.NonInteractingFermionicDevice(wires=["a", "b", "c"])
        with pytest.raises(DeviceError, match="consecutive integers"):
            device.freset("b")
        with pytest.raises(DeviceError, match="before the device has wires"):
            mc.NonInteractingFermionicDevice().freset(0)
