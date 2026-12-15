import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import (
    CompRxRx,
    CompRyRy,
    FermionicReset,
    InsertWires,
    TraceOut,
    fSWAP,
)
from matchcake.operations.single_particle_transition_matrices import (
    SingleParticleTransitionMatrixOperation,
)

from ...configs import (
    ATOL_APPROX_COMPARISON,
    ATOL_MATRIX_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    GRADCHECK_NONDET_TOL,
    RTOL_MATRIX_COMPARISON,
    TEST_SEED,
)
from .register_oracle import DenseRegisterOracle


class TestNonInteractingFermionicDeviceDynamicRegisterQNode:
    r"""
    Circuits that insert, trace out and reset wires of ``nif.qubit`` inside a QNode.

    A label designates the wire that has it at the point of the circuit where the label appears. The
    reference is the dense simulation of :class:`DenseRegisterOracle` with the fSWAP gates written out.
    """

    ANGLES = np.random.default_rng(TEST_SEED).normal(size=(3, 2))

    @staticmethod
    def random_sptm_matrices(sizes):
        """Draw random single-particle transition matrices.

        :param sizes: Number of wires of each matrix.
        :return: The matrices, of shape ``(2n, 2n)`` for ``n`` wires.
        """
        return [
            SingleParticleTransitionMatrixOperation.random_params(wires=range(n_wires), seed=TEST_SEED + index)
            for index, n_wires in enumerate(sizes)
        ]

    @staticmethod
    def swap_and_cz_gates(moved_wires, n_steps: int):
        """Write the fSWAP gates that move qubits to the right as PennyLane SWAP and CZ gates.

        :param moved_wires: The first position of every moved qubit, the rightmost one first.
        :param n_steps: Number of positions each qubit is moved by.
        :type n_steps: int
        :return: The list of gates, a CZ and a SWAP for every fSWAP.
        """
        gates = []
        for start in moved_wires:
            for position in range(start, start + n_steps):
                gates.extend([qml.CZ(wires=[position, position + 1]), qml.SWAP(wires=[position, position + 1])])
        return gates

    @staticmethod
    def pennylane_probabilities(n_wires: int, operations, wires) -> np.ndarray:
        """Run a circuit on ``default.qubit`` and return the probabilities of some of its qubits.

        :param n_wires: Number of qubits.
        :type n_wires: int
        :param operations: PennyLane gates, built outside of a queuing context.
        :param wires: The qubits whose probabilities are returned.
        :return: The probabilities, of shape ``(2^k,)`` for ``k`` qubits.
        :rtype: np.ndarray
        """

        @qml.qnode(qml.device("default.qubit", wires=n_wires))
        def circuit():
            for operation in operations:
                qml.apply(operation)
            return qml.probs(wires=wires)

        return np.asarray(circuit(), dtype=float)

    @classmethod
    def circuit_body(cls, angles):
        """Queue a circuit on three wires that inserts a wire, resets a wire and traces out a wire.

        :param angles: Angles of the three gates, shape ``(3, 2)``.
        :return: None
        """
        CompRxRx(angles[0], wires=[0, 1])
        CompRxRx(angles[1], wires=[1, 2])
        InsertWires(after=1)
        CompRyRy(angles[2], wires=[2, 3])
        FermionicReset(wires=1)
        CompRxRx(angles[0], wires=[1, 2])
        TraceOut(wires=0)

    @classmethod
    def reference(cls, angles: np.ndarray) -> DenseRegisterOracle:
        """Run the circuit of :meth:`circuit_body` on the dense reference, with fSWAP routing.

        :param angles: Angles of the three gates, shape ``(3, 2)``.
        :type angles: np.ndarray
        :return: The dense reference, on the final register of three wires.
        :rtype: DenseRegisterOracle
        """
        oracle = DenseRegisterOracle(np.eye(2, dtype=complex)[[0, 0, 0]])
        oracle.apply([CompRxRx(angles[0], wires=[0, 1]), CompRxRx(angles[1], wires=[1, 2])])
        oracle.insert_zero(2)
        oracle.apply([CompRyRy(angles[2], wires=[2, 3])])
        oracle.reset(1, fswap_routing=True)
        oracle.apply([CompRxRx(angles[0], wires=[1, 2])])
        oracle.trace_out(0, fswap_routing=True)
        return oracle

    @pytest.mark.parametrize("wires", [3, None])
    def test_circuit_with_a_changing_register(self, wires):
        device = mc.NonInteractingFermionicDevice(wires=wires, fswap_routing=True)

        @qml.qnode(device)
        def circuit():
            self.circuit_body(self.ANGLES)
            return qml.expval(qml.Z(0) @ qml.Z(2)), qml.expval(qml.X(0) @ qml.X(1)), qml.expval(qml.Y(0) @ qml.X(2))

        oracle = self.reference(self.ANGLES)
        expected = [oracle.expval("ZIZ"), oracle.expval("XXI"), oracle.expval("YIX")]
        for _ in range(2):
            # the second execution starts from the initial register again
            np.testing.assert_allclose(
                np.asarray(circuit(), dtype=float), expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )
        assert device.wires.tolist() == [0, 1, 2]
        assert device._initial_wires.tolist() == [0, 1, 2]
        assert qml.math.shape(device.covariance_matrix) == (6, 6)

    def test_register_is_left_readable_after_an_execution_and_restored_by_the_next_one(self):
        device = mc.NonInteractingFermionicDevice(wires=4, fswap_routing=True)

        @qml.qnode(device)
        def shrinking_circuit():
            CompRxRx(self.ANGLES[0], wires=[1, 2])
            TraceOut(wires=[0, 1])
            return qml.expval(qml.Z(0))

        @qml.qnode(device)
        def plain_circuit():
            CompRxRx(self.ANGLES[0], wires=[2, 3])
            return qml.expval(qml.Z(3))

        shrinking_circuit()
        assert device.wires.tolist() == [0, 1]
        assert qml.math.shape(device.covariance_matrix) == (4, 4)
        plain_circuit()
        assert device.wires.tolist() == [0, 1, 2, 3]

    def test_probabilities_and_samples_are_on_the_final_register(self):
        oracle = self.reference(self.ANGLES)

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True))
        def circuit():
            self.circuit_body(self.ANGLES)
            return qml.probs()

        probabilities = np.asarray(circuit(), dtype=float)
        assert probabilities.shape == (8,)
        z_expvals = [oracle.expval(word) for word in ("ZII", "IZI", "IIZ")]
        bits = np.array([[(index >> (2 - wire)) & 1 for wire in range(3)] for index in range(8)])
        np.testing.assert_allclose(
            ((1 - 2 * bits) * probabilities[:, None]).sum(axis=0),
            z_expvals,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True, shots=4000))
        def sampled_circuit():
            self.circuit_body(self.ANGLES)
            return qml.sample()

        samples = np.asarray(sampled_circuit())
        assert samples.shape == (4000, 3)
        np.testing.assert_allclose((1 - 2 * samples).mean(axis=0), z_expvals, atol=4 * ATOL_APPROX_COMPARISON)

    def test_gradients_of_a_qnode_with_a_changing_register(self):
        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True), interface="torch")
        def circuit(angles):
            self.circuit_body(angles)
            return qml.expval(qml.Z(0) @ qml.Z(2))

        angles = torch.tensor(self.ANGLES, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            circuit, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, nondet_tol=GRADCHECK_NONDET_TOL
        )

    @pytest.mark.parametrize("contraction_strategy", [None, "neighbours", "horizontal", "vertical", "forward"])
    def test_gates_given_before_a_register_operation_are_applied_before_it(self, contraction_strategy):
        device = mc.NonInteractingFermionicDevice(
            wires=3, fswap_routing=True, contraction_strategy=contraction_strategy
        )
        operations = [
            CompRxRx(self.ANGLES[0], wires=[1, 2]),
            CompRyRy(self.ANGLES[1], wires=[1, 2]),
            TraceOut(wires=1),
            CompRxRx(self.ANGLES[2], wires=[0, 1]),
        ]
        device.apply(operations)
        reference = mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True, contraction_strategy=None)
        reference.apply(operations[:2])
        reference.trace_out(1)
        reference.apply(operations[3:])
        np.testing.assert_allclose(
            qml.math.toarray(device.covariance_matrix),
            qml.math.toarray(reference.covariance_matrix),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_device_without_wires_takes_its_first_register_from_the_operations(self):
        device = mc.NonInteractingFermionicDevice(fswap_routing=True)
        device.apply(
            [
                CompRxRx(self.ANGLES[0], wires=[0, 1]),
                InsertWires(2, after=1),
                fSWAP(wires=[3, 4]),
                CompRyRy(self.ANGLES[1], wires=[4, 5]),
            ]
        )
        # the labels 4 and 5 are the wires 2 and 3 of the first register
        assert device._initial_wires.tolist() == [0, 1, 2, 3]
        assert device.wires.tolist() == [0, 1, 2, 3, 4, 5]
        device.reset()
        assert device.wires.tolist() == [0, 1, 2, 3]

    @pytest.mark.parametrize("fswap_routing", [False, True])
    def test_trace_out_then_insert_between_two_blocks(self, fswap_routing):
        r"""
        Circuit of issue 311: two blocks of six wires, of which the last two wires are kept, two fresh
        wires inserted after the first kept block, and a gate on that block and the fresh wires.

        The two references are PennyLane circuits on ``default.qubit``, on a fixed register of fourteen
        qubits: the two fresh qubits are at the positions 6 and 7 from the start, and the second block is
        on the qubits 8 to 13. In the first one nothing is removed: the qubits that are traced out are
        left alone and the probabilities are read on the others. In the second one, the qubits 8 to 11
        are moved behind the qubits 12 and 13 with fSWAP gates, written as SWAP and CZ gates, which is
        the circuit that the fSWAP routing stands for.

        The two blocks are not correlated and the last gate stays on one side of the removed wires, so
        the result is the same with and without fSWAP routing.
        """
        first_matrix, second_matrix, last_matrix = self.random_sptm_matrices((6, 6, 4))
        device = mc.NonInteractingFermionicDevice(wires=12, fswap_routing=fswap_routing)
        probabilities = device.execute_generator(
            [
                SingleParticleTransitionMatrixOperation(first_matrix, wires=[0, 1, 2, 3, 4, 5]),
                SingleParticleTransitionMatrixOperation(second_matrix, wires=[6, 7, 8, 9, 10, 11]),
                TraceOut(wires=[0, 1, 2, 3, 6, 7, 8, 9]),
                InsertWires(2, after=1),
                SingleParticleTransitionMatrixOperation(last_matrix, wires=[0, 1, 2, 3]),
            ],
            output_type="probs",
        )
        assert device.wires.tolist() == [0, 1, 2, 3, 4, 5]
        assert device.barriers == (() if fswap_routing else (4,))
        assert qml.math.shape(device.covariance_matrix) == (12, 12)

        first_gate = SingleParticleTransitionMatrixOperation(first_matrix, wires=range(6)).to_qubit_unitary()
        second_gate = SingleParticleTransitionMatrixOperation(second_matrix, wires=range(8, 14)).to_qubit_unitary()
        last_gate = SingleParticleTransitionMatrixOperation(last_matrix, wires=[4, 5, 6, 7]).to_qubit_unitary()
        untouched_probabilities = self.pennylane_probabilities(
            14, [first_gate, second_gate, last_gate], wires=[4, 5, 6, 7, 12, 13]
        )
        routed_probabilities = self.pennylane_probabilities(
            14,
            [first_gate, second_gate, *self.swap_and_cz_gates(moved_wires=(11, 10, 9, 8), n_steps=2), last_gate],
            wires=[4, 5, 6, 7, 8, 9],
        )
        for reference in (untouched_probabilities, routed_probabilities):
            np.testing.assert_allclose(
                qml.math.toarray(probabilities), reference, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )

    def test_gate_across_the_removed_wires_needs_fswap_routing(self):
        r"""
        Same two blocks, followed by a gate on the last wire of the first block and the first kept wire
        of the second block, which have four removed wires between them.

        Without fSWAP routing the gate is refused. With it, the result is the one of the PennyLane
        circuit on twelve qubits in which the qubits 6 to 9 are moved behind the qubits 10 and 11 with
        fSWAP gates, written as SWAP and CZ gates.
        """
        first_matrix, second_matrix, across_matrix = self.random_sptm_matrices((6, 6, 2))
        operations = [
            SingleParticleTransitionMatrixOperation(first_matrix, wires=[0, 1, 2, 3, 4, 5]),
            SingleParticleTransitionMatrixOperation(second_matrix, wires=[6, 7, 8, 9, 10, 11]),
            TraceOut(wires=[0, 1, 2, 3, 6, 7, 8, 9]),
            SingleParticleTransitionMatrixOperation(across_matrix, wires=[1, 2]),
        ]
        with pytest.raises(DeviceError, match="both sides of the gate barrier"):
            mc.NonInteractingFermionicDevice(wires=12).execute_generator(operations, output_type="probs")
        probabilities = mc.NonInteractingFermionicDevice(wires=12, fswap_routing=True).execute_generator(
            operations, output_type="probs"
        )

        first_gate = SingleParticleTransitionMatrixOperation(first_matrix, wires=range(6)).to_qubit_unitary()
        second_gate = SingleParticleTransitionMatrixOperation(second_matrix, wires=range(6, 12)).to_qubit_unitary()
        across_gate = SingleParticleTransitionMatrixOperation(across_matrix, wires=[0, 1]).to_qubit_unitary()
        routed_probabilities = self.pennylane_probabilities(
            12,
            [
                first_gate,
                second_gate,
                *self.swap_and_cz_gates(moved_wires=(9, 8, 7, 6), n_steps=2),
                qml.QubitUnitary(across_gate.matrix(), wires=[5, 6]),
            ],
            wires=[4, 5, 6, 7],
        )
        np.testing.assert_allclose(
            qml.math.toarray(probabilities),
            routed_probabilities,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_refused_operations_do_not_leave_their_wires_on_a_device_without_wires(self):
        device = mc.NonInteractingFermionicDevice()
        device.apply([CompRxRx(self.ANGLES[0], wires=[0, 1])])
        with pytest.raises(ValueError, match="at least two wires are required"):
            device.apply([CompRxRx(self.ANGLES[0], wires=[1, 2]), TraceOut(wires=[0, 1])])
        assert device.wires.tolist() == [0, 1]
        assert device._initial_wires.tolist() == [0, 1]

    def test_device_without_wires_completes_its_first_register(self):
        @qml.qnode(mc.NonInteractingFermionicDevice(fswap_routing=True))
        def circuit():
            CompRxRx(self.ANGLES[0], wires=[1, 2])
            TraceOut(wires=0)
            return qml.expval(qml.Z(0)), qml.expval(qml.Z(1))

        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3))
        def reference():
            CompRxRx(self.ANGLES[0], wires=[1, 2])
            return qml.expval(qml.Z(1)), qml.expval(qml.Z(2))

        np.testing.assert_allclose(
            np.asarray(circuit(), dtype=float),
            np.asarray(reference(), dtype=float),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_precision_of_the_device_is_kept_after_a_register_operation(self):
        device = mc.NonInteractingFermionicDevice(wires=3, r_dtype=torch.float32, c_dtype=torch.complex64)

        @qml.qnode(device)
        def circuit():
            mc.operations.state_preparation.ProductState(
                torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.complex64)
                / np.sqrt(np.array([2, 1, 1]))[:, None],
                wires=range(3),
            )
            CompRxRx(torch.tensor(self.ANGLES[0], dtype=torch.float32), wires=[1, 2])
            InsertWires(after=2)
            FermionicReset(wires=1)
            return qml.probs()

        assert circuit().dtype == torch.float32
        assert device.state_prep_op.covariance_matrix.dtype == torch.float32
        assert device.state_prep_op.displacement_vector.dtype == torch.float32

    def test_results_of_the_previous_state_are_dropped_by_a_register_operation(self):
        device = mc.NonInteractingFermionicDevice(wires=3, shots=10)
        device.apply([CompRxRx(self.ANGLES[0], wires=[0, 1])])
        device._samples = device.generate_samples()
        assert device.samples is not None
        device.freset(0)
        assert device.samples is None

    def test_unknown_register_operation_is_refused(self):
        class OtherRegisterOperation(mc.operations.RegisterOperation):
            def relabel_before(self, label):
                return label

        device = mc.NonInteractingFermionicDevice(wires=3)
        with pytest.raises(DeviceError, match="is not supported"):
            device.apply([OtherRegisterOperation(wires=[0])])

    def test_register_operations_need_a_gaussian_initial_state(self):
        device = mc.NonInteractingFermionicDevice(wires=3)
        device._state_prep_op = qml.StatePrep(np.eye(8)[0], wires=range(3))
        with pytest.raises(DeviceError, match="product state or a Gaussian state"):
            device.freset(0)
