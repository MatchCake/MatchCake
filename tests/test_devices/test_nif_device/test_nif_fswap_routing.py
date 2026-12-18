import copy
import pickle
import warnings

import numpy as np
import pennylane as qml
import pytest
import torch

import matchcake as mc
from matchcake.operations import CompRxRx, CompRyRy, TraceOut
from matchcake.operations.single_particle_transition_matrices import SingleParticleTransitionMatrixOperation
from matchcake.operations.state_preparation import ProductState

from ...configs import ATOL_MATRIX_COMPARISON, GRADCHECK_ATOL, GRADCHECK_EPS, RTOL_MATRIX_COMPARISON, TEST_SEED
from .register_oracle import DenseRegisterOracle


class TestNonInteractingFermionicDeviceFswapRouting:
    r"""
    The ``fswap_routing`` flag of ``nif.qubit`` on the reduced states.
    """

    N_WIRES = 5

    @classmethod
    def prepare(cls, is_displaced: bool, fswap_routing: bool = False):
        """Run a circuit on a device.

        :param is_displaced: Whether the initial product state has superposed qubits.
        :type is_displaced: bool
        :param fswap_routing: The flag given to the device.
        :type fswap_routing: bool
        :return: The device.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(cls.N_WIRES, is_displaced, TEST_SEED)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(cls.N_WIRES), TEST_SEED + 1)
        device = mc.NonInteractingFermionicDevice(wires=cls.N_WIRES, fswap_routing=fswap_routing)
        device.apply([ProductState(amplitudes, wires=range(cls.N_WIRES)), *operations])
        return device

    @classmethod
    def prepare_with_oracle(cls, is_displaced: bool, fswap_routing: bool = False):
        """Run a circuit on a device and on the dense reference.

        :param is_displaced: Whether the initial product state has superposed qubits.
        :type is_displaced: bool
        :param fswap_routing: The flag given to the device.
        :type fswap_routing: bool
        :return: The device and the dense reference.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(cls.N_WIRES, is_displaced, TEST_SEED)
        operations = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(cls.N_WIRES), TEST_SEED + 1)
        device = cls.prepare(is_displaced, fswap_routing=fswap_routing)
        oracle = DenseRegisterOracle(amplitudes)
        oracle.apply(operations)
        return device, oracle

    def test_flag_is_off_by_default_and_kept_by_copies(self):
        assert mc.NonInteractingFermionicDevice(wires=2).fswap_routing is False
        device = mc.NonInteractingFermionicDevice(wires=2, fswap_routing=True)
        assert device.fswap_routing is True
        assert copy.copy(device).fswap_routing is True
        assert pickle.loads(pickle.dumps(device)).fswap_routing is True

    def test_device_saved_before_the_flag_existed_has_it_off(self):
        device = mc.NonInteractingFermionicDevice(wires=3)
        state = dict(device.__dict__)
        del state["fswap_routing"]
        del state["_initial_wires"]
        restored = mc.NonInteractingFermionicDevice.__new__(mc.NonInteractingFermionicDevice)
        restored.__setstate__(state)
        assert restored.fswap_routing is False
        assert restored._initial_wires == device.wires

    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_flag_of_the_device_is_the_default_of_the_reduced_states(self, is_displaced):
        device = self.prepare(is_displaced, fswap_routing=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert device.reduced_state([0, 2, 4]).barriers == ()
            assert device.partial_trace([1, 3]).barriers == ()
            covariance = device.reduced_covariance_matrix([0, 2, 4])
        np.testing.assert_allclose(
            qml.math.toarray(covariance),
            qml.math.toarray(device.reduced_state([0, 2, 4]).covariance_matrix),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        assert device.reduced_state([0, 2, 4], fswap_routing=False).barriers == (1, 2)
        with pytest.raises(ValueError, match="fswap_routing=True"):
            device.reduced_covariance_matrix([0, 2, 4], fswap_routing=False)

    def test_flag_of_the_device_is_the_default_of_the_measurements(self):
        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[0, 1])
            mc.operations.CompRxRx([0.2, 0.5], wires=[1, 2])
            return mc.reduced_state(wires=[0, 2]), mc.covariance_matrix(wires=[0, 2])

        reduced_state, covariance = circuit()
        assert reduced_state.barriers == ()
        np.testing.assert_allclose(
            qml.math.toarray(covariance),
            qml.math.toarray(reduced_state.covariance_matrix),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_displacement_vector_is_kept_with_fswap_routing(self):
        device = self.prepare(True)
        routed = device.reduced_state([2, 3], fswap_routing=True)
        assert routed.barriers == ()
        assert routed.is_displaced()
        assert not routed.odd_part_dropped
        protected = device.reduced_state([2, 3])
        assert protected.barriers == (0,)
        assert not protected.is_displaced()

    def test_barriers_of_the_current_state_are_kept_with_fswap_routing(self):
        first_device = self.prepare(False)
        device = mc.NonInteractingFermionicDevice(wires=4, fswap_routing=True)
        device.apply([first_device.reduced_state([0, 1, 3, 4], fswap_routing=False)])
        assert device.barriers == (2,)
        assert device.reduced_state([0, 2, 3]).barriers == (1,)
        assert device.reduced_state([0, 1]).barriers == ()
        assert device.reduced_state([2, 3]).barriers == ()
        with pytest.raises(ValueError, match="must be listed in the device wire order"):
            device.reduced_state([3, 0])
        with pytest.warns(UserWarning, match="without gate barriers"):
            device.reduced_covariance_matrix([1, 2])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            device.reduced_covariance_matrix([0, 1])

    def test_wires_in_another_order_with_fswap_routing(self):
        device = self.prepare(False)
        routed = device.reduced_state([3, 0], fswap_routing=True)
        assert routed.barriers == ()
        np.testing.assert_allclose(
            qml.math.toarray(routed.covariance_matrix),
            qml.math.toarray(device.reduced_covariance_matrix([3, 0], fswap_routing=True)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_flags_of_the_measurements_are_keyword_only(self):
        with pytest.raises(TypeError):
            mc.covariance_matrix([0, 2], True)
        with pytest.raises(TypeError):
            mc.measurements.CovarianceMatrixMP([0, 2], True)
        with pytest.raises(TypeError):
            mc.measurements.ReducedStateMP([0, 2], None, True)

    def test_former_gate_barrier_keyword_is_refused(self):
        device = self.prepare(False)
        with pytest.raises(TypeError):
            device.reduced_state([0, 1], gate_barrier=False)
        with pytest.raises(TypeError):
            mc.reduced_state(wires=[0, 1], gate_barrier=False)
        with pytest.raises(TypeError):
            mc.covariance_matrix(wires=[0, 1], gate_barrier=False)

    def test_state_preparation_on_part_of_the_wires_without_the_flag_leaves_a_barrier(self):
        """
        Without fSWAP routing, a state preparation on part of the wires still leaves its gate barrier.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device = self.prepare(False, fswap_routing=False)
        device.apply([ProductState(np.array([[1.0, 0.0]]), wires=[2])])
        assert device.barriers == (3,)

    @pytest.mark.parametrize("prepared_wires", [[0, 1], [2], [1, 2, 3], [3, 4]])
    @pytest.mark.parametrize(
        "is_displaced, is_prepared_state_displaced",
        [(False, False), (False, True), (True, False), (True, True)],
    )
    def test_state_preparation_on_part_of_the_wires_is_the_circuit_with_the_fswap_gates(
        self, is_displaced, is_prepared_state_displaced, prepared_wires
    ):
        """
        A state preparation on part of the wires of a device with fSWAP routing leaves no gate barrier and
        gives the results of the qubit circuit with the fSWAP gates written out.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device, oracle = self.prepare_with_oracle(is_displaced, fswap_routing=True)
        amplitudes = DenseRegisterOracle.random_amplitudes(
            len(prepared_wires), is_prepared_state_displaced, TEST_SEED + 2
        )
        device.apply([ProductState(amplitudes, wires=prepared_wires)])
        oracle.prepare(prepared_wires, amplitudes, to_front=True)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_barrier_of_the_current_state_stops_the_routing_of_a_displaced_state(self, is_displaced):
        """
        With fSWAP routing, a displaced state prepared on the right of a gate barrier that the current
        state already has cannot be moved to the front: it gets a barrier and its
        displacement is dropped, also when the other wires have a displacement vector.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device, oracle = self.prepare_with_oracle(is_displaced, fswap_routing=True)
        device.trace_out([1], fswap_routing=False)
        oracle.trace_out(1, fswap_routing=False)
        amplitudes = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 2)
        device.apply([ProductState(amplitudes, wires=[2, 3])])
        oracle.prepare([2, 3], amplitudes, to_front=False)
        assert 2 in device.barriers
        assert device.state_prep_op.odd_part_dropped
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    def test_barrier_moves_past_the_wires_that_a_displaced_state_replaces(self):
        """
        With fSWAP routing, the wires just after a gate barrier are moved out before they are prepared
        again, so the barrier moves before the next kept wire and the displaced prepared state is moved to
        the front of the register without crossing it.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device, oracle = self.prepare_with_oracle(False, fswap_routing=True)
        device.trace_out([1], fswap_routing=False)
        oracle.trace_out(1, fswap_routing=False)
        assert device.barriers == (1,)
        amplitudes = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 2)
        device.apply([ProductState(amplitudes, wires=[1, 2])])
        oracle.prepare([1, 2], amplitudes, to_front=True)
        assert device.barriers == (3,)
        assert device.state_prep_op.is_displaced()
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    def test_displaced_state_on_the_front_of_a_state_whose_displacement_was_dropped(self):
        """
        With fSWAP routing, a displaced state prepared at the front of the register keeps its displacement
        vector when the other wires lost theirs to a gate barrier: the barrier refuses the words that would
        need both.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device, oracle = self.prepare_with_oracle(True, fswap_routing=True)
        device.trace_out([0], fswap_routing=False)
        oracle.trace_out(0, fswap_routing=False)
        assert device.state_prep_op.odd_part_dropped and not device.state_prep_op.is_displaced()
        amplitudes = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 2)
        device.apply([ProductState(amplitudes, wires=[0, 1])])
        oracle.prepare([0, 1], amplitudes, to_front=True)
        assert device.state_prep_op.is_displaced()
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    def test_barriers_of_a_prepared_state_end_with_its_wires(self):
        """
        With fSWAP routing, the gate barriers of a state prepared on part of the wires only hold inside its
        wires, so a barrier is put before the first wire that follows them.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        block_gates = [
            CompRxRx([0.7, 0.4], wires=[0, 1]),
            CompRyRy([0.5, 0.9], wires=[1, 2]),
            CompRxRx([0.3, 1.1], wires=[0, 1]),
        ]
        block_device = mc.NonInteractingFermionicDevice(wires=3)
        block_device.apply([ProductState.from_basis_state([0, 0, 0], wires=[0, 1, 2]), *block_gates])
        block_state = block_device.reduced_state([0, 2], reduced_wires=[1, 2], fswap_routing=False)
        assert block_state.barriers == (1,)
        block_oracle = DenseRegisterOracle(np.eye(2, dtype=complex)[[0, 0, 0]])
        block_oracle.apply(block_gates)
        # qubits 0 and 2 of the block circuit are the prepared wires and qubit 1 purifies them
        block_vector = block_oracle.state.reshape([2, 2, 2]).transpose(0, 2, 1).reshape(-1)
        device, oracle = self.prepare_with_oracle(False, fswap_routing=True)
        device.apply([block_state])
        oracle.prepare_vector([1, 2], block_vector, to_front=False, n_ancillas=1)
        assert device.barriers == (2, 3)
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    @pytest.mark.parametrize("is_prepared_state_displaced", [False, True])
    def test_gate_across_the_prepared_wires_is_accepted_with_the_flag(self, is_prepared_state_displaced):
        """
        A gate across wires prepared on a device with fSWAP routing is not refused by a gate barrier.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device = self.prepare(False, fswap_routing=True)
        amplitudes = DenseRegisterOracle.random_amplitudes(2, is_prepared_state_displaced, TEST_SEED + 2)
        device.apply([ProductState(amplitudes, wires=[2, 3])])
        all_wires = list(range(self.N_WIRES))
        sptm_matrix = SingleParticleTransitionMatrixOperation.random_params(wires=all_wires, seed=TEST_SEED + 3)
        device.apply_generator([SingleParticleTransitionMatrixOperation(sptm_matrix, wires=all_wires)])
        assert device.barriers == ()

    @pytest.mark.parametrize("is_prepared_state_displaced", [False, True])
    def test_circuits_of_the_issue_leave_no_barrier(self, is_prepared_state_displaced):
        """
        The circuits of the issue leave no gate barrier on a device with fSWAP routing.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device = mc.NIFDevice(fswap_routing=True)
        first_wires = [0, 1, 2, 3, 4, 5]
        second_wires = [2, 3, 4, 5, 6, 7]
        first_sptm = SingleParticleTransitionMatrixOperation.random_params(wires=first_wires, seed=TEST_SEED)
        second_sptm = SingleParticleTransitionMatrixOperation.random_params(wires=second_wires, seed=TEST_SEED + 1)
        second_amplitudes = DenseRegisterOracle.random_amplitudes(6, is_prepared_state_displaced, TEST_SEED + 2)
        device.execute_generator(
            [
                ProductState.from_basis_state([0, 0, 0, 0, 0, 0], wires=first_wires),
                SingleParticleTransitionMatrixOperation(first_sptm, wires=first_wires),
                TraceOut([0, 1, 2, 3]),
            ]
        )
        assert device.barriers == ()
        device.execute_generator(
            [
                ProductState(second_amplitudes, wires=second_wires),
                SingleParticleTransitionMatrixOperation(second_sptm, wires=second_wires),
                TraceOut([2, 3, 4, 5]),
            ]
        )
        assert device.wires.tolist() == [0, 1, 2, 3]
        assert device.barriers == ()

    @pytest.mark.parametrize(
        "is_first_state_displaced, is_second_state_displaced",
        [(False, False), (False, True), (True, False), (True, True)],
    )
    def test_successive_product_states_and_trace_outs_of_the_issue(
        self, is_first_state_displaced, is_second_state_displaced
    ):
        """
        The circuits of the issue with product states that may have superposed qubits, compared on every
        Pauli word with the qubit circuit where the fSWAP gates are written out.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        n_wires = 6
        first_amplitudes = DenseRegisterOracle.random_amplitudes(n_wires, is_first_state_displaced, TEST_SEED)
        second_amplitudes = DenseRegisterOracle.random_amplitudes(n_wires, is_second_state_displaced, TEST_SEED + 1)
        first_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(n_wires), TEST_SEED + 2)
        second_pairs = [[wire + 2 for wire in pair] for pair in DenseRegisterOracle.neighbours(n_wires)]
        second_gates = DenseRegisterOracle.random_gates(second_pairs, TEST_SEED + 3)
        device = mc.NIFDevice(fswap_routing=True)
        device.execute_generator(
            [ProductState(first_amplitudes, wires=range(n_wires)), *first_gates, TraceOut([0, 1, 2, 3])]
        )
        device.execute_generator(
            [ProductState(second_amplitudes, wires=range(2, 2 + n_wires)), *second_gates, TraceOut([2, 3, 4, 5])]
        )
        oracle = DenseRegisterOracle(first_amplitudes)
        oracle.apply(first_gates)
        for _ in range(4):
            oracle.trace_out(0, fswap_routing=True)
        for position in range(2, 2 + n_wires):
            oracle.insert_zero(position)
        second_positions = list(range(2, 2 + n_wires))
        oracle.prepare(second_positions, second_amplitudes, to_front=True)
        oracle.apply(second_gates)
        for _ in range(4):
            oracle.trace_out(2, fswap_routing=True)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**4 - 1, 0)

    @pytest.mark.parametrize("is_displaced", [False, True])
    def test_gradients_of_a_parametrized_product_state_on_part_of_the_wires(self, is_displaced):
        """
        The gradients of the expectation values with respect to the angles of a parametrized product state
        prepared on part of the wires of a device with fSWAP routing match the finite differences of the
        qubit circuit where the fSWAP gates are written out.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        prepared_wires = [2, 3]
        words = ["XIXII", "YIIXI", "IXYZI", "ZZXYX", "IIXXI"]
        angles = np.random.default_rng(TEST_SEED + 4).uniform(0.2, 2.9, size=(2, 2))

        def amplitudes_of(thetas, phis, backend):
            return backend.stack(
                [backend.cos(thetas / 2) + 0j * thetas, backend.sin(thetas / 2) * backend.exp(1j * phis)], -1
            )

        def oracle_values(values):
            _, oracle = self.prepare_with_oracle(is_displaced, fswap_routing=True)
            oracle.prepare(prepared_wires, amplitudes_of(values[:, 0], values[:, 1], np), to_front=True)
            return np.array([oracle.expval(word) for word in words])

        parameters = torch.tensor(angles, dtype=torch.float64, requires_grad=True)
        jacobian = []
        for word in words:
            device = self.prepare(is_displaced, fswap_routing=True)
            amplitudes = amplitudes_of(parameters[:, 0], parameters[:, 1], torch)
            device.apply([ProductState(amplitudes, wires=prepared_wires)])
            value = device.exact_expval(DenseRegisterOracle.observable_of(word))
            jacobian.append(torch.autograd.grad(torch.real(torch.as_tensor(value)), parameters)[0].numpy().ravel())
        expected = []
        for index in range(angles.size):
            shift = np.zeros(angles.size)
            shift[index] = GRADCHECK_EPS
            plus = oracle_values(angles + shift.reshape(angles.shape))
            minus = oracle_values(angles - shift.reshape(angles.shape))
            expected.append((plus - minus) / (2 * GRADCHECK_EPS))
        np.testing.assert_allclose(np.array(jacobian), np.array(expected).T, atol=GRADCHECK_ATOL)

    @pytest.mark.parametrize("measurement", [qml.vn_entropy, qml.purity, qml.density_matrix])
    def test_qubit_measurements_do_not_follow_the_flag(self, measurement):
        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[0, 1])
            mc.operations.CompRxRx([0.2, 0.5], wires=[1, 2])
            return measurement(wires=[0, 2])

        with pytest.raises(ValueError, match="fswap_routing=True"):
            circuit()
