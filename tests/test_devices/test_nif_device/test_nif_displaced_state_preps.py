import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import CompRxRx, FermionicReset, TraceOut
from matchcake.operations.state_preparation import ProductState

from ...configs import (
    ATOL_APPROX_COMPARISON,
    ATOL_MATRIX_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    RTOL_MATRIX_COMPARISON,
    TEST_SEED,
    set_seed,
)
from .register_oracle import DenseRegisterOracle


class TestNonInteractingFermionicDeviceDisplacedStatePreps:
    r"""
    Displaced states prepared on part of the wires of a ``nif.qubit`` device with fSWAP routing, while the
    other wires are displaced as well.

    From https://github.com/MatchCake/MatchCake/issues/315.
    """

    N_WIRES = 4

    @staticmethod
    def amplitudes_of(angles):
        """Amplitudes of the product state of qubits with the given Bloch angles.

        :param angles: Polar and azimuthal angles, a torch tensor of shape ``(n, 2)``.
        :return: The amplitudes, a torch tensor of shape ``(n, 2)``.
        """
        thetas, phis = angles[:, 0], angles[:, 1]
        return torch.stack([torch.cos(thetas / 2) + 0j, torch.sin(thetas / 2) * torch.exp(1j * phis)], dim=-1)

    @staticmethod
    def new_device(wires, **kwargs):
        """Build a device with fSWAP routing.

        :param wires: Number of wires.
        :param kwargs: Other arguments of the device.
        :return: The device.
        """
        return mc.NonInteractingFermionicDevice(wires=wires, fswap_routing=True, **kwargs)

    @classmethod
    def both_displaced(cls, prepared_wires, **kwargs):
        """Prepare a displaced state on part of an entangled and displaced state.

        :param prepared_wires: Wires of the second state preparation.
        :param kwargs: Arguments of the device.
        :return: The device and the dense reference.
        """
        first = DenseRegisterOracle.random_amplitudes(cls.N_WIRES, True, TEST_SEED)
        second = DenseRegisterOracle.random_amplitudes(len(prepared_wires), True, TEST_SEED + 1)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(cls.N_WIRES), TEST_SEED + 2)
        device, oracle = cls.new_device(cls.N_WIRES, **kwargs), DenseRegisterOracle(first)
        device.apply([ProductState(first, wires=range(cls.N_WIRES)), *gates])
        device.apply([ProductState(second, wires=prepared_wires)])
        oracle.apply(gates)
        oracle.prepare(prepared_wires, second, to_front=True)
        return device, oracle

    @pytest.mark.parametrize("prepared_wires", [[0, 2], [1, 3], [0, 3], [0, 1, 3]])
    def test_wires_that_do_not_follow_each_other(self, prepared_wires):
        """
        With fSWAP routing, the prepared wires do not have to follow each other.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device, oracle = self.both_displaced(prepared_wires)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("has_unrouted_trace_out", [False, True])
    def test_chain_of_displaced_states_gates_and_trace_outs(self, has_unrouted_trace_out):
        """
        Three displaced product states chained with gates across all the wires, trace-outs and a reset are
        still exact with a single displacement vector.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        n_wires = 5
        gates = [
            DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(n_wires), TEST_SEED + seed, depth=1)
            for seed in range(3)
        ]
        first = DenseRegisterOracle.random_amplitudes(n_wires, True, TEST_SEED)
        second = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 1)
        third = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 2)
        device, oracle = self.new_device(n_wires), DenseRegisterOracle(first)
        device.apply([ProductState(first, wires=range(n_wires)), *gates[0]])
        device.apply([ProductState(second, wires=[3, 4]), *gates[1], FermionicReset([1])])
        device.apply([ProductState(third, wires=[2, 3]), *gates[2], TraceOut([1], fswap_routing=True)])
        oracle.apply(gates[0])
        oracle.prepare([3, 4], second, to_front=True)
        oracle.apply(gates[1])
        oracle.reset(1, fswap_routing=True)
        oracle.prepare([2, 3], third, to_front=True)
        oracle.apply(gates[2])
        oracle.trace_out(1, fswap_routing=True)
        assert device.barriers == ()
        assert oracle.compare(device) == (4 ** (n_wires - 1) - 1, 0)
        if has_unrouted_trace_out:
            # a trace-out without routing only adds its own barrier to the exact state
            device.trace_out([1], fswap_routing=False)
            oracle.trace_out(1, fswap_routing=False)
            n_exact, n_refused = oracle.compare(device)
            assert n_exact > 0 and n_refused > 0

    @pytest.mark.parametrize("has_identity_gate", [False, True])
    @pytest.mark.parametrize("first_wires, second_wires", [([0, 1], [2, 3]), ([2, 3], [0, 1]), ([0, 1, 2, 3], [1, 3])])
    @pytest.mark.parametrize("is_first_displaced", [False, True])
    def test_successive_product_states_do_not_depend_on_an_identity_gate(
        self, is_first_displaced, first_wires, second_wires, has_identity_gate
    ):
        """
        With fSWAP routing, successive product states give the circuit with the fSWAP gates, whether or not
        a gate was applied in between.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        first = DenseRegisterOracle.random_amplitudes(len(first_wires), is_first_displaced, TEST_SEED)
        second = DenseRegisterOracle.random_amplitudes(len(second_wires), True, TEST_SEED + 1)
        all_first = np.eye(2, dtype=complex)[[0] * self.N_WIRES]
        all_first[first_wires] = first
        device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(all_first)
        gates = [CompRxRx([0.0, 0.0], wires=[0, 1])] if has_identity_gate else []
        device.apply([ProductState(first, wires=first_wires), *gates])
        device.apply([ProductState(second, wires=second_wires)])
        oracle.prepare(second_wires, second, to_front=True)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("first_wires, second_wires", [([0, 1], [2, 3]), ([0, 2], [1, 3]), ([1, 2], [0])])
    def test_successive_basis_states_are_the_product_of_the_qubits(self, first_wires, second_wires):
        """
        The fSWAP gates only give a phase to computational-basis states, which are then combined as without
        fSWAP routing.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        device = self.new_device(self.N_WIRES)
        device.apply([qml.BasisState(np.ones(len(first_wires), dtype=int), wires=first_wires)])
        device.apply([qml.BasisState(np.ones(len(second_wires), dtype=int), wires=second_wires)])
        bits = [int(wire in first_wires + second_wires) for wire in range(self.N_WIRES)]
        assert isinstance(device.state_prep_op, ProductState)
        np.testing.assert_array_equal(device.state_prep_op.basis_state_bits(), bits)

    def test_successive_product_states_without_routing_are_the_product_of_the_qubits(self):
        """
        Without fSWAP routing, successive product states without gates are still the product of the qubits.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        device = mc.NonInteractingFermionicDevice(wires=self.N_WIRES)
        device.apply([ProductState(amplitudes[:2], wires=[0, 1])])
        device.apply([ProductState(amplitudes[2:], wires=[2, 3])])
        assert DenseRegisterOracle(amplitudes).compare(device) == (4**self.N_WIRES - 1, 0)

    def test_mixed_displaced_state_is_only_refused_next_to_a_displaced_state(self):
        """
        The product of two displaced states is Gaussian only when the prepared one is pure, so a mixed one is
        refused, unless the other wires have no displacement vector.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        block_amplitudes = DenseRegisterOracle.random_amplitudes(3, True, TEST_SEED + 1)
        block_gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(3), TEST_SEED + 2)
        block_device, block_oracle = self.new_device(3), DenseRegisterOracle(block_amplitudes)
        block_device.apply([ProductState(block_amplitudes, wires=range(3)), *block_gates])
        block_oracle.apply(block_gates)
        mixed_state = block_device.reduced_state([0, 1], reduced_wires=[1, 2])
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 3)
        for is_displaced in (False, True):
            amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, is_displaced, TEST_SEED)
            device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(amplitudes)
            device.apply([ProductState(amplitudes, wires=range(self.N_WIRES)), *gates])
            if is_displaced:
                with pytest.raises(DeviceError, match="mixed state with a nonzero displacement"):
                    device.apply([mixed_state])
                continue
            device.apply([mixed_state])
            oracle.apply(gates)
            oracle.prepare_vector([1, 2], block_oracle.state, to_front=True, n_ancillas=1)
            assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    def test_pure_gaussian_state_is_accepted_next_to_a_displaced_state(self):
        """
        A displaced state that is not a product state is exact as well, as long as it is pure.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        block_amplitudes = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 1)
        block_gates = DenseRegisterOracle.random_gates([[0, 1]], TEST_SEED + 2)
        block_device, block_oracle = self.new_device(2), DenseRegisterOracle(block_amplitudes)
        block_device.apply([ProductState(block_amplitudes, wires=range(2)), *block_gates])
        block_oracle.apply(block_gates)
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 3)
        device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(amplitudes)
        device.apply([ProductState(amplitudes, wires=range(self.N_WIRES)), *gates])
        device.apply([block_device.reduced_state([0, 1], reduced_wires=[2, 3])])
        oracle.apply(gates)
        oracle.prepare_vector([2, 3], block_oracle.state, to_front=True)
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    def test_displaced_state_before_a_barrier_of_a_displaced_state(self):
        """
        The displaced states are also combined when the other wires have a gate barrier after the prepared
        ones, which still refuses the words that it makes inexact.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        n_wires = 5
        amplitudes = DenseRegisterOracle.random_amplitudes(n_wires, True, TEST_SEED)
        prepared = DenseRegisterOracle.random_amplitudes(1, True, TEST_SEED + 1)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(n_wires), TEST_SEED + 2)
        device, oracle = self.new_device(n_wires), DenseRegisterOracle(amplitudes)
        device.apply([ProductState(amplitudes, wires=range(n_wires)), *gates])
        device.trace_out([2], fswap_routing=False)
        device.apply([ProductState(prepared, wires=[0])])
        oracle.apply(gates)
        oracle.trace_out(2, fswap_routing=False)
        # the discarded wire is moved before the barrier, where an fSWAP gate is exact
        oracle.apply([mc.operations.fSWAP(wires=[0, 1])])
        del oracle.register[1]
        oracle.state = np.kron(oracle.state, prepared[0])
        oracle.register.insert(0, n_wires)
        assert device.barriers == (2,)
        assert device.state_prep_op.is_displaced()
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    @pytest.mark.parametrize("prepared_wires", [[0], [1], [2], [0, 1], [1, 2]])
    def test_displaced_state_after_a_barrier_before_the_first_wire(self, prepared_wires):
        """
        When a gate barrier before the first wire stops the routing to the front, the words that need the
        dropped displacement vector together with a wire after the prepared ones are refused.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        amplitudes = DenseRegisterOracle.random_amplitudes(self.N_WIRES + 1, True, TEST_SEED)
        prepared = DenseRegisterOracle.random_amplitudes(len(prepared_wires), True, TEST_SEED + 1)
        device, oracle = self.new_device(self.N_WIRES + 1), DenseRegisterOracle(amplitudes)
        device.apply([ProductState(amplitudes, wires=range(self.N_WIRES + 1))])
        device.trace_out([0], fswap_routing=False)
        device.apply([ProductState(prepared, wires=prepared_wires)])
        oracle.trace_out(0, fswap_routing=False)
        oracle.prepare(prepared_wires, prepared, to_front=prepared_wires[0] == 0)
        n_exact, n_refused = oracle.compare(device)
        assert n_exact > 0 and n_refused > 0

    @pytest.mark.parametrize("has_identity_gate", [False, True])
    @pytest.mark.parametrize("magnitude", [1e-3, 1e-5])
    def test_small_displacement_of_the_other_wires_is_kept(self, magnitude, has_identity_gate):
        """
        Wires that are only close to the zero state keep their displacement vector, which is of the first
        order in their amplitudes.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        first = np.array([[np.cos(magnitude), np.sin(magnitude)]] * self.N_WIRES, dtype=complex)
        second = DenseRegisterOracle.random_amplitudes(1, True, TEST_SEED + 1)
        device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(first)
        gates = [CompRxRx([0.0, 0.0], wires=[0, 1])] if has_identity_gate else []
        device.apply([ProductState(first, wires=range(self.N_WIRES)), *gates])
        device.apply([ProductState(second, wires=[0])])
        oracle.prepare([0], second, to_front=True)
        for word in ("IXII", "IIIX", "XXII"):
            np.testing.assert_allclose(
                float(device.exact_expval(DenseRegisterOracle.observable_of(word))),
                oracle.expval(word),
                rtol=RTOL_MATRIX_COMPARISON,
            )

    def test_hamiltonian_and_probabilities(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        device, oracle = self.both_displaced([1, 2])
        words, coefficients = ["XIXI", "ZIIY", "IYZX", "ZZZZ"], [0.3, -1.2, 0.7, 0.4]
        hamiltonian = qml.Hamiltonian(coefficients, [DenseRegisterOracle.observable_of(word) for word in words])
        np.testing.assert_allclose(
            float(device.exact_expval(hamiltonian)),
            sum(coefficient * oracle.expval(word) for coefficient, word in zip(coefficients, words)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )
        np.testing.assert_allclose(
            qml.math.toarray(device.analytic_probability()),
            oracle.probabilities(),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_samples_in_the_computational_basis_and_in_a_product_basis(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        set_seed(TEST_SEED)
        device, oracle = self.both_displaced([1, 2], shots=40_000)
        for letters in ("ZZZZ", "XYZX"):
            samples = device.generate_samples(bases=dict(enumerate(letters)))
            signs = 1 - 2 * np.asarray(samples)
            for mask in ([0], [2], [0, 1], [1, 2, 3], [0, 1, 2, 3]):
                word = "".join(letters[wire] if wire in mask else "I" for wire in range(self.N_WIRES))
                np.testing.assert_allclose(
                    signs[:, mask].prod(axis=-1).mean(), oracle.expval(word), atol=ATOL_APPROX_COMPARISON
                )

    @pytest.mark.parametrize("kept_wires", [[0, 1], [1, 3], [2, 3]])
    def test_reduced_states(self, kept_wires):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        device, oracle = self.both_displaced([1, 2])
        reduced_device = mc.NonInteractingFermionicDevice(wires=len(kept_wires))
        reduced_device.apply([device.reduced_state(kept_wires)])
        for position in reversed(range(self.N_WIRES)):
            if position not in kept_wires:
                oracle.trace_out(position, fswap_routing=True)
        assert oracle.compare(reduced_device) == (4 ** len(kept_wires) - 1, 0)

    @pytest.mark.parametrize("batched_side", ["first", "second", "both"])
    def test_batched_product_states(self, batched_side):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        batch_size = 3
        first, second = (
            np.stack(
                [DenseRegisterOracle.random_amplitudes(n, True, TEST_SEED + offset + b) for b in range(batch_size)]
            )
            for n, offset in ((self.N_WIRES, 0), (2, 10))
        )
        first = first[0] if batched_side == "second" else first
        second = second[0] if batched_side == "first" else second
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 2)
        device = self.new_device(self.N_WIRES)
        device.apply([ProductState(first, wires=range(self.N_WIRES)), *gates])
        device.apply([ProductState(second, wires=[2, 3])])
        for word in ("XIII", "IIXI", "YIXI", "ZXYX"):
            expected = []
            for index in range(batch_size):
                oracle = DenseRegisterOracle(first if first.ndim == 2 else first[index])
                oracle.apply(gates)
                oracle.prepare([2, 3], second if second.ndim == 2 else second[index], to_front=True)
                expected.append(oracle.expval(word))
            np.testing.assert_allclose(
                qml.math.toarray(device.exact_expval(DenseRegisterOracle.observable_of(word))),
                expected,
                atol=ATOL_MATRIX_COMPARISON,
                rtol=RTOL_MATRIX_COMPARISON,
            )

    def test_single_precision(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        first = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        second = DenseRegisterOracle.random_amplitudes(2, True, TEST_SEED + 1)
        device = self.new_device(self.N_WIRES, r_dtype=torch.float32, c_dtype=torch.complex64)
        for amplitudes, wires in ((first, range(self.N_WIRES)), (second, [2, 3])):
            state_prep = ProductState(amplitudes.astype(np.complex64), wires=wires, validate_norm=False)
            device.apply([state_prep])
        oracle = DenseRegisterOracle(first)
        oracle.prepare([2, 3], second, to_front=True)
        assert qml.math.toarray(device.covariance_matrix).dtype == np.float32
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("has_trace_out", [False, True])
    @pytest.mark.parametrize("has_gates", [False, True])
    @pytest.mark.parametrize(
        "first_thetas, second_thetas",
        [
            ([0.7, 1.1, 2.0, 0.4], [0.9, 1.8]),
            ([0.7, 1.1, 2.0, 0.4], [0.0, 0.0]),
            ([0.0, 0.0, 0.0, 0.0], [0.9, 1.8]),
            ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0]),
        ],
    )
    def test_gradients_with_respect_to_both_product_states(self, first_thetas, second_thetas, has_gates, has_trace_out):
        """
        The gradients flow through both displacement vectors, also when they vanish because the parameters of
        a product state are at zero.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        words = ["XII", "IXI", "YXI", "ZIX", "IZY"]
        suffix = "" if has_trace_out else "I"
        angles = torch.tensor([[theta, 0.3] for theta in first_thetas + second_thetas], dtype=torch.float64)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 2, depth=1)
        gates = gates if has_gates else []

        def device_values(parameters):
            amplitudes = self.amplitudes_of(parameters)
            device = self.new_device(self.N_WIRES)
            device.apply([ProductState(amplitudes[:4], wires=range(self.N_WIRES)), *gates])
            device.apply([ProductState(amplitudes[4:], wires=[1, 2]), *gates])
            if has_trace_out:
                device.trace_out([2])
            return torch.stack(
                [device.exact_expval(DenseRegisterOracle.observable_of(word + suffix)) for word in words]
            )

        def oracle_values(values):
            amplitudes = self.amplitudes_of(values).numpy()
            oracle = DenseRegisterOracle(amplitudes[:4])
            oracle.apply(gates)
            oracle.prepare([1, 2], amplitudes[4:], to_front=True)
            oracle.apply(gates)
            if has_trace_out:
                oracle.trace_out(2, fswap_routing=True)
            return np.array([oracle.expval(word + suffix) for word in words])

        jacobian = torch.autograd.functional.jacobian(device_values, angles).reshape(len(words), -1)
        expected = []
        for index in range(angles.numel()):
            shift = torch.zeros(angles.numel(), dtype=torch.float64)
            shift[index] = GRADCHECK_EPS
            shift = shift.reshape(angles.shape)
            expected.append((oracle_values(angles + shift) - oracle_values(angles - shift)) / (2 * GRADCHECK_EPS))
        np.testing.assert_allclose(jacobian.numpy(), np.array(expected).T, atol=GRADCHECK_ATOL)

    def test_gradients_of_gates_at_zero_before_a_state_preparation(self):
        """
        The derivatives of gates whose parameters are at zero are kept when the other wires are still in the
        zero state.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        second = DenseRegisterOracle.random_amplitudes(1, True, TEST_SEED + 1)

        def device_value(parameters):
            device = self.new_device(self.N_WIRES)
            device.apply([CompRxRx(parameters, wires=[0, 1])])
            device.apply([ProductState(second, wires=[3])])
            return device.exact_expval(qml.X(0) @ qml.Y(1))

        def oracle_value(values):
            oracle = DenseRegisterOracle(np.eye(2, dtype=complex)[[0] * self.N_WIRES])
            oracle.apply([CompRxRx(values, wires=[0, 1])])
            oracle.prepare([3], second, to_front=True)
            return oracle.expval("XYII")

        gradient = torch.autograd.functional.jacobian(device_value, torch.zeros(2, dtype=torch.float64))
        shifts = GRADCHECK_EPS * np.eye(2)
        expected = [(oracle_value(shift) - oracle_value(-shift)) / (2 * GRADCHECK_EPS) for shift in shifts]
        assert np.any(np.abs(expected) > ATOL_APPROX_COMPARISON)
        np.testing.assert_allclose(gradient.numpy(), expected, atol=GRADCHECK_ATOL)

    @pytest.mark.parametrize("is_parametrized", [False, True])
    @pytest.mark.parametrize(
        "prepared_wires, bits",
        [([0], [1]), ([1], [1]), ([3], [1]), ([1, 2], [1, 0]), ([1, 2], [1, 1]), ([0, 3], [0, 1])],
    )
    def test_basis_state_next_to_a_displaced_state_is_prepared_at_the_front(
        self, prepared_wires, bits, is_parametrized
    ):
        """
        A computational-basis state is prepared at the front of the register like the superposed states,
        whether its amplitudes are parameters or not.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        first = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 2)
        prepared = np.eye(2, dtype=complex)[bits]
        amplitudes = torch.tensor(prepared, requires_grad=True) if is_parametrized else prepared
        device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(first)
        device.apply([ProductState(first, wires=range(self.N_WIRES)), *gates])
        device.apply([ProductState(amplitudes, wires=prepared_wires)])
        oracle.apply(gates)
        oracle.prepare(prepared_wires, prepared, to_front=True)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    @pytest.mark.parametrize("prepared_wire, kept_wire", [(0, 1), (1, 0)])
    def test_expectation_values_are_continuous_at_the_basis_states(self, prepared_wire, kept_wire):
        """
        The expectation value of X on a wire in the plus state does not change sign when the state prepared
        on the other wire reaches a computational-basis state. It is multiplied by the parity of the
        prepared state when that state crosses the wire.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        plus = np.full((1, 2), np.sqrt(0.5), dtype=complex)
        for theta in (0.0, 1e-4, 1.0, np.pi - 1e-4, np.pi):
            prepared = np.array([[np.cos(theta / 2), np.sin(theta / 2)]], dtype=complex)
            if theta == np.pi:
                prepared = np.array([[0.0, 1.0]], dtype=complex)
            device = self.new_device(2)
            device.apply([ProductState(plus, wires=[kept_wire])])
            device.apply([ProductState(prepared, wires=[prepared_wire])])
            expected = np.cos(theta) if kept_wire < prepared_wire else 1.0
            np.testing.assert_allclose(
                qml.math.toarray(device.exact_expval(qml.X(kept_wire))), expected, atol=ATOL_MATRIX_COMPARISON
            )

    def test_batch_of_basis_and_superposed_states_gives_the_values_of_its_elements(self):
        """
        A basis state in a batch with a superposed state gives the same values as when it is prepared alone.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        first = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        gates = DenseRegisterOracle.random_gates(DenseRegisterOracle.neighbours(self.N_WIRES), TEST_SEED + 2)
        superposed = DenseRegisterOracle.random_amplitudes(1, True, TEST_SEED + 1)
        batch = np.stack([np.eye(2, dtype=complex)[[0]], np.eye(2, dtype=complex)[[1]], superposed])
        states = []
        for amplitudes in (batch, *batch):
            device = self.new_device(self.N_WIRES)
            device.apply([ProductState(first, wires=range(self.N_WIRES)), *gates])
            device.apply([ProductState(amplitudes, wires=[1])])
            states.append((device.covariance_matrix, device.displacement_vector))
        for batched, *elements in zip(*states):
            np.testing.assert_allclose(
                qml.math.toarray(batched),
                np.stack([qml.math.toarray(element) for element in elements]),
                atol=ATOL_MATRIX_COMPARISON,
            )

    def test_mixed_state_without_displacement_next_to_a_displaced_state_is_prepared_at_the_end(self):
        """
        A mixed state without displacement vector is prepared at the end of the register: from the front, its
        product with a displaced state is not a Gaussian state.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        block_gates = [CompRxRx([0.7, 0.4], wires=[0, 1])]
        zeros = np.eye(2, dtype=complex)[[0, 0]]
        block_device, block_oracle = self.new_device(2), DenseRegisterOracle(zeros)
        block_device.apply([ProductState(zeros, wires=[0, 1]), *block_gates])
        block_oracle.apply(block_gates)
        first = DenseRegisterOracle.random_amplitudes(self.N_WIRES, True, TEST_SEED)
        device, oracle = self.new_device(self.N_WIRES), DenseRegisterOracle(first)
        device.apply([ProductState(first, wires=range(self.N_WIRES))])
        device.apply([block_device.reduced_state([0], reduced_wires=[1])])
        oracle.prepare_vector([1], block_oracle.state.reshape(-1), to_front=False, n_ancillas=1)
        assert device.barriers == ()
        assert oracle.compare(device) == (4**self.N_WIRES - 1, 0)

    def test_gradients_of_the_other_wires_next_to_an_odd_basis_state(self):
        """
        The derivative of the displacement vector of the other wires at zero has the sign of the front
        placement when the prepared state has an odd parity.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """

        def device_value(angle):
            amplitudes = torch.stack([torch.cos(angle / 2), torch.sin(angle / 2)]).to(torch.complex128)
            device = self.new_device(2)
            device.apply([ProductState(amplitudes[None], wires=[0])])
            device.apply([ProductState(np.array([[0.0, 1.0]], dtype=complex), wires=[1])])
            return device.exact_expval(qml.X(0))

        for angle in (0.0, 0.3):
            gradient = torch.autograd.functional.jacobian(device_value, torch.tensor(angle, dtype=torch.float64))
            np.testing.assert_allclose(gradient.numpy(), -np.cos(angle), atol=GRADCHECK_ATOL)
