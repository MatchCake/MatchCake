import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

import matchcake as mc
from matchcake.operations import SptmIdentity
from matchcake.operations.state_preparation import GaussianStatePrep, ProductState

from ...configs import (
    ATOL_MATRIX_COMPARISON,
    RTOL_MATRIX_COMPARISON,
    TEST_SEED,
    set_seed,
)

N_WIRES = 4


class TestNonInteractingFermionicDeviceSuccessiveStatePreps:
    @staticmethod
    def random_amplitudes(n_wires, batch_size=None):
        shape = ([batch_size] if batch_size is not None else []) + [n_wires, 2]
        amplitudes = np.random.normal(size=shape) + 1j * np.random.normal(size=shape)
        return amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)

    @staticmethod
    def entangling_gates(wires):
        return [qml.IsingXY(0.5 + 0.2 * index, wires=[left, right]) for index, (left, right) in enumerate(wires)]

    @staticmethod
    def qubit_probs(operations, wires=None):
        wires = list(range(N_WIRES)) if wires is None else wires

        @qml.qnode(qml.device("default.qubit", wires=N_WIRES))
        def circuit():
            for operation in operations:
                qml.apply(operation)
            return qml.probs(wires=wires)

        return qml.math.to_numpy(circuit())

    @staticmethod
    def device_probs(device, wires=None):
        return qml.math.to_numpy(device.execute_output(output_type="probs", wires=wires))

    @staticmethod
    def reference_probs_after_reprep(first):
        @qml.qnode(qml.device("default.mixed", wires=N_WIRES + 1))
        def circuit():
            for operation in first:
                qml.apply(operation)
            # Wire 1 is replaced by a fresh wire in |1>, then the gate on the wires (0, 1) is applied.
            qml.PauliX(wires=N_WIRES)
            qml.IsingXY(0.5, wires=[0, N_WIRES])
            return qml.probs(wires=[0, 2, 3])

        return qml.math.to_numpy(circuit())

    @staticmethod
    def qubit_expval(operations, observable):
        @qml.qnode(qml.device("default.qubit", wires=N_WIRES))
        def circuit():
            for operation in operations:
                qml.apply(operation)
            return qml.expval(observable)

        return qml.math.to_numpy(circuit())

    @staticmethod
    def assert_close(actual, expected):
        np.testing.assert_allclose(actual, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def setup_method(self):
        set_seed(TEST_SEED)

    def test_reduced_states_of_parallel_circuits_are_combined(self):
        device = mc.NIFDevice(wires=12)
        first_wires, second_wires = list(range(6)), list(range(6, 12))
        device.execute_generator([qml.BasisState([0, 0, 0, 0, 0, 1], wires=first_wires), SptmIdentity(first_wires)])
        reduced_state = device.partial_trace(
            wires=[0, 1, 2, 3], reduced_wires=[wire for wire in device.wires if wire not in {0, 1, 2, 3}]
        )
        device.execute_generator([reduced_state], reset=True)
        device.execute_generator([qml.BasisState([0, 0, 0, 0, 0, 1], wires=second_wires), SptmIdentity(second_wires)])
        reduced_state = device.partial_trace(
            wires=[6, 7, 8, 9], reduced_wires=[wire for wire in device.wires if wire not in {6, 7, 8, 9}]
        )
        device.execute_generator([reduced_state], reset=True)

        probabilities_of_one = [self.device_probs(device, wires=[wire])[1] for wire in device.wires]

        expected = np.zeros(12)
        expected[[5, 11]] = 1.0
        self.assert_close(probabilities_of_one, expected)

    @pytest.mark.parametrize(
        "first_wires, second_wires",
        [([0, 1], [2, 3]), ([2, 3], [0, 1]), ([0, 2], [1, 3]), ([3], [1]), ([1, 2], [0])],
    )
    def test_basis_states_on_different_wires_are_combined(self, first_wires, second_wires):
        device = mc.NIFDevice(wires=N_WIRES)
        first = qml.BasisState(np.ones(len(first_wires), dtype=int), wires=first_wires)
        second = qml.BasisState(np.ones(len(second_wires), dtype=int), wires=second_wires)

        device.execute_generator([first])
        device.execute_generator([second])

        assert isinstance(device.state_prep_op, ProductState)
        self.assert_close(self.device_probs(device), self.qubit_probs([first, second]))

    def test_second_state_prep_replaces_the_state_of_its_wires(self):
        device = mc.NIFDevice(wires=N_WIRES)

        device.execute_generator([qml.BasisState([1, 1, 1], wires=[0, 1, 2])])
        device.execute_generator([qml.BasisState([0, 1], wires=[1, 3])])

        self.assert_close(self.device_probs(device), self.qubit_probs([qml.BasisState([1, 0, 1, 1], wires=range(4))]))

    def test_reset_puts_the_other_wires_back_in_the_zero_state(self):
        device = mc.NIFDevice(wires=N_WIRES)
        second = qml.BasisState([1, 1], wires=[2, 3])

        device.execute_generator([qml.BasisState([1, 1], wires=[0, 1])])
        device.execute_generator([second], reset=True)

        self.assert_close(self.device_probs(device), self.qubit_probs([second]))

    @pytest.mark.parametrize("first_wires, second_wires", [([0, 1], [2, 3]), ([3, 0], [2, 1]), ([1], [0, 2, 3])])
    def test_product_states_are_combined_before_gates(self, first_wires, second_wires):
        device = mc.NIFDevice(wires=N_WIRES)
        first = ProductState(self.random_amplitudes(len(first_wires)), wires=first_wires)
        second = ProductState(self.random_amplitudes(len(second_wires)), wires=second_wires)
        gates = self.entangling_gates([(0, 1), (1, 2), (2, 3)])

        device.execute_generator([first])
        device.execute_generator([second, *gates])

        self.assert_close(self.device_probs(device), self.qubit_probs([first, second, *gates]))

    def test_batched_product_state_is_combined_with_a_product_state(self):
        batch_size = 3
        device = mc.NIFDevice(wires=N_WIRES)
        first_amplitudes = self.random_amplitudes(2)
        second_amplitudes = self.random_amplitudes(2, batch_size=batch_size)

        device.execute_generator([ProductState(first_amplitudes, wires=[0, 1])])
        device.execute_generator([ProductState(second_amplitudes, wires=[2, 3])])

        expected = ProductState(
            np.concatenate([np.stack([first_amplitudes] * batch_size), second_amplitudes], axis=-2),
            wires=range(N_WIRES),
        )
        assert device.state_prep_op.batch_size == batch_size
        self.assert_close(qml.math.to_numpy(device.state_prep_op.data[0]), expected.data[0])

    def test_gradient_flows_through_both_product_states(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first_amplitudes = torch.tensor(self.random_amplitudes(2), requires_grad=True)
        second_amplitudes = torch.tensor(self.random_amplitudes(2), requires_grad=True)

        device.execute_generator([ProductState(first_amplitudes, wires=[0, 1])])
        device.execute_generator([ProductState(second_amplitudes.detach().numpy(), wires=[2, 3])])
        numpy_second = device.state_prep_op.data[0]
        device.execute_generator([ProductState(second_amplitudes, wires=[2, 3])])
        combined = device.state_prep_op.data[0]
        torch.abs(combined).sum().backward()

        assert isinstance(numpy_second, torch.Tensor)
        assert torch.any(first_amplitudes.grad != 0)
        assert torch.any(second_amplitudes.grad != 0)

    def test_state_prep_keeps_the_evolved_state_of_the_first_wires(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = qml.BasisState([1, 0], wires=[0, 1])
        first_gates = self.entangling_gates([(0, 1)])
        second = qml.BasisState([0, 1], wires=[2, 3])
        second_gates = self.entangling_gates([(2, 3), (1, 2), (0, 1)])

        device.execute_generator([first, *first_gates])
        device.execute_generator([second, *second_gates], apply=True)

        assert isinstance(device.state_prep_op, GaussianStatePrep)
        assert device.barriers == ()
        self.assert_close(
            self.device_probs(device),
            self.qubit_probs([qml.BasisState([1, 0, 0, 1], wires=range(4)), *first_gates, *second_gates]),
        )

    @pytest.mark.parametrize("new_wires", [[0, 1], [2, 3], [0], [1, 2, 3]])
    def test_state_prep_on_entangled_wires_keeps_the_reduced_state_of_the_others(self, new_wires):
        device = mc.NIFDevice(wires=N_WIRES)
        kept_wires = [wire for wire in range(N_WIRES) if wire not in new_wires]
        first = [qml.BasisState([1, 0, 1, 0], wires=range(4)), *self.entangling_gates([(0, 1), (1, 2), (2, 3)])]
        second = qml.BasisState(np.ones(len(new_wires), dtype=int), wires=new_wires)
        second_gates = self.entangling_gates([(wire, wire + 1) for wire in new_wires[:-1]])

        device.execute_generator(first)
        device.execute_generator([second, *second_gates], apply=True)

        self.assert_close(self.device_probs(device, wires=kept_wires), self.qubit_probs(first, wires=kept_wires))
        self.assert_close(
            self.device_probs(device, wires=new_wires), self.qubit_probs([second, *second_gates], wires=new_wires)
        )
        ordered_wires = kept_wires + new_wires
        self.assert_close(
            self.device_probs(device, wires=ordered_wires),
            np.kron(
                self.qubit_probs(first, wires=kept_wires),
                self.qubit_probs([second, *second_gates], wires=new_wires),
            ),
        )

    def test_state_prep_in_the_middle_of_an_entangled_state_leaves_a_barrier(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [qml.BasisState([1, 0, 1, 0], wires=range(4)), *self.entangling_gates([(0, 1), (1, 2), (2, 3)])]
        second = qml.BasisState([1], wires=[1])

        device.execute_generator(first)
        device.execute_generator([second, *self.entangling_gates([(0, 1)])], apply=True)

        assert device.barriers == (2,)
        self.assert_close(self.device_probs(device, wires=[2, 3]), self.qubit_probs(first, wires=[2, 3]))
        self.assert_close(self.device_probs(device, wires=[0, 2, 3]), self.reference_probs_after_reprep(first))
        with pytest.raises(DeviceError):
            device.execute_generator(self.entangling_gates([(1, 2)]), apply=True)

    def test_successive_blocks_are_combined_without_barrier(self):
        device = mc.NIFDevice(wires=6)
        blocks = [[0, 1], [2, 3], [4, 5]]
        operations = []
        for index, block in enumerate(blocks):
            block_operations = [qml.BasisState([1, 0], wires=block), qml.IsingXY(0.4 + 0.3 * index, wires=block)]
            device.execute_generator(block_operations, apply=True)
            operations.extend(block_operations)

        @qml.qnode(qml.device("default.qubit", wires=6))
        def circuit():
            for operation in operations:
                qml.apply(operation)
            return qml.probs(wires=range(6))

        assert device.barriers == ()
        self.assert_close(self.device_probs(device), qml.math.to_numpy(circuit()))

    def test_state_prep_on_wires_that_do_not_follow_each_other_is_refused(self):
        device = mc.NIFDevice(wires=N_WIRES)
        device.execute_generator([qml.BasisState([1, 0, 1, 0], wires=range(4)), *self.entangling_gates([(0, 1)])])

        with pytest.raises(DeviceError, match="follow each other"):
            device.execute_generator([qml.BasisState([1, 1], wires=[1, 3])], apply=True)

    def test_gaussian_state_prep_in_the_middle_of_the_zero_state_is_extended(self):
        device = mc.NIFDevice(wires=N_WIRES)
        state_prep = GaussianStatePrep.from_polarizations(np.array([-1.0, 0.2]), wires=[1, 2])

        device.execute_generator([qml.BasisState([0, 0], wires=[0, 3])])
        device.execute_generator([state_prep])

        self.assert_close(device.state_prep_op.covariance_matrix, state_prep.to_wires(range(4)).covariance_matrix)

    def test_gaussian_state_prep_keeps_a_product_state_on_the_first_wires(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = ProductState(self.random_amplitudes(2), wires=[0, 1])
        state_prep = GaussianStatePrep.from_polarizations(np.array([-1.0, 1.0]), wires=[2, 3])
        gates = self.entangling_gates([(0, 1), (1, 2), (2, 3)])

        device.execute_generator([first])
        device.execute_generator([state_prep, *gates])

        assert device.barriers == ()
        self.assert_close(
            self.device_probs(device),
            self.qubit_probs([first, qml.BasisState([1, 0], wires=[2, 3]), *gates]),
        )

    def test_product_state_before_an_evolved_state_keeps_its_displacement(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [qml.BasisState([1, 0], wires=[2, 3]), *self.entangling_gates([(2, 3)])]
        second = ProductState(self.random_amplitudes(2), wires=[0, 1])
        gates = self.entangling_gates([(0, 1), (1, 2), (2, 3)])

        device.execute_generator(first)
        device.execute_generator([second, *gates], apply=True)

        assert device.barriers == ()
        assert device.state_prep_op.is_displaced()
        self.assert_close(
            self.device_probs(device),
            self.qubit_probs([second, *first, *gates]),
        )

    def test_displaced_product_state_after_an_evolved_state_leaves_a_barrier(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [qml.BasisState([1, 0], wires=[0, 1]), *self.entangling_gates([(0, 1)])]
        second = ProductState(self.random_amplitudes(2), wires=[2, 3])
        gates = self.entangling_gates([(0, 1), (2, 3)])

        device.execute_generator(first)
        device.execute_generator([second, *gates], apply=True)

        assert device.barriers == (2,)
        assert device.state_prep_op.odd_part_dropped
        assert not device.state_prep_op.is_displaced()
        self.assert_close(
            self.device_probs(device),
            self.qubit_probs([second, *first, *gates]),
        )
        with pytest.raises(DeviceError):
            device.execute_generator(self.entangling_gates([(1, 2)]), apply=True)

    def test_barriers_of_the_kept_state_follow_their_wires(self):
        device = mc.NIFDevice(wires=N_WIRES)
        kept_state = GaussianStatePrep.from_polarizations(np.array([1.0, -1.0]), wires=[2, 3])
        kept_state = GaussianStatePrep(kept_state.covariance_matrix, wires=[2, 3], barriers=[1])

        device.execute_generator([kept_state])
        device.execute_generator([qml.BasisState([1, 1], wires=[0, 1])])

        assert device.barriers == (3,)
        self.assert_close(self.device_probs(device), self.qubit_probs([qml.BasisState([1, 1, 0, 1], wires=range(4))]))

    def test_state_prep_between_kept_wires_leaves_a_barrier_after_it(self):
        device = mc.NIFDevice(wires=N_WIRES)
        kept_state = GaussianStatePrep.from_polarizations(np.array([1.0, -1.0]), wires=[2, 3])

        device.execute_generator([kept_state])
        device.execute_generator([qml.BasisState([1], wires=[1])])

        assert device.barriers == (2,)
        self.assert_close(self.device_probs(device), self.qubit_probs([qml.BasisState([0, 1, 0, 1], wires=range(4))]))

    @pytest.mark.parametrize(
        "observable",
        [qml.X(0), qml.Y(1), qml.X(0) @ qml.Z(2), qml.Y(0) @ qml.X(1), qml.X(1) @ qml.Z(3), qml.Z(0) @ qml.Z(3)],
    )
    def test_displacement_of_the_kept_first_wires_is_kept(self, observable):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [ProductState(self.random_amplitudes(2), wires=[0, 1]), *self.entangling_gates([(0, 1)])]
        second = [qml.BasisState([1, 0], wires=[2, 3]), *self.entangling_gates([(2, 3), (1, 2)])]

        device.execute_generator(first)
        device.execute_generator(second, apply=True)

        assert device.barriers == ()
        self.assert_close(
            qml.math.to_numpy(device.execute_output(observable=observable, output_type="expval")),
            self.qubit_expval([*first, *second], observable),
        )

    @pytest.mark.parametrize(
        "observable",
        [qml.X(0), qml.Y(1), qml.X(0) @ qml.Z(2), qml.Y(0) @ qml.X(1), qml.Z(1) @ qml.X(2) @ qml.X(3)],
    )
    def test_displacement_of_a_state_prep_on_the_first_wires_is_kept(self, observable):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [qml.BasisState([1, 0], wires=[2, 3]), *self.entangling_gates([(2, 3)])]
        second = [ProductState(self.random_amplitudes(2), wires=[0, 1]), *self.entangling_gates([(0, 1), (1, 2)])]

        device.execute_generator(first)
        device.execute_generator(second, apply=True)

        assert device.barriers == ()
        self.assert_close(
            qml.math.to_numpy(device.execute_output(observable=observable, output_type="expval")),
            self.qubit_expval([*first, *second], observable),
        )

    def test_state_prep_on_the_wires_of_a_displaced_state_leaves_no_barrier(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first = [ProductState(self.random_amplitudes(2), wires=[0, 1]), *self.entangling_gates([(0, 1)])]
        second = [qml.BasisState([1, 0], wires=[0, 1]), qml.IsingXY(0.4, wires=[1, 2])]

        device.execute_generator(first)
        device.execute_generator(second, apply=True)

        assert device.barriers == ()
        self.assert_close(self.device_probs(device), self.qubit_probs(second))

    def test_samples_follow_the_second_state_prep(self):
        device = mc.NIFDevice(wires=N_WIRES, shots=5)

        device.execute_generator([qml.BasisState([1, 1], wires=[0, 1])], output_type="samples", apply=True)
        samples = device.execute_generator([qml.BasisState([1, 1], wires=[2, 3])], output_type="samples", apply=True)

        np.testing.assert_array_equal(np.unique(qml.math.to_numpy(samples), axis=0), [[1, 1, 1, 1]])

    def test_batched_state_prep_after_a_displaced_state_with_a_batched_gate(self):
        batch_size = 3
        device = mc.NIFDevice(wires=N_WIRES)
        first_amplitudes = self.random_amplitudes(2)
        second_amplitudes = self.random_amplitudes(2, batch_size=batch_size)

        device.execute_generator(
            [ProductState(first_amplitudes, wires=[0, 1]), qml.IsingXY(np.array([0.3]), wires=[0, 1])]
        )
        device.execute_generator([ProductState(second_amplitudes, wires=[2, 3])], apply=True)
        probabilities = self.device_probs(device)

        assert device.barriers == (2,)
        for index in range(batch_size):
            operations = [
                ProductState(first_amplitudes, wires=[0, 1]),
                qml.IsingXY(0.3, wires=[0, 1]),
                ProductState(second_amplitudes[index], wires=[2, 3]),
            ]
            self.assert_close(probabilities[index], self.qubit_probs(operations))

    def test_product_states_are_combined_in_the_higher_precision(self):
        device = mc.NIFDevice(wires=N_WIRES)
        first_amplitudes = self.random_amplitudes(2)

        device.execute_generator([ProductState(first_amplitudes, wires=[0, 1])])
        device.execute_generator([ProductState(self.random_amplitudes(2).astype(np.complex64), wires=[2, 3])])

        combined = qml.math.to_numpy(device.state_prep_op.data[0])
        assert combined.dtype == np.complex128
        np.testing.assert_array_equal(combined[:2], first_amplitudes)

    def test_state_prep_after_a_state_vector_starts_the_other_wires_in_the_zero_state(self):
        device = mc.NIFDevice(wires=N_WIRES)
        state_vector = np.zeros(2**N_WIRES)
        state_vector[-1] = 1.0
        second = qml.BasisState([1, 1], wires=[0, 1])

        device.apply_state_prep(qml.StatePrep(state_vector, wires=range(N_WIRES)))
        device.execute_generator([second])

        self.assert_close(self.device_probs(device), self.qubit_probs([second]))

    def test_state_prep_on_an_unknown_wire_is_refused(self):
        device = mc.NIFDevice(wires=N_WIRES)

        with pytest.raises(ValueError, match="do not contain"):
            device.execute_generator([qml.BasisState([1, 1], wires=[3, 4])])
