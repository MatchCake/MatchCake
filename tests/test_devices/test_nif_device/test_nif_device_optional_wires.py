import pickle

import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.exceptions import DeviceError

from matchcake import NonInteractingFermionicDevice
from matchcake.operations import (
    CompRxRx,
    SingleParticleTransitionMatrixOperation,
)
from matchcake.operations.state_preparation import GaussianStatePrep, ProductState
from matchcake.utils import MajoranaGetter

from ...configs import ATOL_APPROX_COMPARISON, ATOL_MATRIX_COMPARISON, set_seed


class TestNonInteractingFermionicDeviceOptionalWires:
    @staticmethod
    def _make_operations(wires):
        return [CompRxRx(np.random.rand(2), wires=[wire, next_wire]) for wire, next_wire in zip(wires[:-1], wires[1:])]

    def test_device_created_without_wires(self):
        dev = NonInteractingFermionicDevice()
        assert dev.wires is None
        assert dev.num_wires is None

    def test_device_created_with_explicit_wires_unchanged(self):
        dev = NonInteractingFermionicDevice(wires=4)
        assert len(dev.wires) == 4
        assert dev.num_wires == 4

    def test_wires_inferred_from_circuit_via_qnode(self):
        dev = NonInteractingFermionicDevice()

        @qml.qnode(dev)
        def circuit():
            qml.BasisState(np.array([0, 0, 0, 0]), wires=range(4))
            return qml.expval(qml.PauliZ(0))

        circuit()
        assert dev.wires is not None
        assert len(dev.wires) == 4

    def test_expval_correct_with_inferred_wires(self):
        dev_inferred = NonInteractingFermionicDevice()
        dev_explicit = NonInteractingFermionicDevice(wires=2)

        @qml.qnode(dev_inferred)
        def circuit_inferred():
            qml.BasisState(np.array([1, 0]), wires=[0, 1])
            return qml.expval(qml.PauliZ(0))

        @qml.qnode(dev_explicit)
        def circuit_explicit():
            qml.BasisState(np.array([1, 0]), wires=[0, 1])
            return qml.expval(qml.PauliZ(0))

        np.testing.assert_allclose(float(circuit_inferred()), float(circuit_explicit()), atol=1e-6)

    def test_probs_correct_with_inferred_wires(self):
        dev_inferred = NonInteractingFermionicDevice()
        dev_explicit = NonInteractingFermionicDevice(wires=2)

        @qml.qnode(dev_inferred)
        def circuit_inferred():
            qml.BasisState(np.array([0, 0]), wires=[0, 1])
            return qml.probs(wires=[0, 1])

        @qml.qnode(dev_explicit)
        def circuit_explicit():
            qml.BasisState(np.array([0, 0]), wires=[0, 1])
            return qml.probs(wires=[0, 1])

        np.testing.assert_allclose(circuit_inferred(), circuit_explicit(), atol=1e-6)

    def test_sampling_with_inferred_wires(self):
        shots = 32
        dev = NonInteractingFermionicDevice(shots=shots)

        @qml.qnode(dev)
        def circuit():
            qml.BasisState(np.array([0, 0]), wires=[0, 1])
            return qml.sample()

        samples = circuit()
        assert samples.shape == (shots, 2)

    def test_device_reused_across_circuits_with_same_wires(self):
        dev = NonInteractingFermionicDevice()

        @qml.qnode(dev)
        def circuit(basis):
            qml.BasisState(np.array(basis), wires=[0, 1])
            return qml.expval(qml.PauliZ(0))

        result_0 = float(circuit([0, 0]))
        result_1 = float(circuit([1, 0]))
        np.testing.assert_allclose(result_0, 1.0, atol=1e-6)
        np.testing.assert_allclose(result_1, -1.0, atol=1e-6)

    def test_apply_generator_infers_wires(self):
        dev = NonInteractingFermionicDevice()
        assert dev.wires is None

        op = SingleParticleTransitionMatrixOperation(np.eye(4), wires=[0, 1])
        dev.apply_generator(iter([op]))

        assert dev.wires is not None
        assert len(dev.wires) == 2

    def test_execute_generator_adds_wires_of_second_state_prep(self):
        dev = NonInteractingFermionicDevice()
        dev.execute_generator([ProductState.from_basis_state([0, 0], [0, 1])])
        dev.execute_generator([ProductState.from_basis_state([1, 1], [2, 3])])

        assert dev.wires.tolist() == [0, 1, 2, 3]
        np.testing.assert_allclose(dev.get_state_probability(np.array([0, 0, 1, 1])), 1.0, atol=ATOL_APPROX_COMPARISON)

    @pytest.mark.parametrize(
        "first_wires, second_wires",
        [([0, 1], [2, 3]), ([0, 1], [1, 2]), ([0, 1], [2, 3, 4]), ([0, 1, 2], [3, 4])],
    )
    def test_apply_generator_twice_matches_single_application(self, first_wires, second_wires):
        set_seed(0)
        first_ops = self._make_operations(first_wires)
        second_ops = self._make_operations(second_wires)
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(first_ops))
        dev.apply_generator(iter(second_ops))
        n_wires = max(second_wires) + 1
        dev_explicit = NonInteractingFermionicDevice(wires=n_wires)
        dev_explicit.apply_generator(iter(first_ops + second_ops))

        assert dev.wires.tolist() == list(range(n_wires))
        assert dev.majorana_getter.n == n_wires
        np.testing.assert_allclose(
            dev.global_sptm.sptm_matrix(), dev_explicit.global_sptm.sptm_matrix(), atol=ATOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            dev.analytic_probability(), dev_explicit.analytic_probability(), atol=ATOL_APPROX_COMPARISON
        )

    def test_added_wires_keep_the_state_preparation(self):
        set_seed(0)
        state_prep = ProductState.from_basis_state([1, 0], [0, 1])
        first_ops = [state_prep] + self._make_operations([0, 1])
        second_ops = self._make_operations([1, 2, 3])
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(first_ops))
        dev.apply_generator(iter(second_ops))
        dev_explicit = NonInteractingFermionicDevice(wires=4)
        dev_explicit.apply_generator(iter(first_ops + second_ops))

        assert dev.state_prep_op.wires.tolist() == [0, 1, 2, 3]
        np.testing.assert_allclose(
            dev.analytic_probability(), dev_explicit.analytic_probability(), atol=ATOL_APPROX_COMPARISON
        )

    def test_added_wires_keep_a_gaussian_state_preparation(self):
        set_seed(0)
        source = NonInteractingFermionicDevice(wires=2)
        source.apply_generator(iter(self._make_operations([0, 1])))
        state_prep = GaussianStatePrep(source.covariance_matrix, wires=[0, 1])
        second_ops = self._make_operations([1, 2])
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter([state_prep]))
        dev.apply_generator(iter(second_ops))
        dev_explicit = NonInteractingFermionicDevice(wires=3)
        dev_explicit.apply_generator(iter([state_prep] + second_ops))

        np.testing.assert_allclose(
            dev.analytic_probability(), dev_explicit.analytic_probability(), atol=ATOL_APPROX_COMPARISON
        )

    def test_added_wires_keep_a_state_preparation_that_is_not_gaussian(self):
        set_seed(0)
        state_prep = qml.StatePrep(np.array([1.0, 0.0, 0.0, 0.0]), wires=[0, 1])
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter([state_prep]))
        dev.apply_generator(iter(self._make_operations([2, 3])))

        assert dev.wires.tolist() == [0, 1, 2, 3]
        assert dev.state_prep_op is state_prep

    def test_added_wires_keep_batched_operations(self):
        set_seed(0)
        first_ops = [CompRxRx(np.random.rand(3, 2), wires=[0, 1])]
        second_ops = self._make_operations([2, 3])
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(first_ops))
        dev.apply_generator(iter(second_ops))
        dev_explicit = NonInteractingFermionicDevice(wires=4)
        dev_explicit.apply_generator(iter(first_ops + second_ops))

        np.testing.assert_allclose(
            dev.global_sptm.sptm_matrix(), dev_explicit.global_sptm.sptm_matrix(), atol=ATOL_MATRIX_COMPARISON
        )

    def test_added_wires_keep_the_gradient_of_previous_operations(self):
        params = torch.tensor([0.3, 0.4], dtype=torch.float64, requires_grad=True)
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter([CompRxRx(params, wires=[0, 1])]))
        dev.apply_generator(iter([CompRxRx(torch.tensor([0.1, 0.2], dtype=torch.float64), wires=[2, 3])]))
        probability = dev.get_state_probability(np.array([1, 1, 0, 0]))
        (gradient,) = torch.autograd.grad(probability, params)

        assert torch.any(torch.abs(gradient) > ATOL_APPROX_COMPARISON)

    def test_added_wires_drop_the_cached_transition_matrix(self):
        set_seed(0)
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(self._make_operations([0, 1])))
        assert dev.lookup_table is not None
        dev.apply_generator(iter(self._make_operations([2, 3])))

        assert dev.transition_matrix.shape[-1] == 8

    def test_known_wires_do_not_change_the_device_wires(self):
        set_seed(0)
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(self._make_operations([0, 1, 2])))
        wires = dev.wires
        dev.apply_generator(iter(self._make_operations([1, 2])))

        assert dev.wires is wires

    def test_explicit_wires_are_not_extended(self):
        dev = NonInteractingFermionicDevice(wires=2)
        dev.apply_generator(iter([ProductState.from_basis_state([0, 0], [0, 1])]))

        with pytest.raises(ValueError):
            dev.apply_generator(iter([ProductState.from_basis_state([1, 1], [2, 3])]))
        assert dev.wires.tolist() == [0, 1]

    def test_qnodes_on_different_wires_share_a_device(self):
        dev = NonInteractingFermionicDevice()

        def circuit(wires):
            for wire, next_wire in zip(wires[:-1], wires[1:]):
                CompRxRx(np.array([0.3, 0.4]), wires=[wire, next_wire])
            return qml.probs()

        for wires in ([0, 1], [0, 1, 2, 3], [0, 1], [2, 3]):
            expected = qml.QNode(circuit, NonInteractingFermionicDevice(wires=max(wires) + 1))(wires)
            if wires == [2, 3]:
                expected = expected[:4]
            np.testing.assert_allclose(qml.QNode(circuit, dev)(wires), expected, atol=ATOL_APPROX_COMPARISON)
            assert dev.wires.tolist() == wires

    def test_wires_added_in_decreasing_order_are_sorted(self):
        set_seed(0)
        first_ops = [ProductState.from_basis_state([1, 0], [2, 3])] + self._make_operations([2, 3])
        second_ops = self._make_operations([0, 1, 2])
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter(first_ops))
        dev.apply_generator(iter(second_ops))
        dev_single = NonInteractingFermionicDevice()
        dev_single.apply_generator(iter(first_ops + second_ops))
        dev_explicit = NonInteractingFermionicDevice(wires=4)
        dev_explicit.apply_generator(iter(first_ops + second_ops))

        assert dev.wires.tolist() == [0, 1, 2, 3]
        assert dev_single.wires.tolist() == [0, 1, 2, 3]
        expected = dev_explicit.analytic_probability()
        np.testing.assert_allclose(dev.analytic_probability(), expected, atol=ATOL_APPROX_COMPARISON)
        np.testing.assert_allclose(dev_single.analytic_probability(), expected, atol=ATOL_APPROX_COMPARISON)

    def test_qnode_result_does_not_depend_on_previous_wire_order(self):
        dev = NonInteractingFermionicDevice()

        def first_circuit():
            CompRxRx(np.array([0.3, 0.4]), wires=[2, 3])
            CompRxRx(np.array([0.3, 0.4]), wires=[0, 1])
            return qml.probs(wires=[0, 1, 2, 3])

        def second_circuit():
            qml.BasisState(np.array([1, 0, 0, 0]), wires=[0, 1, 2, 3])
            CompRxRx(np.array([0.5, 0.6]), wires=[1, 2])
            return qml.probs(wires=[0, 1, 2, 3])

        qml.QNode(first_circuit, dev)()
        expected = qml.QNode(second_circuit, NonInteractingFermionicDevice(wires=4))()

        np.testing.assert_allclose(qml.QNode(second_circuit, dev)(), expected, atol=ATOL_APPROX_COMPARISON)

    def test_qnode_with_one_wire_runs_on_the_known_wires(self):
        dev = NonInteractingFermionicDevice()

        def first_circuit():
            CompRxRx(np.array([0.3, 0.4]), wires=[0, 1])
            return qml.expval(qml.PauliZ(0))

        def second_circuit():
            return qml.expval(qml.PauliZ(0))

        qml.QNode(first_circuit, dev)()

        np.testing.assert_allclose(float(qml.QNode(second_circuit, dev)()), 1.0, atol=ATOL_APPROX_COMPARISON)
        assert dev.wires.tolist() == [0, 1]

    @pytest.mark.parametrize("refused_wires", [[2, 3], [7, 8]])
    def test_refused_operations_do_not_add_wires(self, refused_wires):
        set_seed(0)
        dev = NonInteractingFermionicDevice()
        dev.apply_generator(iter([ProductState.from_basis_state([1, 0], [0, 1])] + self._make_operations([0, 1])))
        expected = dev.analytic_probability()
        refused_ops = self._make_operations(refused_wires) + [qml.RX(0.1, wires=wire) for wire in refused_wires]

        with pytest.raises(DeviceError):
            dev.apply_generator(iter(refused_ops))
        assert dev.wires.tolist() == [0, 1]
        assert dev.majorana_getter.n == 2
        np.testing.assert_allclose(dev.analytic_probability(), expected, atol=ATOL_APPROX_COMPARISON)
        dev.apply_generator(iter(self._make_operations([1, 2])))
        assert dev.wires.tolist() == [0, 1, 2]

    def test_refused_first_operations_leave_the_device_without_wires(self):
        dev = NonInteractingFermionicDevice()

        with pytest.raises(DeviceError):
            dev.apply_generator(iter([qml.RX(0.1, wires=0), qml.RX(0.1, wires=1)]))
        assert dev.wires is None
        assert dev.state_prep_op is None

    def test_wires_are_not_added_past_a_given_majorana_getter(self):
        set_seed(0)
        dev = NonInteractingFermionicDevice(majorana_getter=MajoranaGetter(2))
        dev.apply_generator(iter(self._make_operations([0, 1])))
        expected = dev.analytic_probability()

        with pytest.raises(AssertionError):
            dev.apply_generator(iter(self._make_operations([2, 3])))
        assert dev.wires.tolist() == [0, 1]
        np.testing.assert_allclose(dev.analytic_probability(), expected, atol=ATOL_APPROX_COMPARISON)

    def test_pickled_device_keeps_inferring_wires(self):
        set_seed(0)
        dev = pickle.loads(pickle.dumps(NonInteractingFermionicDevice()))
        dev.apply_generator(iter(self._make_operations([0, 1])))
        dev = pickle.loads(pickle.dumps(dev))
        dev.apply_generator(iter(self._make_operations([2, 3])))

        assert dev.wires.tolist() == [0, 1, 2, 3]

    def test_device_saved_before_wire_inference_flag_is_restored(self):
        dev = NonInteractingFermionicDevice()
        state = dict(dev.__dict__)
        del state["_has_inferred_wires"]
        restored = NonInteractingFermionicDevice.__new__(NonInteractingFermionicDevice)
        restored.__setstate__(state)
        explicit = NonInteractingFermionicDevice(wires=2)
        explicit_state = dict(explicit.__dict__)
        del explicit_state["_has_inferred_wires"]
        restored_explicit = NonInteractingFermionicDevice.__new__(NonInteractingFermionicDevice)
        restored_explicit.__setstate__(explicit_state)

        assert restored._has_inferred_wires
        assert not restored_explicit._has_inferred_wires

    def test_reset_with_no_wires_does_not_raise(self):
        dev = NonInteractingFermionicDevice()
        dev.reset()
        assert dev._state_prep_op is None
        assert dev._global_sptm is None

    def test_two_wire_minimum_enforced_without_explicit_wires(self):
        dev = NonInteractingFermionicDevice()

        @qml.qnode(dev)
        def circuit():
            qml.BasisState(np.array([0]), wires=[0])
            return qml.expval(qml.PauliZ(0))

        with pytest.raises(AssertionError):
            circuit()
