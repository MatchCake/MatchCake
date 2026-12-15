import copy
import pickle
import warnings

import numpy as np
import pennylane as qml
import pytest

import matchcake as mc
from matchcake.operations.state_preparation import ProductState

from ...configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON, TEST_SEED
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

    def test_state_preparation_on_part_of_the_wires_does_not_follow_the_flag(self):
        device = self.prepare(False, fswap_routing=True)
        device.apply([ProductState(np.array([[1.0, 0.0]]), wires=[2])])
        assert device.barriers == (3,)

    @pytest.mark.parametrize("measurement", [qml.vn_entropy, qml.purity, qml.density_matrix])
    def test_qubit_measurements_do_not_follow_the_flag(self, measurement):
        @qml.qnode(mc.NonInteractingFermionicDevice(wires=3, fswap_routing=True))
        def circuit():
            mc.operations.CompRxRx([0.3, 0.7], wires=[0, 1])
            mc.operations.CompRxRx([0.2, 0.5], wires=[1, 2])
            return measurement(wires=[0, 2])

        with pytest.raises(ValueError, match="fswap_routing=True"):
            circuit()
