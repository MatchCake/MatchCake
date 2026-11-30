import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.devices import ExecutionConfig
from pennylane.exceptions import DeviceError

from matchcake import NonInteractingFermionicDevice
from matchcake.devices.nif_device import _reject_autograd_tracing
from matchcake.operations import SptmCompRxRx

from ...configs import ATOL_APPROX_COMPARISON, ATOL_SCALAR_COMPARISON, RTOL_APPROX_COMPARISON

N_WIRES = 4
N_SHOTS = 20_000
ANGLES = [0.3, 1.1]
GRADIENT_TRANSFORM_NAMES = [
    "parameter-shift",
    "finite-diff",
    "spsa",
    "hadamard",
    "reversed-hadamard",
    "direct-hadamard",
    "reversed-direct-hadamard",
]
GRADIENT_TRANSFORMS = [
    qml.gradients.param_shift,
    qml.gradients.finite_diff,
    qml.gradients.spsa_grad,
    qml.gradients.hadamard_grad,
]


class TestNIFBackpropOnly:
    """The device is differentiated by torch backpropagation only."""

    @staticmethod
    def sptm_circuit(params):
        qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
        SptmCompRxRx(params, wires=[1, 2])
        return qml.expval(qml.Z(1) + 0.5 * qml.Z(2))

    @staticmethod
    def single_excitation_circuit(params):
        qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
        qml.SingleExcitation(params[0], wires=[1, 2])
        qml.SingleExcitation(params[1], wires=[0, 1])
        return qml.expval(qml.Z(0) @ qml.Z(1) + 0.5 * qml.Z(2))

    def test_setup_execution_config_without_a_config(self):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config()
        assert config.gradient_method == "backprop"

    @pytest.mark.parametrize("gradient_method", [None, "best", "backprop"])
    def test_setup_execution_config_accepts_backprop(self, gradient_method):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method=gradient_method)
        )
        assert config.gradient_method == "backprop"

    @pytest.mark.parametrize("gradient_method", GRADIENT_TRANSFORM_NAMES + GRADIENT_TRANSFORMS)
    def test_setup_execution_config_rejects_gradient_transforms(self, gradient_method):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        with pytest.raises(DeviceError, match="nif.qubit does not support .* backpropagation only"):
            device.setup_execution_config(ExecutionConfig(gradient_method=gradient_method))

    @pytest.mark.parametrize("diff_method", GRADIENT_TRANSFORM_NAMES)
    @pytest.mark.parametrize("shots", [None, 10])
    @pytest.mark.parametrize("interface", ["torch", "autograd", "numpy"])
    def test_qnode_with_a_gradient_transform_raises(self, diff_method, shots, interface):
        params = torch.tensor(ANGLES, dtype=torch.float64) if interface == "torch" else np.array(ANGLES)
        qnode = qml.QNode(
            self.sptm_circuit,
            NonInteractingFermionicDevice(wires=N_WIRES),
            interface=interface,
            diff_method=diff_method,
        )
        with pytest.raises(DeviceError, match="backpropagation only"):
            qml.set_shots(qnode, shots=shots)(params)

    @pytest.mark.parametrize("gradient_method", ["backprop", "best"])
    @pytest.mark.parametrize("shots", [None, 10])
    def test_supports_backprop(self, gradient_method, shots):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript([qml.X(0)], [qml.sample(wires=[0])], shots=shots)
        assert device.supports_derivatives(ExecutionConfig(gradient_method=gradient_method), circuit) is True

    @pytest.mark.parametrize("gradient_method", ["adjoint", "device", "parameter-shift", "finite-diff"])
    def test_does_not_support_other_gradient_methods(self, gradient_method):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript([qml.X(0)], [qml.sample(wires=[0])], shots=10)
        assert device.supports_derivatives(ExecutionConfig(gradient_method=gradient_method), circuit) is False

    @pytest.mark.parametrize("circuit_name", ["sptm_circuit", "single_excitation_circuit"])
    @pytest.mark.parametrize("shots", [None, 10])
    def test_autograd_gradient_raises_a_clear_error(self, circuit_name, shots):
        qnode = qml.set_shots(
            qml.QNode(getattr(self, circuit_name), NonInteractingFermionicDevice(wires=N_WIRES)), shots
        )
        with pytest.raises(DeviceError, match="nif.qubit cannot be differentiated through autograd"):
            qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))

    def test_autograd_gradient_of_observable_coefficients_with_shots(self):
        # PennyLane multiplies the expectation values of the terms by the coefficients outside the device
        def circuit(coefficients):
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
            SptmCompRxRx(np.array(ANGLES), wires=[1, 2])
            return qml.expval(qml.Hamiltonian(coefficients, [qml.Z(0), qml.Z(1) @ qml.Z(2), qml.Z(3), qml.Z(1)]))

        def term_circuit(observable):
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
            SptmCompRxRx(np.array(ANGLES), wires=[1, 2])
            return qml.expval(observable)

        observables = [qml.Z(0), qml.Z(1) @ qml.Z(2), qml.Z(3), qml.Z(1)]
        expected = [
            float(qml.QNode(term_circuit, NonInteractingFermionicDevice(wires=N_WIRES))(observable))
            for observable in observables
        ]
        qnode = qml.set_shots(qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES)), shots=N_SHOTS)
        gradient = qml.grad(qnode)(qml.numpy.array([0.7, -0.4, 0.25, 0.5], requires_grad=True))
        np.testing.assert_allclose(
            np.asarray(gradient), expected, atol=ATOL_APPROX_COMPARISON, rtol=RTOL_APPROX_COMPARISON
        )

    @pytest.mark.parametrize("circuit_name", ["sptm_circuit", "single_excitation_circuit"])
    def test_autograd_forward_is_supported(self, circuit_name):
        params = qml.numpy.array(ANGLES, requires_grad=True)
        result = qml.QNode(getattr(self, circuit_name), NonInteractingFermionicDevice(wires=N_WIRES))(params)
        expected = qml.QNode(getattr(self, circuit_name), NonInteractingFermionicDevice(wires=N_WIRES))(
            np.array(ANGLES)
        )
        np.testing.assert_allclose(float(result), float(expected), atol=ATOL_SCALAR_COMPARISON)

    @pytest.mark.parametrize("circuit_name", ["sptm_circuit", "single_excitation_circuit"])
    def test_torch_backprop_gradient(self, circuit_name):
        def loss(params):
            return qml.QNode(getattr(self, circuit_name), NonInteractingFermionicDevice(wires=N_WIRES))(params)

        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(loss, (params,))

    def test_reject_autograd_tracing_keeps_an_untraced_circuit(self):
        tape = qml.tape.QuantumScript([SptmCompRxRx(np.array(ANGLES), wires=[0, 1])], [qml.expval(qml.Z(0))])
        (tapes,), processing = _reject_autograd_tracing(tape, device_name="nif.qubit")
        assert tapes is tape
        assert processing(["result"]) == "result"
