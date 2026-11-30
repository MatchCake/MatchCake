import warnings
from typing import Any, Callable, List

import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.devices import ExecutionConfig
from pennylane.exceptions import DecompositionUndefinedError, DeviceError

from matchcake import NonInteractingFermionicDevice
from matchcake.operations import (
    CompRxRx,
    CompRyRy,
    CompRzRz,
    MAngleEmbedding,
    MatchgateOperation,
    Rxx,
    Rzz,
    SingleParticleTransitionMatrixOperation,
    SptmCompRxRx,
    SptmCompRyRy,
    SptmCompRzRz,
)

from ...configs import (
    ATOL_APPROX_COMPARISON,
    ATOL_MATRIX_COMPARISON,
    ATOL_SCALAR_COMPARISON,
    RTOL_APPROX_COMPARISON,
    RTOL_MATRIX_COMPARISON,
)

N_WIRES = 4
N_SHOTS = 40_000
ANGLES = [0.3, 1.1]
CIRCUIT_ANGLES = np.array([0.3, 0.7, 1.1, -0.4])
BASIS_STATE = np.array([1, 0, 0, 1])
HADAMARD_NAMES = ["hadamard", "reversed-hadamard", "direct-hadamard", "reversed-direct-hadamard"]
SUPPORTED_TRANSFORM_NAMES = ["parameter-shift", "finite-diff", "spsa"]
SUPPORTED_TRANSFORMS = [qml.gradients.param_shift, qml.gradients.finite_diff, qml.gradients.spsa_grad]
OTHER_LIBRARY_INTERFACES = ["autograd", "jax", "jax-jit", "tf"]
TWO_ANGLE_GATES = {
    "SptmCompRxRx": SptmCompRxRx,
    "SptmCompRyRy": SptmCompRyRy,
    "SptmCompRzRz": SptmCompRzRz,
    "CompRxRx": CompRxRx,
    "CompRyRy": CompRyRy,
    "CompRzRz": CompRzRz,
}


def _two_angle_gates(gate_class: Any) -> Callable[[Any], None]:
    def body(x: Any) -> None:
        qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
        CompRxRx(0.4, 0.9, wires=[1, 2])
        gate_class(x[0], x[1], wires=[0, 1])
        gate_class(x[2:], wires=[1, 2])
        CompRyRy(0.6, 0.2, wires=[2, 3])
        gate_class(x[1], x[3], wires=[2, 3])

    return body


def _other_gates(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    Rxx(x[0], wires=[0, 1])
    qml.SingleExcitation(x[1], wires=[1, 2])
    MAngleEmbedding(x[2:], wires=[2, 3])
    Rxx(x[1] * x[2], wires=[1, 2])
    qml.IsingYY(x[3], wires=[0, 1])


BODIES = {
    **{name: _two_angle_gates(gate_class) for name, gate_class in TWO_ANGLE_GATES.items()},
    "others": _other_gates,
}


def _transition_matrix_gate(weights: torch.Tensor) -> None:
    rows, columns = torch.triu_indices(4, 4, 1)
    upper = torch.zeros(4, 4, dtype=weights.dtype).index_put((rows, columns), weights)
    SingleParticleTransitionMatrixOperation(torch.linalg.matrix_exp(upper - upper.T), wires=[1, 2])


def _matchgate_matrix_gate(weights: torch.Tensor) -> None:
    MatchgateOperation(Rxx.compute_matrix(weights[0]), wires=[1, 2])
    CompRxRx(weights[1], weights[2], wires=[1, 2])


def _rzz_gate(weights: torch.Tensor) -> None:
    Rzz(torch.pi + 0 * weights[0], wires=[1, 2])
    CompRxRx(weights[1], weights[2], wires=[1, 2])


GATES_WITHOUT_GRADIENT_RECIPE = {
    "SingleParticleTransitionMatrixOperation": (SingleParticleTransitionMatrixOperation, _transition_matrix_gate),
    "MatchgateOperation": (MatchgateOperation, _matchgate_matrix_gate),
    "Rzz": (Rzz, _rzz_gate),
}


class _CircuitModule(torch.nn.Module):
    def __init__(self, gate: Callable[[torch.Tensor], None]):
        super().__init__()
        self.gate = gate
        self.weights = torch.nn.Parameter(torch.tensor([0.3, 0.7, 1.1, -0.4, 0.5, 0.9], dtype=torch.float64))
        self.qnode = qml.QNode(
            self.circuit, NonInteractingFermionicDevice(wires=N_WIRES), interface="torch", diff_method="backprop"
        )

    def circuit(self, weights: torch.Tensor) -> Any:
        qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
        self.gate(weights)
        CompRyRy(weights[3], weights[4], wires=[0, 1])
        return qml.expval(qml.PauliZ(1) @ qml.PauliZ(2))

    def forward(self) -> torch.Tensor:
        return self.qnode(self.weights)


class TestNIFDifferentiationMethods:
    """The device is differentiated by backpropagation, by its own products and by the gradient transforms."""

    @staticmethod
    def measurement() -> Any:
        return qml.expval(0.5 * qml.Z(0) @ qml.Z(1) + 0.3 * qml.X(1) @ qml.X(2) - 0.2 * qml.Z(3))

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

    @staticmethod
    def traced_circuit(shots: Any = None) -> qml.tape.QuantumScript:
        boxes: List[Any] = []

        def record(x):
            boxes.append(x)
            return x

        qml.grad(record)(qml.numpy.array(0.3, requires_grad=True))
        return qml.tape.QuantumScript([qml.RX(boxes[0], 0)], [qml.expval(qml.Z(0))], shots=shots)

    @classmethod
    def make_qnode(cls, body: Callable[[Any], None], **kwargs: Any) -> qml.QNode:
        def circuit(x):
            body(x)
            return cls.measurement()

        return qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES), **kwargs)

    @classmethod
    def backprop_gradient(cls, body: Callable[[Any], None]) -> np.ndarray:
        x = torch.tensor(CIRCUIT_ANGLES, dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(cls.make_qnode(body)(x), x)
        return gradient.numpy()

    @classmethod
    def gradient(cls, qnode: qml.QNode, interface: str) -> np.ndarray:
        if interface == "torch":
            x = torch.tensor(CIRCUIT_ANGLES, dtype=torch.float64, requires_grad=True)
            (gradient,) = torch.autograd.grad(qnode(x), x)
            return gradient.numpy()
        return np.asarray(qml.grad(qnode)(qml.numpy.array(CIRCUIT_ANGLES, requires_grad=True)))

    def test_setup_execution_config_without_a_config(self):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config()
        assert config.gradient_method == "backprop"

    @pytest.mark.parametrize("gradient_method", [None, "best", "backprop"])
    @pytest.mark.parametrize("interface", [None, "numpy", "torch", "auto"])
    def test_setup_execution_config_chooses_backprop_for_torch(self, gradient_method, interface):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method=gradient_method, interface=interface)
        )
        assert config.gradient_method == "backprop"
        assert not config.use_device_jacobian_product

    @pytest.mark.parametrize("gradient_method", ["best", "backprop", "device"])
    @pytest.mark.parametrize("interface", OTHER_LIBRARY_INTERFACES)
    def test_setup_execution_config_chooses_the_device_for_another_library(self, gradient_method, interface):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method=gradient_method, interface=interface)
        )
        assert config.gradient_method == "device"
        assert config.use_device_gradient is True
        assert config.use_device_jacobian_product is True
        assert config.grad_on_execution is False

    def test_setup_execution_config_without_gradient_keeps_the_parameters_as_they_are(self):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method=None, interface="autograd")
        )
        assert config.gradient_method == "backprop"

    @pytest.mark.parametrize("interface", [None, "numpy", "torch", "auto"])
    def test_setup_execution_config_uses_the_device_when_asked(self, interface):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method="device", interface=interface)
        )
        assert config.gradient_method == "device"
        assert config.use_device_jacobian_product is True

    def test_setup_execution_config_keeps_the_device_method_it_does_not_support(self):
        with_shots = qml.tape.QuantumScript([qml.X(0)], [qml.expval(qml.Z(0))], shots=10)
        config = ExecutionConfig(gradient_method="device", interface="torch")
        assert NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(config, with_shots) is config

    def test_setup_execution_config_with_shots_and_another_library(self):
        config = NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(
            ExecutionConfig(gradient_method="best", interface="autograd"), self.traced_circuit(shots=10)
        )
        assert config.gradient_method == "backprop"

    @pytest.mark.parametrize("gradient_method", SUPPORTED_TRANSFORM_NAMES + SUPPORTED_TRANSFORMS + ["adjoint"])
    @pytest.mark.parametrize("interface", ["torch", "autograd"])
    def test_setup_execution_config_keeps_the_gradient_transforms(self, gradient_method, interface):
        config = ExecutionConfig(gradient_method=gradient_method, interface=interface)
        assert NonInteractingFermionicDevice(wires=N_WIRES).setup_execution_config(config) is config

    @pytest.mark.parametrize("gradient_method", HADAMARD_NAMES + [qml.gradients.hadamard_grad])
    def test_setup_execution_config_rejects_the_hadamard_gradients(self, gradient_method):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        with pytest.raises(DeviceError, match="nif.qubit does not support .*hadamard.* gradients"):
            device.setup_execution_config(ExecutionConfig(gradient_method=gradient_method))

    @pytest.mark.parametrize("diff_method", HADAMARD_NAMES)
    @pytest.mark.parametrize("interface", ["torch", "autograd"])
    def test_qnode_with_a_hadamard_gradient_raises(self, diff_method, interface):
        params = torch.tensor(ANGLES, dtype=torch.float64) if interface == "torch" else np.array(ANGLES)
        qnode = qml.QNode(
            self.sptm_circuit,
            NonInteractingFermionicDevice(wires=N_WIRES),
            interface=interface,
            diff_method=diff_method,
        )
        with pytest.raises(DeviceError, match="does not support hadamard_grad gradients"):
            qnode(params)

    @pytest.mark.parametrize("gradient_method", ["backprop", "best"])
    @pytest.mark.parametrize("interface", [None, "numpy", "torch", "auto"])
    @pytest.mark.parametrize("shots", [None, 10])
    def test_supports_backprop_for_torch(self, gradient_method, interface, shots):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript([qml.X(0)], [qml.sample(wires=[0])], shots=shots)
        config = ExecutionConfig(gradient_method=gradient_method, interface=interface)
        assert device.supports_derivatives(config, circuit) is True
        assert device.supports_derivatives(config) is True
        assert device.supports_vjp(config, circuit) is False

    def test_supports_derivatives_without_a_config(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        assert device.supports_derivatives() is True
        assert device.supports_vjp() is False

    @pytest.mark.parametrize("gradient_method", ["backprop", "best", "device"])
    @pytest.mark.parametrize("interface", OTHER_LIBRARY_INTERFACES)
    def test_supports_its_own_derivatives_for_another_library(self, gradient_method, interface):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        analytic, with_shots = self.traced_circuit(), self.traced_circuit(shots=10)
        config = ExecutionConfig(gradient_method=gradient_method, interface=interface)
        second_order = ExecutionConfig(gradient_method=gradient_method, interface=interface, derivative_order=2)

        assert device.supports_derivatives(config, analytic) is True
        assert device.supports_derivatives(config) is True
        assert device.supports_derivatives(config, with_shots) is False
        assert device.supports_derivatives(second_order, analytic) is False
        assert device.setup_execution_config(config, analytic).gradient_method == "device"

    @pytest.mark.parametrize("gradient_method", ["backprop", "best"])
    @pytest.mark.parametrize("shots", [None, 10])
    def test_a_circuit_that_is_not_traced_keeps_backprop_whatever_the_interface(self, gradient_method, shots):
        # nothing is differentiated, so the results of the device are returned as they are
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript(
            [qml.RX(qml.numpy.array(0.3, requires_grad=True), 0)], [qml.expval(qml.Z(0))], shots=shots
        )
        config = ExecutionConfig(gradient_method=gradient_method, interface="autograd")

        assert device.supports_derivatives(config, circuit) is True
        assert device.setup_execution_config(config, circuit).gradient_method == "backprop"

    def test_supports_vjp_for_the_device_method_without_shots(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        analytic = qml.tape.QuantumScript([qml.X(0)], [qml.expval(qml.Z(0))])
        with_shots = qml.tape.QuantumScript([qml.X(0)], [qml.expval(qml.Z(0))], shots=10)
        config = ExecutionConfig(gradient_method="device", interface="autograd")

        assert device.supports_vjp(config, analytic) is True
        assert device.supports_vjp(config) is True
        assert device.supports_vjp(config, with_shots) is False
        assert device.supports_vjp(ExecutionConfig(gradient_method="backprop"), analytic) is False

    @pytest.mark.parametrize("gradient_method", ["adjoint", "device", "parameter-shift", "finite-diff"])
    def test_does_not_support_other_gradient_methods(self, gradient_method):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript([qml.X(0)], [qml.sample(wires=[0])], shots=10)
        assert device.supports_derivatives(ExecutionConfig(gradient_method=gradient_method), circuit) is False

    @pytest.mark.parametrize("interface", [None, "torch", "autograd"])
    def test_supports_the_device_method_for_an_analytic_circuit(self, interface):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        analytic = qml.tape.QuantumScript([qml.X(0)], [qml.expval(qml.Z(0))])
        config = ExecutionConfig(gradient_method="device", interface=interface)
        assert device.supports_derivatives(config, analytic) is True
        assert device.supports_derivatives(config) is True

    def test_device_method_with_torch_gives_the_gradient_of_backpropagation(self):
        expected = self.backprop_gradient(BODIES["SptmCompRxRx"])

        gradient = self.gradient(self.make_qnode(BODIES["SptmCompRxRx"], diff_method="device"), "torch")

        np.testing.assert_allclose(gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("body_name", list(BODIES))
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "finite-diff"])
    @pytest.mark.parametrize("interface", ["torch", "autograd"])
    def test_gradient_transform_gives_the_gradient_of_backpropagation(self, body_name, diff_method, interface):
        expected = self.backprop_gradient(BODIES[body_name])
        atol = ATOL_MATRIX_COMPARISON if diff_method == "parameter-shift" else ATOL_APPROX_COMPARISON

        gradient = self.gradient(self.make_qnode(BODIES[body_name], diff_method=diff_method), interface)

        assert gradient.shape == CIRCUIT_ANGLES.shape
        assert np.abs(expected).max() > ATOL_APPROX_COMPARISON
        np.testing.assert_allclose(gradient, expected, atol=atol, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("gate_name", list(TWO_ANGLE_GATES))
    def test_finite_differences_give_one_derivative_per_angle(self, gate_name):
        # each angle is shifted on its own: the two derivatives are not summed into one number
        def circuit(params):
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
            TWO_ANGLE_GATES[gate_name](params, wires=[1, 2])
            return qml.expval(qml.Z(1) + 0.5 * qml.Z(2))

        device = NonInteractingFermionicDevice(wires=N_WIRES)
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        (expected,) = torch.autograd.grad(qml.QNode(circuit, device)(params), params)
        qnode = qml.QNode(circuit, device, diff_method="finite-diff")

        gradient = qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        (torch_gradient,) = torch.autograd.grad(qnode(params), params)

        assert np.shape(gradient) == (2,)
        np.testing.assert_allclose(gradient, expected.numpy(), atol=ATOL_APPROX_COMPARISON)
        np.testing.assert_allclose(torch_gradient.numpy(), expected.numpy(), atol=ATOL_APPROX_COMPARISON)

    @pytest.mark.parametrize("interface", ["torch", "autograd"])
    def test_spsa_gradient_runs(self, interface):
        qnode = self.make_qnode(BODIES["SptmCompRxRx"], diff_method="spsa")

        gradient = self.gradient(qnode, interface)

        assert gradient.shape == CIRCUIT_ANGLES.shape
        assert np.all(np.isfinite(gradient))

    @pytest.mark.parametrize("transform", [qml.gradients.param_shift, qml.gradients.finite_diff])
    def test_gradient_transform_applied_to_a_qnode(self, transform):
        expected = self.backprop_gradient(BODIES["SptmCompRxRx"])
        atol = ATOL_MATRIX_COMPARISON if transform is qml.gradients.param_shift else ATOL_APPROX_COMPARISON

        gradient = transform(self.make_qnode(BODIES["SptmCompRxRx"]))(
            qml.numpy.array(CIRCUIT_ANGLES, requires_grad=True)
        )

        np.testing.assert_allclose(gradient, expected, atol=atol, rtol=RTOL_MATRIX_COMPARISON)

    def test_parameter_shift_gives_the_second_derivatives(self):
        body = BODIES["SptmCompRxRx"]
        expected = torch.autograd.functional.hessian(
            self.make_qnode(body), torch.tensor(CIRCUIT_ANGLES, dtype=torch.float64)
        ).numpy()
        qnode = self.make_qnode(body, diff_method="parameter-shift", max_diff=2)

        hessian = qml.jacobian(qml.grad(qnode))(qml.numpy.array(CIRCUIT_ANGLES, requires_grad=True))

        assert np.abs(expected).max() > ATOL_APPROX_COMPARISON
        np.testing.assert_allclose(hessian, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_second_derivatives_through_autograd_fall_back_on_parameter_shift(self):
        body = BODIES["CompRyRy"]
        expected = torch.autograd.functional.hessian(
            self.make_qnode(body), torch.tensor(CIRCUIT_ANGLES, dtype=torch.float64)
        ).numpy()
        qnode = self.make_qnode(body, max_diff=2)

        hessian = qml.jacobian(qml.grad(qnode))(qml.numpy.array(CIRCUIT_ANGLES, requires_grad=True))

        assert np.abs(expected).max() > ATOL_APPROX_COMPARISON
        np.testing.assert_allclose(hessian, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("diff_method", ["best", "parameter-shift"])
    def test_autograd_gradient_with_shots_uses_parameter_shift(self, diff_method):
        body = BODIES["SptmCompRxRx"]
        expected = self.backprop_gradient(body)
        qnode = qml.set_shots(self.make_qnode(body, diff_method=diff_method), N_SHOTS)

        gradient = self.gradient(qnode, "autograd")

        np.testing.assert_allclose(gradient, expected, atol=2 * ATOL_APPROX_COMPARISON)

    def test_torch_gradient_with_shots_by_parameter_shift(self):
        body = BODIES["SptmCompRxRx"]
        expected = self.backprop_gradient(body)
        qnode = qml.set_shots(self.make_qnode(body, diff_method="parameter-shift"), N_SHOTS)

        gradient = self.gradient(qnode, "torch")

        np.testing.assert_allclose(gradient, expected, atol=2 * ATOL_APPROX_COMPARISON)

    @pytest.mark.parametrize("interface", ["torch", "autograd"])
    def test_matrix_parameter_is_refused_by_a_gradient_transform(self, interface):
        def circuit(x):
            qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
            SingleParticleTransitionMatrixOperation(SptmCompRxRx.compute_sptm(x[:2]), wires=[0, 1])
            return qml.expval(qml.Z(0))

        qnode = qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES), diff_method="finite-diff")
        # PennyLane decomposes the operation to look for parameters it can shift, and finds none
        error, message = {
            "torch": (RuntimeError, "requires grad"),
            "autograd": (DecompositionUndefinedError, "traced outside torch"),
        }[interface]

        with warnings.catch_warnings():
            # PennyLane says so itself when it decomposes the trainable matrix, before it fails
            warnings.filterwarnings("ignore", "The two-qubit decomposition may not be differentiable", RuntimeWarning)
            with pytest.raises(error, match=message):
                self.gradient(qnode, interface)

    def test_qnode_with_a_gradient_transform_can_be_inspected(self):
        qnode = self.make_qnode(BODIES["SptmCompRxRx"], diff_method="parameter-shift")
        params = qml.numpy.array(CIRCUIT_ANGLES, requires_grad=True)

        assert "SptmCompRxRx" in qml.draw(qnode)(params)
        assert qml.specs(qnode)(params) is not None
        for level in ("gradient", "device"):
            tapes, _ = qml.workflow.construct_batch(qnode, level=level)(params)
            assert len(tapes) >= 1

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

    @pytest.mark.parametrize("gate_name", list(GATES_WITHOUT_GRADIENT_RECIPE))
    def test_gate_without_gradient_recipe_is_differentiated_by_torch_in_a_module(self, gate_name):
        gate_class, gate = GATES_WITHOUT_GRADIENT_RECIPE[gate_name]
        assert gate_class.grad_method is None
        module = _CircuitModule(gate)
        module().backward()
        gradient = module.weights.grad
        assert gradient is not None
        assert torch.any(torch.abs(gradient) > ATOL_SCALAR_COMPARISON)
        assert torch.autograd.gradcheck(lambda weights: module.qnode(weights), (module.weights,))
