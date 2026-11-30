import warnings
from typing import Any, Callable

import numpy as np
import pennylane as qml
import pytest
import torch
from pennylane.devices import ExecutionConfig
from pennylane.exceptions import DeviceError, QuantumFunctionError

from matchcake import NonInteractingFermionicDevice
from matchcake.measurements import reduced_state
from matchcake.observables import BatchHamiltonian
from matchcake.operations import (
    CompHH,
    CompRxRx,
    CompRyRy,
    MAngleEmbedding,
    MatchgateOperation,
    Rxx,
    Rzz,
    SingleParticleTransitionMatrixOperation,
    SptmAngleEmbedding,
    SptmCompRxRx,
    SptmCompRyRy,
    SptmCompRzRz,
    fCZ,
    fSWAP,
)
from matchcake.operations.comp_paulis import CompXX
from matchcake.operations.state_preparation import GaussianStatePrep, ProductState

from ...configs import ATOL_MATRIX_COMPARISON, ATOL_SCALAR_COMPARISON, RTOL_MATRIX_COMPARISON

N_WIRES = 4
BATCH_SIZE = 3
ANGLES = np.array([0.3, 0.7, 1.1, -0.4])
BASIS_STATE = np.array([1, 0, 0, 1])


def _matchcake_gates(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    SptmCompRxRx(x[0], x[1], wires=[0, 1])
    SptmCompRyRy(x[2:], wires=[1, 2])
    CompRxRx(x[1], x[3], wires=[2, 3])
    Rxx(x[2], wires=[1, 2])
    SptmCompRzRz(x[:2], wires=[0, 1])
    CompRyRy(x[0], x[3], wires=[0, 1])


def _lists_of_scalars(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    SptmCompRxRx([x[0], x[1]], wires=[0, 1])
    SptmCompRyRy([x[2], x[3]], wires=[1, 2])
    CompRxRx([x[0], x[3]], wires=[2, 3])


def _pennylane_gates(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    qml.SingleExcitation(x[0], wires=[0, 1])
    qml.IsingXX(x[1], wires=[1, 2])
    qml.IsingYY(x[2], wires=[2, 3])
    qml.SingleExcitation(x[3], wires=[1, 2])
    qml.adjoint(qml.IsingXX(x[0] * x[1], wires=[0, 1]))


def _angle_embeddings(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    MAngleEmbedding(x, wires=range(N_WIRES))
    SptmCompRyRy(x[:2], wires=[1, 2])
    SptmAngleEmbedding(2 * x, wires=range(N_WIRES), rotations="X,Y")


def _product_state(x: Any) -> None:
    amplitudes = qml.math.stack([qml.math.cos(x), qml.math.sin(x)], axis=-1)
    ProductState(amplitudes, wires=range(N_WIRES))
    SptmCompRyRy(x[:2], wires=[1, 2])
    CompRxRx(x[2:], wires=[0, 1])


def _contracted_circuit(x: Any) -> None:
    def block(y: Any) -> None:
        SptmCompRxRx(y[:2], wires=[0, 1])
        SptmCompRyRy(y[2:], wires=[1, 2])

    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    SingleParticleTransitionMatrixOperation.from_circuit(block, x)
    CompRxRx(x[:2], wires=[2, 3])


def _matrix_of_a_matchgate(x: Any) -> None:
    cos, sin = qml.math.cos(x[0] / 2), qml.math.sin(x[0] / 2)
    zero = 0.0 * cos + 0j
    matrix = qml.math.stack(
        [
            qml.math.stack([cos + 0j, zero, zero, -1j * sin]),
            qml.math.stack([zero, cos + 0j, -1j * sin, zero]),
            qml.math.stack([zero, -1j * sin, cos + 0j, zero]),
            qml.math.stack([-1j * sin, zero, zero, cos + 0j]),
        ]
    )
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    CompRyRy(x[2:], wires=[0, 1])
    MatchgateOperation(matrix, wires=[0, 1])
    CompRxRx(x[1:3], wires=[1, 2])


def _constant_rzz(x: Any) -> None:
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    CompRxRx(x[:2], wires=[1, 2])
    Rzz(0.0 * x[0] + np.pi, wires=[0, 1])
    CompRyRy(x[2:], wires=[0, 1])


def _constant_matchgates(x: Any) -> None:
    amplitudes = np.stack([np.cos(ANGLES + 0.2), np.sin(ANGLES + 0.2)], axis=-1)
    ProductState(amplitudes, wires=range(N_WIRES))
    fSWAP(wires=[0, 1])
    CompRxRx(x[0], x[1], wires=[1, 2])
    fCZ(wires=[2, 3])
    CompHH(wires=[0, 1])
    MatchgateOperation(np.eye(4), wires=[1, 2])
    CompRyRy(x[2], x[3], wires=[2, 3])
    CompXX(wires=[0, 1])


def _batch_next_to_a_scalar(x: Any) -> None:
    data = np.array([0.1, 0.2, 0.3])
    qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
    CompRxRx(data, x[0], wires=[0, 1])
    SptmCompRyRy(x[1], data, wires=[1, 2])
    SptmCompRxRx(x[2], x[3], wires=[2, 3])


BODIES = {
    "matchcake_gates": _matchcake_gates,
    "lists_of_scalars": _lists_of_scalars,
    "pennylane_gates": _pennylane_gates,
    "angle_embeddings": _angle_embeddings,
    "product_state": _product_state,
    "contracted_circuit": _contracted_circuit,
    "matrix_of_a_matchgate": _matrix_of_a_matchgate,
    "constant_rzz": _constant_rzz,
    "constant_matchgates": _constant_matchgates,
    "batch_next_to_a_scalar": _batch_next_to_a_scalar,
}
MEASUREMENTS = {
    "expval": lambda: qml.expval(qml.Z(0) @ qml.Z(1)),
    "hamiltonian": lambda: qml.expval(0.5 * qml.Z(0) @ qml.Z(1) + 0.3 * qml.X(1) @ qml.X(2) - 0.2 * qml.Z(3)),
    "probs": lambda: qml.probs(wires=[0, 1, 2]),
}


class TestNIFAutograd:
    """The device is differentiated through autograd with vector-Jacobian products computed by torch."""

    @staticmethod
    def make_qnode(body: Callable[[Any], None], measurement: Callable[[], Any], **kwargs: Any) -> qml.QNode:
        def circuit(x):
            body(x)
            return measurement()

        return qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES), **kwargs)

    @classmethod
    def torch_jacobian(cls, body: Callable[[Any], None], measurement: Callable[[], Any], x: np.ndarray) -> np.ndarray:
        qnode = cls.make_qnode(body, measurement)
        return torch.autograd.functional.jacobian(qnode, torch.tensor(x, dtype=torch.float64)).numpy()

    @pytest.mark.parametrize("body_name", list(BODIES))
    @pytest.mark.parametrize("measurement_name", list(MEASUREMENTS))
    def test_jacobian_is_that_of_torch_backpropagation(self, body_name: str, measurement_name: str):
        body, measurement = BODIES[body_name], MEASUREMENTS[measurement_name]
        expected = self.torch_jacobian(body, measurement, ANGLES)

        jacobian = qml.jacobian(self.make_qnode(body, measurement))(qml.numpy.array(ANGLES, requires_grad=True))

        assert np.abs(expected).max() > ATOL_MATRIX_COMPARISON
        np.testing.assert_allclose(jacobian, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("diff_method", ["best", "backprop", "device"])
    def test_every_way_to_ask_for_the_device_derivatives(self, diff_method: str):
        expected = self.torch_jacobian(_matchcake_gates, MEASUREMENTS["expval"], ANGLES)
        qnode = self.make_qnode(_matchcake_gates, MEASUREMENTS["expval"], diff_method=diff_method)

        gradient = qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))

        np.testing.assert_allclose(gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_the_gradient_through_a_complex_matrix_reaches_its_angle(self):
        # the product with respect to a complex parameter follows the convention of autograd
        expected = self.torch_jacobian(_matrix_of_a_matchgate, MEASUREMENTS["hamiltonian"], ANGLES)
        qnode = self.make_qnode(_matrix_of_a_matchgate, MEASUREMENTS["hamiltonian"])

        gradient = qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))

        assert abs(expected[0]) > ATOL_MATRIX_COMPARISON
        np.testing.assert_allclose(gradient[0], expected[0], atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_gradient_of_a_function_of_the_circuit(self):
        qnode = self.make_qnode(_matchcake_gates, MEASUREMENTS["probs"])
        weights = np.linspace(-1.0, 1.0, 8)

        def loss(x):
            return qml.math.sum(weights * qnode(qml.math.sin(x) + x**2) ** 2)

        def torch_loss(x: torch.Tensor) -> torch.Tensor:
            return (torch.from_numpy(weights) * qnode(torch.sin(x) + x**2) ** 2).sum()

        x = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        (expected,) = torch.autograd.grad(torch_loss(x), x)
        gradient = qml.grad(loss)(qml.numpy.array(ANGLES, requires_grad=True))

        np.testing.assert_allclose(gradient, expected.numpy(), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_several_measurements(self):
        def circuit(x):
            _matchcake_gates(x)
            return qml.expval(qml.Z(0) @ qml.Z(1)), qml.probs(wires=[1, 2]), qml.expval(qml.Z(3))

        qnode = qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES))

        def stacked(x):
            first, probabilities, last = qnode(x)
            return qml.math.concatenate([qml.math.reshape(first, (1,)), probabilities, qml.math.reshape(last, (1,))])

        expected = torch.autograd.functional.jacobian(stacked, torch.tensor(ANGLES, dtype=torch.float64)).numpy()
        jacobian = qml.jacobian(stacked)(qml.numpy.array(ANGLES, requires_grad=True))

        np.testing.assert_allclose(jacobian, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_batch_of_parameters(self):
        def body(x):
            qml.BasisState(BASIS_STATE, wires=range(N_WIRES))
            SptmCompRxRx(x[:, 0], x[:, 1], wires=[0, 1])
            CompRyRy(x[:, 2:], wires=[1, 2])
            Rxx(x[:, 0], wires=[2, 3])

        x = np.random.default_rng(0).uniform(-1, 1, (BATCH_SIZE, 4))
        expected = self.torch_jacobian(body, MEASUREMENTS["expval"], x)

        jacobian = qml.jacobian(self.make_qnode(body, MEASUREMENTS["expval"]))(qml.numpy.array(x, requires_grad=True))

        assert jacobian.shape == (BATCH_SIZE, BATCH_SIZE, 4)
        np.testing.assert_allclose(jacobian, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_coefficients_of_the_observable(self):
        def circuit(coefficients):
            _matchcake_gates(ANGLES)
            return qml.expval(qml.Hamiltonian(coefficients, [qml.Z(0) @ qml.Z(1), qml.X(1) @ qml.X(2), qml.Z(3)]))

        qnode = qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES))
        expected = [
            float(self.make_qnode(_matchcake_gates, lambda observable=observable: qml.expval(observable))(ANGLES))
            for observable in [qml.Z(0) @ qml.Z(1), qml.X(1) @ qml.X(2), qml.Z(3)]
        ]

        gradient = qml.grad(qnode)(qml.numpy.array([0.5, 0.3, -0.2], requires_grad=True))

        np.testing.assert_allclose(gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("requires_grad", [True, False])
    def test_results_without_a_gradient_are_those_of_numpy_parameters(self, requires_grad: bool):
        qnode = self.make_qnode(_matchcake_gates, MEASUREMENTS["probs"])
        expected = qnode(ANGLES)

        result = qnode(qml.numpy.array(ANGLES, requires_grad=requires_grad))

        assert type(result) is type(expected)
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=ATOL_SCALAR_COMPARISON)

    @pytest.mark.parametrize("requires_grad", [True, False])
    def test_reduced_state_without_a_gradient_is_an_operation(self, requires_grad: bool):
        qnode = self.make_qnode(_matchcake_gates, lambda: reduced_state(wires=[0, 1]))

        state = qnode(qml.numpy.array(ANGLES, requires_grad=requires_grad))

        assert isinstance(state, GaussianStatePrep)

    def test_batch_hamiltonian_gives_one_value_per_term(self):
        observables = [qml.Z(0) @ qml.Z(1), qml.X(1) @ qml.X(2), qml.Z(3)]

        def circuit(x, coefficients):
            _matchcake_gates(x)
            return qml.expval(BatchHamiltonian(coefficients, observables))

        qnode = qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES))
        coefficients = np.array([0.5, 0.3, -0.2])
        weights = np.array([1.0, -2.0, 0.7])
        x = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        torch_coefficients = torch.tensor(coefficients, requires_grad=True)
        expected_values = qnode(x, torch_coefficients)
        expected = torch.autograd.grad((torch.from_numpy(weights) * expected_values).sum(), [x, torch_coefficients])

        def loss(x, coefficients):
            return qml.math.sum(weights * qnode(x, coefficients))

        arguments = (qml.numpy.array(ANGLES, requires_grad=True), qml.numpy.array(coefficients, requires_grad=True))
        values = qnode(*arguments)
        gradients = qml.grad(loss)(*arguments)

        assert qml.math.shape(values) == (3,)
        np.testing.assert_allclose(np.asarray(values), expected_values.detach().numpy(), atol=ATOL_MATRIX_COMPARISON)
        assert all(np.abs(reference.numpy()).max() > ATOL_MATRIX_COMPARISON for reference in expected)
        for gradient, reference in zip(gradients, expected):
            np.testing.assert_allclose(
                gradient, reference.numpy(), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
            )

    def test_backpropagation_of_a_circuit_with_shots_is_refused(self):
        qnode = qml.set_shots(self.make_qnode(_matchcake_gates, MEASUREMENTS["expval"], diff_method="backprop"), 10)

        with pytest.raises(QuantumFunctionError, match="does not support backprop"):
            qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))

    def test_compute_vjp_of_a_circuit(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        angles = [0.3, 0.7]
        circuit = qml.tape.QuantumScript(
            [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), SptmCompRxRx(*angles, wires=[1, 2])],
            [qml.expval(qml.Z(1)), qml.probs(wires=[1, 2])],
            trainable_params=[1, 2],
        )
        cotangent = (np.array(0.5), np.array([0.1, -0.2, 0.3, 0.4]))

        def loss(x: torch.Tensor) -> torch.Tensor:
            torch_circuit = circuit.bind_new_parameters([x[0], x[1]], [1, 2])
            expval, probabilities = device.execute(torch_circuit)
            return 0.5 * expval + (torch.from_numpy(cotangent[1]) * probabilities).sum()

        x = torch.tensor(angles, dtype=torch.float64, requires_grad=True)
        (expected,) = torch.autograd.grad(loss(x), x)

        vjp = device.compute_vjp(circuit, cotangent, ExecutionConfig(gradient_method="device"))
        results, same_vjp = device.execute_and_compute_vjp(circuit, cotangent)

        assert isinstance(vjp, tuple) and len(vjp) == 2
        assert all(isinstance(product, np.ndarray) and product.shape == () for product in vjp)
        np.testing.assert_allclose(vjp, expected.numpy(), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)
        np.testing.assert_array_equal(same_vjp, vjp)
        assert all(isinstance(result, np.ndarray) for result in results)
        for result, reference in zip(results, device.execute(circuit)):
            np.testing.assert_allclose(result, np.asarray(reference), atol=ATOL_SCALAR_COMPARISON)

    def test_compute_vjp_of_a_batch_of_circuits(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuits = [
            qml.tape.QuantumScript(
                [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), gate], [qml.expval(qml.Z(1))], trainable_params=[1]
            )
            for gate in (SptmCompRxRx(0.3, 0.7, wires=[1, 2]), SptmCompRyRy(1.1, 0.2, wires=[0, 1]))
        ]

        results, vjps = device.execute_and_compute_vjp(circuits, (np.array(1.0), np.array(2.0)))

        assert len(results) == 2 and len(vjps) == 2
        for circuit, result, vjp, scale in zip(circuits, results, vjps, (1.0, 2.0)):
            single_result, single_vjp = device.execute_and_compute_vjp(circuit, np.array(scale))
            np.testing.assert_allclose(result, single_result, atol=ATOL_SCALAR_COMPARISON)
            np.testing.assert_allclose(vjp, single_vjp, atol=ATOL_SCALAR_COMPARISON)
        assert abs(float(vjps[0][0])) > ATOL_MATRIX_COMPARISON

    def test_compute_vjp_of_a_parameter_the_result_does_not_depend_on(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript(
            [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), SptmCompRxRx(0.3, 0.7, wires=[2, 3])],
            [qml.expval(qml.Z(0))],
            trainable_params=[1, 2],
        )

        vjp = device.compute_vjp(circuit, np.array(1.0))

        np.testing.assert_array_equal(vjp, (0.0, 0.0))

    def test_compute_vjp_of_an_integer_parameter(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript(
            [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), SptmCompRxRx(np.array(1), 0.7, wires=[1, 2])],
            [qml.expval(qml.Z(1))],
            trainable_params=[1],
        )
        reference = circuit.bind_new_parameters([1.0], [1])

        vjp = device.compute_vjp(circuit, np.array(1.0))

        assert abs(float(vjp[0])) > ATOL_MATRIX_COMPARISON
        np.testing.assert_allclose(vjp, device.compute_vjp(reference, np.array(1.0)), atol=ATOL_SCALAR_COMPARISON)

    def test_compute_vjp_without_trainable_parameters(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript(
            [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), SptmCompRxRx(0.3, 0.7, wires=[1, 2])],
            [qml.expval(qml.Z(1))],
            trainable_params=[],
        )

        result, vjp = device.execute_and_compute_vjp(circuit, np.array(1.0))

        assert vjp == ()
        np.testing.assert_allclose(result, np.asarray(device.execute(circuit)), atol=ATOL_SCALAR_COMPARISON)

    def test_compute_vjp_of_a_circuit_with_shots_is_refused(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        circuit = qml.tape.QuantumScript(
            [qml.BasisState(BASIS_STATE, wires=range(N_WIRES)), SptmCompRxRx(0.3, 0.7, wires=[1, 2])],
            [qml.expval(qml.Z(1))],
            shots=10,
        )

        with pytest.raises(DeviceError, match="circuit with shots"):
            device.compute_vjp(circuit, np.array(1.0))

    def test_the_device_is_differentiated_by_torch_after_autograd(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)

        def circuit(x):
            _matchcake_gates(x)
            return qml.expval(qml.Z(0) @ qml.Z(1))

        qnode = qml.QNode(circuit, device)
        expected = self.torch_jacobian(_matchcake_gates, MEASUREMENTS["expval"], ANGLES)

        autograd_gradient = qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))
        x = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        (torch_gradient,) = torch.autograd.grad(qnode(x), x)

        np.testing.assert_allclose(
            autograd_gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            torch_gradient.numpy(), expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("shots", [None, 20])
    @pytest.mark.parametrize("body_name", ["matchcake_gates", "product_state"])
    def test_circuit_with_pennylane_numpy_parameters_does_not_warn(self, body_name: str, shots: Any):
        qnode = qml.set_shots(self.make_qnode(BODIES[body_name], MEASUREMENTS["probs"]), shots=shots)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            probabilities = qnode(qml.numpy.array(ANGLES, requires_grad=False))
        np.testing.assert_allclose(np.sum(np.asarray(probabilities)), 1.0, atol=ATOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("body_name", ["matchcake_gates", "product_state", "matrix_of_a_matchgate"])
    def test_gradient_through_autograd_does_not_warn(self, body_name: str):
        qnode = self.make_qnode(BODIES[body_name], MEASUREMENTS["expval"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gradient = qml.grad(qnode)(qml.numpy.array(ANGLES, requires_grad=True))
        expected = self.torch_jacobian(BODIES[body_name], MEASUREMENTS["expval"], ANGLES)
        np.testing.assert_allclose(gradient, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_reduced_state_with_pennylane_numpy_parameters_does_not_warn(self):
        # the displacement vector of a superposed state is evolved next to the covariance matrix
        def circuit(x):
            _product_state(x)
            SptmCompRxRx(x[0], x[1], wires=[0, 1])
            return reduced_state(wires=[0, 1])

        qnode = qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            state = qnode(qml.numpy.array(ANGLES, requires_grad=False))
        expected = qnode(ANGLES)
        np.testing.assert_allclose(
            np.asarray(state.covariance_matrix), np.asarray(expected.covariance_matrix), atol=ATOL_MATRIX_COMPARISON
        )
