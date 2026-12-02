from typing import Callable

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake import NIFDevice
from matchcake.operations import CompRzRz

from ...configs import ATOL_SCALAR_COMPARISON, RTOL_SCALAR_COMPARISON

N_QUBITS = 4

# Separates double precision from a python coefficient rounded through float32, an error of about 1e-8.
DOUBLE_PRECISION_ATOL = 1e-12


class TestNifNonPauliObservables:
    @staticmethod
    def expectation(device: qml.devices.Device, observable: qml.operation.Operator, angle=0.4):
        """``<observable>`` after a matchgate circuit, through a torch QNode on ``device``.

        :param device: The device.
        :param observable: The observable.
        :param angle: Angle of the first rotation.
        :return: The expectation value.
        """

        @qml.qnode(device, interface="torch")
        def run():
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_QUBITS))
            qml.IsingXX(angle, wires=[0, 1])
            qml.IsingYY(0.3, wires=[1, 2])
            CompRzRz(np.array([0.6, 0.2]), wires=[1, 2])
            qml.IsingXY(0.5, wires=[1, 2])
            return qml.expval(observable)

        return run()

    @pytest.mark.parametrize(
        "make_observable",
        [
            lambda: qml.Hadamard(2),
            lambda: 0.5 * qml.Hermitian(np.diag([1.0, -1.0]), wires=0),
            lambda: qml.Projector([0], wires=[2]) @ qml.Z(1),
            lambda: qml.Projector([0, 1], wires=[1, 2]) @ qml.X(0) @ qml.X(3),
            lambda: qml.adjoint(qml.Projector([1], wires=[0]) + qml.Z(3)),
            lambda: (qml.Z(0) + qml.Projector([1], wires=[0])) ** 2,
            lambda: qml.Hamiltonian([0.5, 1.0], [qml.Z(0) + 0.5 * qml.Projector([0], wires=[1]), qml.Z(3)]),
            lambda: qml.Hamiltonian([0.5, 0.3], [0.5 * qml.Projector([0], wires=[1]), qml.X(1) @ qml.X(2)]),
            lambda: 2.0 * qml.Hamiltonian([0.5, 0.3], [qml.Hadamard(1), qml.X(1) @ qml.X(2)]),
            lambda: qml.Hermitian(np.array([[0.3, 0.2], [0.2, -0.5]]), wires=1) @ qml.Hadamard(2) + qml.Z(0),
            lambda: qml.Z(0) + qml.Hadamard(1) - qml.Hadamard(1),
            lambda: qml.Projector(np.array([1.0, 1.0j]) / np.sqrt(2), wires=[0]),
            lambda: qml.Z(1) + qml.Projector(np.array([1.0, 1.0j]) / np.sqrt(2), wires=[0]),
            lambda: qml.Hamiltonian(
                [0.5, 1.0], [0.5 * qml.Projector(np.array([1.0, 1.0]) / np.sqrt(2), [0]), qml.Z(3)]
            ),
            lambda: qml.Hamiltonian([1.0, 0.0], [qml.Projector([1], wires=[0]), qml.X(0)]) ** 2,
            lambda: qml.adjoint(qml.Hamiltonian([1.0, 0.0], [qml.Hadamard(1), qml.X(0)])),
        ],
    )
    def test_an_observable_with_a_non_pauli_part_matches_default_qubit(
        self, make_observable: Callable[[], qml.operation.Operator]
    ) -> None:
        expected = self.expectation(qml.device("default.qubit", wires=N_QUBITS), make_observable())
        actual = self.expectation(NIFDevice(wires=N_QUBITS), make_observable())
        np.testing.assert_allclose(
            qml.math.to_numpy(actual),
            qml.math.to_numpy(expected),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_a_projector_weight_raised_in_place_from_zero_changes_the_value(self) -> None:
        weight = torch.tensor(0.0, dtype=torch.float64)
        term = qml.Z(0) + qml.s_prod(weight, qml.Projector([0], wires=[1]))
        observable = qml.Hamiltonian([0.5, 1.0], [term, qml.Z(3)])
        device = NIFDevice(wires=N_QUBITS)
        before = qml.math.to_numpy(self.expectation(device, observable))
        with torch.no_grad():
            weight += 0.5
        after = qml.math.to_numpy(self.expectation(device, observable))
        expected = self.expectation(qml.device("default.qubit", wires=N_QUBITS), observable)
        assert abs(after - before) > ATOL_SCALAR_COMPARISON
        np.testing.assert_allclose(
            after, np.real(qml.math.to_numpy(expected)), atol=ATOL_SCALAR_COMPARISON, rtol=RTOL_SCALAR_COMPARISON
        )

    def test_a_trainable_weight_and_angle_get_their_gradients_through_a_non_pauli_part(self) -> None:
        def gradients(device: qml.devices.Device):
            weight = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
            angle = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
            observable = qml.s_prod(weight, qml.Projector([0], wires=[2]) @ qml.Z(1)) + qml.Hadamard(0)
            value = self.expectation(device, observable, angle)
            return torch.autograd.grad(torch.real(value), [weight, angle])

        expected = gradients(qml.device("default.qubit", wires=N_QUBITS))
        actual = gradients(NIFDevice(wires=N_QUBITS))
        for actual_gradient, expected_gradient in zip(actual, expected):
            assert abs(float(expected_gradient)) > ATOL_SCALAR_COMPARISON
            np.testing.assert_allclose(
                float(actual_gradient),
                float(expected_gradient),
                atol=ATOL_SCALAR_COMPARISON,
                rtol=RTOL_SCALAR_COMPARISON,
            )

    @pytest.mark.parametrize(
        "make_observable",
        [
            lambda matrix: qml.Hermitian(matrix, wires=[1, 2]) @ qml.Z(3),
            lambda matrix: qml.Hamiltonian([0.7, 0.3], [qml.Hermitian(matrix, wires=[1, 2]) @ qml.Z(3), qml.Z(0)]),
        ],
    )
    def test_a_trainable_matrix_inside_a_product_gets_the_gradient_of_its_zero_entries(
        self, make_observable: Callable[..., qml.operation.Operator]
    ) -> None:
        """The observable is linear in the matrix, so its derivative along a symmetric direction is its
        change from the zero matrix to that direction, which ``default.qubit`` evaluates."""
        matrix = torch.diag(torch.tensor([0.3, -0.2, 0.5, 0.1], dtype=torch.float64)).requires_grad_()
        value = self.expectation(NIFDevice(wires=N_QUBITS), make_observable(matrix))
        (gradient,) = torch.autograd.grad(torch.real(value), [matrix])
        reference = qml.device("default.qubit", wires=N_QUBITS)
        offset = float(torch.real(self.expectation(reference, make_observable(np.zeros((4, 4))))))
        derivatives = []
        for row, column in [(0, 3), (1, 2)]:
            direction = np.zeros((4, 4))
            direction[row, column] = direction[column, row] = 1.0
            expected = float(torch.real(self.expectation(reference, make_observable(direction)))) - offset
            derivatives.append(expected)
            np.testing.assert_allclose(
                float(gradient[row, column] + gradient[column, row]),
                expected,
                atol=ATOL_SCALAR_COMPARISON,
                rtol=RTOL_SCALAR_COMPARISON,
            )
        assert max(abs(derivative) for derivative in derivatives) > ATOL_SCALAR_COMPARISON

    def test_a_hamiltonian_of_terms_reducing_to_the_identity_keeps_double_precision(self) -> None:
        observable = qml.Hamiltonian([0.3], [qml.Hadamard(1) @ qml.Hadamard(1)])
        value = float(self.expectation(NIFDevice(wires=N_QUBITS), observable))
        np.testing.assert_allclose(value, 0.3, atol=DOUBLE_PRECISION_ATOL, rtol=0)

    @pytest.mark.parametrize(
        "make_observable",
        [
            lambda: qml.Z(0) + qml.Projector([0], wires=[1]),
            lambda: 0.7 * qml.Z(0) + 0.5 * qml.Projector([0], wires=[1]) + 0.2 * qml.Identity(2),
            lambda: qml.Z(0) @ qml.Projector([0], wires=[1]),
            lambda: 0.5 * qml.Projector([0, 1], wires=[1, 2]),
            lambda: qml.Hamiltonian([0.5, 0.2], [qml.Projector([0], wires=[1]), qml.Hadamard(0)]),
            lambda: qml.Hamiltonian([0.5, 1.0], [qml.Z(0) + 0.5 * qml.Projector([0], wires=[1]), qml.Z(3)]),
        ],
    )
    def test_a_direct_evaluation_of_an_observable_with_a_non_pauli_part_matches_default_qubit(
        self, make_observable: Callable[[], qml.operation.Operator]
    ) -> None:
        device = NIFDevice(wires=N_QUBITS)
        device.apply(
            [
                qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_QUBITS)),
                qml.IsingXX(0.4, wires=[0, 1]),
                qml.IsingYY(0.3, wires=[1, 2]),
                CompRzRz(np.array([0.6, 0.2]), wires=[1, 2]),
                qml.IsingXY(0.5, wires=[1, 2]),
            ]
        )
        expected = self.expectation(qml.device("default.qubit", wires=N_QUBITS), make_observable())
        np.testing.assert_allclose(
            qml.math.to_numpy(device.exact_expval(make_observable())),
            qml.math.to_numpy(expected),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_a_direct_evaluation_differentiates_the_weights_of_an_observable_with_a_non_pauli_part(self) -> None:
        weights = torch.tensor([0.7, 0.5], dtype=torch.float64, requires_grad=True)
        device = NIFDevice(wires=N_QUBITS)
        device.apply([qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_QUBITS)), qml.IsingXX(0.4, wires=[0, 1])])
        value = device.exact_expval(weights[0] * qml.Z(0) + weights[1] * qml.Projector([0], wires=[1]))
        (gradient,) = torch.autograd.grad(value, [weights])
        expected = [float(device.exact_expval(qml.Z(0))), float(device.exact_expval(qml.Projector([0], wires=[1])))]
        np.testing.assert_allclose(gradient.numpy(), expected, atol=ATOL_SCALAR_COMPARISON, rtol=RTOL_SCALAR_COMPARISON)
        assert min(abs(term) for term in expected) > ATOL_SCALAR_COMPARISON
