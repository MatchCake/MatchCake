from typing import Callable, List

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake import BatchHamiltonian, NIFDevice

from ...configs import ATOL_SCALAR_COMPARISON, RTOL_SCALAR_COMPARISON

LABELS = [["a", "b", "c", "d"], ["a", 1, "c", 3], ["q3", "q2", "q1", "q0"], ["a", 2.5, "c", "d"]]


class TestNifWireLabels:
    @staticmethod
    def run(device: qml.devices.Device, wires: List, measure: Callable, angle=0.4):
        """The result of ``measure`` after a matchgate circuit on labelled wires, through a torch QNode.

        :param device: The device.
        :param wires: The wire labels, in the device wire order.
        :param measure: Function of the wire labels returning the measurement.
        :param angle: Angle of the first rotation.
        :return: The result.
        """

        @qml.qnode(device, interface="torch")
        def circuit():
            qml.BasisState(np.array([0, 1, 0, 1]), wires=wires)
            qml.IsingXX(angle, wires=wires[:2])
            qml.IsingXY(0.7, wires=wires[1:3])
            qml.IsingYY(0.3, wires=wires[2:4])
            return measure(wires)

        return circuit()

    @pytest.mark.parametrize("wires", LABELS)
    @pytest.mark.parametrize(
        "measure",
        [
            lambda wires: qml.expval(qml.Z(wires[0])),
            lambda wires: qml.expval(qml.Z(wires[0]) @ qml.Z(wires[2])),
            lambda wires: qml.expval(0.3 * qml.X(wires[1]) @ qml.X(wires[2]) + 0.5 * qml.Z(wires[3])),
            lambda wires: qml.expval(qml.Projector([0, 1], wires=[wires[1], wires[3]])),
            lambda wires: qml.expval(qml.Z(wires[0]) + qml.Projector([1], wires=[wires[2]])),
            lambda wires: qml.probs(wires=[wires[1], wires[3]]),
            lambda wires: qml.probs(wires=[wires[2], wires[0]]),
            lambda wires: qml.probs(),
        ],
    )
    def test_a_circuit_on_labelled_wires_matches_default_qubit(self, wires: List, measure: Callable) -> None:
        expected = self.run(qml.device("default.qubit", wires=wires), wires, measure)
        actual = self.run(NIFDevice(wires=wires), wires, measure)
        np.testing.assert_allclose(
            qml.math.to_numpy(actual),
            qml.math.to_numpy(expected),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_a_circuit_on_labelled_wires_is_differentiated(self) -> None:
        wires = LABELS[0]
        gradients = []
        for device in (qml.device("default.qubit", wires=wires), NIFDevice(wires=wires)):
            angle = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
            value = self.run(device, wires, lambda labels: qml.expval(qml.Z(labels[0]) @ qml.Z(labels[2])), angle)
            gradients.append(float(torch.autograd.grad(value, [angle])[0]))
        np.testing.assert_allclose(gradients[1], gradients[0], atol=ATOL_SCALAR_COMPARISON, rtol=RTOL_SCALAR_COMPARISON)
        assert abs(gradients[0]) > ATOL_SCALAR_COMPARISON

    def test_samples_on_labelled_wires_follow_the_wire_order_of_the_measurement(self) -> None:
        wires = LABELS[0]

        @qml.qnode(NIFDevice(wires=wires, shots=20), interface="torch")
        def circuit():
            qml.BasisState(np.array([0, 1, 1, 0]), wires=wires)
            qml.IsingXX(np.pi, wires=wires[:2])
            return qml.sample(wires=[wires[0], wires[3], wires[1]])

        np.testing.assert_array_equal(qml.math.to_numpy(circuit()), np.tile([1, 0, 0], (20, 1)))

    def test_the_wires_of_a_device_with_labels_are_their_positions(self) -> None:
        assert NIFDevice(wires=LABELS[0]).wires == qml.wires.Wires(range(4))

    @pytest.mark.parametrize("wires", [4, range(4), [0, 1, 2, 3], [1, 2, 3, 4], np.arange(4)])
    def test_integer_wires_are_kept_as_given(self, wires) -> None:
        device = NIFDevice(wires=wires)
        assert device.wires == qml.wires.Wires(range(wires) if isinstance(wires, int) else wires)
        assert len(device.preprocess_transforms()) == 2

    @pytest.mark.parametrize(
        "measure",
        [
            lambda wires: qml.expval(qml.Z(0)),
            lambda wires: qml.expval(qml.Z("unknown")),
            lambda wires: qml.probs(wires=[2, wires[0]]),
        ],
    )
    def test_a_wire_that_is_not_a_label_of_the_device_is_refused(self, measure: Callable) -> None:
        wires = LABELS[0]
        with pytest.raises(qml.wires.WireError):
            self.run(NIFDevice(wires=wires), wires, measure)

    def test_a_gate_mixing_a_label_and_a_position_is_refused(self) -> None:
        @qml.qnode(NIFDevice(wires=LABELS[0]), interface="torch")
        def circuit():
            qml.IsingXX(0.9, wires=["a", 1])
            return qml.expval(qml.Z("b"))

        with pytest.raises(qml.wires.WireError):
            circuit()

    @pytest.mark.parametrize("wires", LABELS[:3])
    def test_a_preprocessed_circuit_is_executed_again_with_the_same_result(self, wires: List) -> None:
        device = NIFDevice(wires=wires)

        @qml.qnode(device, interface="torch")
        def circuit():
            qml.BasisState(np.array([0, 1, 0, 1]), wires=wires)
            qml.IsingXX(0.7, wires=wires[:2])
            return qml.probs(wires=[wires[0], wires[3]])

        batch, postprocessing = qml.workflow.construct_batch(circuit, level="device")()
        again = postprocessing(qml.execute(batch, device))
        np.testing.assert_allclose(
            np.reshape(qml.math.to_numpy(again), -1),
            qml.math.to_numpy(circuit()),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    @pytest.mark.parametrize("wires", [[3, "x", 0, 1], ["a", 0, "c", "d"]])
    def test_an_integer_label_away_from_its_position_is_refused(self, wires: List) -> None:
        with pytest.raises(ValueError, match="not at their own position"):
            NIFDevice(wires=wires)

    @pytest.mark.parametrize("wires", LABELS[:2])
    def test_a_batch_hamiltonian_on_labelled_wires_keeps_one_value_per_term(self, wires: List) -> None:
        def measure(labels: List):
            return qml.expval(BatchHamiltonian([0.3, 0.7], [qml.Z(labels[0]), qml.Z(labels[1]) @ qml.Z(labels[2])]))

        integers = list(range(4))
        expected = self.run(NIFDevice(wires=integers), integers, measure)
        actual = self.run(NIFDevice(wires=wires), wires, measure)
        assert qml.math.shape(actual) == (2,)
        np.testing.assert_allclose(
            qml.math.to_numpy(actual),
            qml.math.to_numpy(expected),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_a_device_saved_without_a_wire_map_is_restored_with_none(self) -> None:
        device = NIFDevice(wires=4)
        state = dict(device.__getstate__()) if hasattr(device, "__getstate__") else dict(device.__dict__)
        state.pop("_wire_map")
        restored = NIFDevice.__new__(NIFDevice)
        restored.__setstate__(state)
        assert restored._wire_map is None
        assert len(restored.preprocess_transforms()) == 2
