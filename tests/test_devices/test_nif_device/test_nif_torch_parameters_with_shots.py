import warnings

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake import NonInteractingFermionicDevice
from matchcake.operations import SptmCompRxRx, SptmCompRyRy, SptmCompRzRz

from ...configs import (
    ATOL_APPROX_COMPARISON,
    RTOL_APPROX_COMPARISON,
    TEST_SEED,
    set_seed,
)

N_WIRES = 4
N_SHOTS = 20_000
ANGLES = [[0.3, 1.1], [0.7, -0.4], [1.3, 0.2]]
MEASUREMENTS = ["sample", "expval", "probs", "expval_and_probs"]
NO_GRADIENT_WARNING = "gives no gradient"


class TestNIFTorchParametersWithShots:
    """A circuit with shots keeps the backend and the torch device of its parameters."""

    @staticmethod
    def circuit(params, measurement: str):
        qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
        SptmCompRxRx(params[0], wires=[0, 1])
        SptmCompRyRy(params[1], wires=[1, 2])
        SptmCompRzRz(params[2], wires=[2, 3])
        SptmCompRyRy(params[0], wires=[0, 1])
        if measurement == "sample":
            return qml.sample(wires=range(N_WIRES))
        if measurement == "probs":
            return qml.probs(wires=range(N_WIRES))
        if measurement == "expval_and_probs":
            return qml.expval(qml.Z(0) @ qml.Z(1)), qml.probs(wires=[2])
        return qml.expval(qml.Z(0) @ qml.Z(1) + 0.5 * qml.Z(2))

    @staticmethod
    def spy_on_parameters(device: NonInteractingFermionicDevice, monkeypatch) -> list:
        seen = []
        execute = device.execute

        def spy(circuits, execution_config=None):
            tapes = [circuits] if isinstance(circuits, qml.tape.QuantumScript) else circuits
            seen.extend(parameter for tape in tapes for parameter in tape.get_parameters(trainable_only=False))
            return execute(circuits, execution_config)

        monkeypatch.setattr(device, "execute", spy)
        return seen

    @staticmethod
    def leaves(result) -> list:
        if isinstance(result, (tuple, list)):
            return [leaf for item in result for leaf in TestNIFTorchParametersWithShots.leaves(item)]
        return [result]

    @staticmethod
    def sampled_qnode(interface: str = "auto", shots: int = 10):
        return qml.set_shots(
            qml.QNode(
                TestNIFTorchParametersWithShots.circuit,
                NonInteractingFermionicDevice(wires=N_WIRES),
                interface=interface,
            ),
            shots=shots,
        )

    def setup_method(self):
        set_seed(TEST_SEED)

    @pytest.mark.parametrize("shots", [1, 10])
    def test_torch_parameters_reach_the_device_with_shots(self, shots, monkeypatch):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        seen = self.spy_on_parameters(device, monkeypatch)
        params = torch.tensor(ANGLES, dtype=torch.float64)
        qml.set_shots(qml.QNode(self.circuit, device), shots=shots)(params, "sample")
        assert all(isinstance(parameter, torch.Tensor) for parameter in seen[-4:])

    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_default_diff_method_with_shots_and_trainable_parameters_runs(self, requires_grad):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=requires_grad)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            samples = self.sampled_qnode()(params, "sample")
        assert tuple(samples.shape) == (10, N_WIRES)

    def test_global_sptm_keeps_the_torch_backend_with_shots(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        params = torch.tensor(ANGLES, dtype=torch.float64)
        samples = qml.set_shots(qml.QNode(self.circuit, device), shots=5)(params, "sample")
        assert isinstance(device.global_sptm.sptm_matrix(), torch.Tensor)
        assert tuple(samples.shape) == (5, N_WIRES)

    def test_numpy_parameters_keep_the_numpy_backend_with_shots(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        qml.set_shots(qml.QNode(self.circuit, device), shots=5)(np.array(ANGLES), "sample")
        assert isinstance(device.global_sptm.sptm_matrix(), np.ndarray)

    @pytest.mark.parametrize("measurement", MEASUREMENTS)
    @pytest.mark.parametrize("interface", ["auto", "torch"])
    def test_results_of_the_torch_interface_are_torch_tensors(self, measurement, interface):
        params = torch.tensor(ANGLES, dtype=torch.float64)
        result = self.sampled_qnode(interface)(params, measurement)
        assert all(isinstance(leaf, torch.Tensor) for leaf in self.leaves(result))

    @pytest.mark.parametrize("measurement", MEASUREMENTS)
    def test_results_of_the_numpy_interface_are_not_torch_tensors(self, measurement):
        result = self.sampled_qnode("numpy")(torch.tensor(ANGLES, dtype=torch.float64), measurement)
        assert not any(isinstance(leaf, torch.Tensor) for leaf in self.leaves(result))

    @pytest.mark.parametrize("measurement", MEASUREMENTS)
    @pytest.mark.parametrize(
        "make_params", [lambda: np.array(ANGLES), lambda: qml.numpy.array(ANGLES, requires_grad=True)]
    )
    def test_results_without_torch_parameters_are_not_torch_tensors(self, measurement, make_params):
        result = self.sampled_qnode()(make_params(), measurement)
        assert not any(isinstance(leaf, torch.Tensor) for leaf in self.leaves(result))

    def test_execute_without_a_config_returns_torch_tensors_for_torch_parameters(self):
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        params = torch.tensor(ANGLES, dtype=torch.float64)
        tape = qml.tape.make_qscript(self.circuit, shots=10)(params, "expval_and_probs")
        result = device.execute(tape)
        assert all(isinstance(leaf, torch.Tensor) for leaf in self.leaves(result))

    def test_trainable_torch_parameters_with_shots_warn(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        with pytest.warns(UserWarning, match=NO_GRADIENT_WARNING):
            result = self.sampled_qnode()(params, "expval")
        with pytest.raises(RuntimeError, match="does not require grad"):
            result.backward()

    def test_jacobian_with_shots_warns(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        qnode = self.sampled_qnode()
        with pytest.warns(UserWarning, match=NO_GRADIENT_WARNING):
            torch.autograd.functional.jacobian(lambda angles: qnode(angles, "expval"), params)

    @pytest.mark.parametrize(
        "make_params",
        [
            lambda: torch.tensor(ANGLES, dtype=torch.float64),
            lambda: np.array(ANGLES),
            lambda: qml.numpy.array(ANGLES, requires_grad=True),
        ],
    )
    def test_untraced_parameters_with_shots_do_not_warn(self, make_params):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=f".*{NO_GRADIENT_WARNING}.*")
            self.sampled_qnode()(make_params(), "expval")

    def test_trainable_torch_parameters_without_gradients_enabled_do_not_warn(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        with warnings.catch_warnings(), torch.no_grad():
            warnings.filterwarnings("error", message=f".*{NO_GRADIENT_WARNING}.*")
            self.sampled_qnode()(params, "expval")

    def test_trainable_torch_parameters_with_the_numpy_interface_do_not_warn(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=f".*{NO_GRADIENT_WARNING}.*")
            self.sampled_qnode("numpy")(params, "expval")

    def test_a_batch_of_circuits_with_shots_warns_once(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        tapes = [qml.tape.make_qscript(self.circuit, shots=10)(params, "expval") for _ in range(3)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            NonInteractingFermionicDevice(wires=N_WIRES).execute(tapes)
        assert sum(NO_GRADIENT_WARNING in str(warning.message) for warning in caught) == 1

    def test_trainable_parameters_without_shots_do_not_warn(self):
        params = torch.tensor(ANGLES, dtype=torch.float64, requires_grad=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=f".*{NO_GRADIENT_WARNING}.*")
            qml.QNode(self.circuit, NonInteractingFermionicDevice(wires=N_WIRES))(params, "expval").backward()

    @pytest.mark.parametrize(
        "make_params",
        [
            lambda: np.array(ANGLES),
            lambda: qml.numpy.array(ANGLES, requires_grad=False),
            lambda: qml.numpy.array(ANGLES, requires_grad=True),
            lambda: torch.tensor(ANGLES, dtype=torch.float64),
        ],
    )
    def test_sampled_probabilities_match_the_analytic_ones(self, make_params):
        analytic = qml.QNode(self.circuit, NonInteractingFermionicDevice(wires=N_WIRES))(np.array(ANGLES), "probs")
        sampled = self.sampled_qnode(shots=N_SHOTS)(make_params(), "probs")
        np.testing.assert_allclose(
            qml.math.to_numpy(sampled),
            qml.math.to_numpy(analytic),
            atol=ATOL_APPROX_COMPARISON,
            rtol=RTOL_APPROX_COMPARISON,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    @pytest.mark.parametrize("measurement", MEASUREMENTS)
    def test_cuda_parameters_are_simulated_on_the_gpu_with_shots(self, measurement):  # pragma: no cover
        device = NonInteractingFermionicDevice(wires=N_WIRES)
        params = torch.tensor(ANGLES, dtype=torch.float64, device="cuda")
        result = qml.set_shots(qml.QNode(self.circuit, device), shots=5)(params, measurement)
        assert device.global_sptm.sptm_matrix().device.type == "cuda"
        assert device.extended_covariance_matrix.device.type == "cuda"
        assert all(leaf.device.type == "cuda" for leaf in self.leaves(result))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_results_go_to_the_gpu_when_a_parameter_is_on_it(self):  # pragma: no cover
        def circuit(cpu_params, cuda_params):
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(N_WIRES))
            SptmCompRxRx(cpu_params, wires=[0, 1])
            SptmCompRyRy(cuda_params, wires=[1, 2])
            return qml.expval(qml.Z(0)), qml.probs(wires=[1])

        result = qml.set_shots(qml.QNode(circuit, NonInteractingFermionicDevice(wires=N_WIRES)), shots=10)(
            torch.tensor(ANGLES[0], dtype=torch.float64), torch.tensor(ANGLES[1], dtype=torch.float64, device="cuda")
        )
        assert all(leaf.device.type == "cuda" for leaf in self.leaves(result))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_cuda_sampled_probabilities_match_the_analytic_ones(self):  # pragma: no cover
        analytic = qml.QNode(self.circuit, NonInteractingFermionicDevice(wires=N_WIRES))(np.array(ANGLES), "probs")
        params = torch.tensor(ANGLES, dtype=torch.float64, device="cuda")
        sampled = self.sampled_qnode(shots=N_SHOTS)(params, "probs")
        np.testing.assert_allclose(
            qml.math.to_numpy(sampled), analytic, atol=ATOL_APPROX_COMPARISON, rtol=RTOL_APPROX_COMPARISON
        )
