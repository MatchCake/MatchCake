import itertools
from unittest import mock

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.devices.branch_tensor.pauli_majorana_fallback import (
    MAX_FALLBACK_WIRES,
    PAULI_LETTERS,
    PauliMajoranaFallback,
)
from matchcake.operations.matchgate_operation import MatchgateOperation
from matchcake.operations.single_particle_transition_matrices.single_particle_transition_matrix import (
    SingleParticleTransitionMatrixOperation,
)
from matchcake.operations.single_particle_transition_matrices.sptm_fswap import SptmCompZX

from ...configs import (
    ATOL_MATRIX_COMPARISON,
    ATOL_SCALAR_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
)
from .majorana_operator_oracle import MajoranaOperatorOracle

N_WIRES = 4
WIRES = list(range(N_WIRES))

# Hermitian generators that commute with the parity, on two qubits.
EVEN_TWO_QUBIT_WORDS = ("ZI", "IZ", "ZZ", "XX", "YY", "XY", "YX")


class TestPauliMajoranaFallback:
    @staticmethod
    def pauli_word_matrix(word: str) -> np.ndarray:
        """Dense matrix of a Pauli word, the first letter on the most significant qubit."""
        letters = {
            "I": np.eye(2),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.diag([1.0, -1.0]),
        }
        matrix = np.eye(1, dtype=complex)
        for letter in word:
            matrix = np.kron(matrix, letters[letter])
        return matrix

    @staticmethod
    def even_gate_matrix(angles: torch.Tensor) -> torch.Tensor:
        """Parity-even two-qubit unitary ``exp(-i sum_k angle_k P_k)``, differentiable in the angles."""
        generator = sum(
            angle * torch.as_tensor(TestPauliMajoranaFallback.pauli_word_matrix(word), dtype=torch.complex128)
            for angle, word in zip(angles, EVEN_TWO_QUBIT_WORDS)
        )
        return torch.linalg.matrix_exp(-1j * generator)

    @pytest.mark.parametrize(
        "word, is_even",
        [("III", True), ("ZZZ", True), ("XXI", True), ("XYZ", True), ("XII", False), ("XXX", False), ("YZI", False)],
    )
    def test_the_parity_of_a_word_counts_its_x_and_y_factors(self, word: str, is_even: bool) -> None:
        assert PauliMajoranaFallback.is_parity_even(word) is is_even

    def test_the_word_guard_names_the_gate_and_the_word(self) -> None:
        with pytest.raises(NotImplementedError) as error:
            PauliMajoranaFallback.assert_parity_even("XII", "Hadamard")
        message = str(error.value)
        assert "Hadamard" in message
        assert "XII" in message
        assert "parity-even sector" in message
        PauliMajoranaFallback.assert_parity_even("XXI", "IsingXX")

    @pytest.mark.parametrize("word", ["IIII", "ZZII", "XXII", "XIXI", "YIIY", "XYII", "ZIZI", "XZZY", "XIII", "IYZI"])
    def test_monomial_from_pauli_word_gives_the_word_up_to_a_sign(self, word: str) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        term, sign = PauliMajoranaFallback.monomial_from_pauli_word(word, WIRES)
        assert sign in (1.0, -1.0)
        np.testing.assert_allclose(
            sign * oracle.term_matrix(term), self.pauli_word_matrix(word), atol=ATOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("n_wires", [1, 2, 3])
    def test_pauli_coefficients_rebuild_a_random_matrix(self, n_wires: int) -> None:
        generator = torch.Generator().manual_seed(n_wires)
        matrix = torch.randn(2**n_wires, 2**n_wires, dtype=torch.complex128, generator=generator)
        coefficients = PauliMajoranaFallback.pauli_coefficients(matrix)
        assert coefficients.shape == (4,) * n_wires
        rebuilt = np.zeros((2**n_wires, 2**n_wires), dtype=complex)
        for letter_indices in itertools.product(range(4), repeat=n_wires):
            word = "".join(PAULI_LETTERS[index] for index in letter_indices)
            rebuilt = rebuilt + complex(coefficients[letter_indices]) * self.pauli_word_matrix(word)
        np.testing.assert_allclose(rebuilt, matrix.numpy(), atol=ATOL_MATRIX_COMPARISON)

    def test_pauli_coefficients_match_the_pennylane_decomposition(self) -> None:
        operation = qml.CRZ(0.7, wires=[0, 1])
        coefficients = PauliMajoranaFallback.pauli_coefficients(torch.as_tensor(operation.matrix()))
        sentence = qml.pauli_decompose(operation.matrix(), pauli=True, check_hermitian=False)
        for pauli_word, value in sentence.items():
            index = tuple(PAULI_LETTERS.index(pauli_word.get(wire, "I")) for wire in (0, 1))
            np.testing.assert_allclose(complex(coefficients[index]), complex(value), atol=ATOL_SCALAR_COMPARISON)

    @pytest.mark.parametrize("shape", [(4,), (3, 3), (4, 2), (1, 1)])
    def test_a_matrix_that_is_not_a_gate_matrix_is_refused(self, shape) -> None:
        with pytest.raises(ValueError, match="power of two"):
            PauliMajoranaFallback.pauli_coefficients(torch.zeros(shape, dtype=torch.complex128))

    @pytest.mark.parametrize(
        "operation",
        [
            qml.CRZ(0.7, wires=[0, 2]),
            qml.CZ(wires=[3, 1]),
            qml.IsingZZ(0.4, wires=[1, 2]),
            qml.ControlledPhaseShift(0.3, wires=[2, 0]),
            qml.CCZ(wires=[0, 3, 1]),
            qml.SWAP(wires=[3, 0]),
            qml.PhaseShift(0.2, wires=2),
        ],
    )
    def test_decompose_rebuilds_a_parity_even_gate(self, operation) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        gaussian_sum = PauliMajoranaFallback().decompose_operation(operation, WIRES)
        assert gaussian_sum.matchgate_factor is None
        assert gaussian_sum.is_parity_even
        assert gaussian_sum.rank <= 4 ** len(operation.wires)
        assert gaussian_sum.name == f"{operation.name}[fallback]"
        np.testing.assert_allclose(
            oracle.gaussian_sum_matrix(gaussian_sum),
            np.asarray(qml.matrix(operation, wire_order=WIRES)),
            atol=ATOL_MATRIX_COMPARISON,
        )

    def test_decompose_follows_the_order_of_the_device_wires(self) -> None:
        labels = ["c", "a", "d", "b"]
        operation = qml.CRZ(0.7, wires=["d", "a"])
        gaussian_sum = PauliMajoranaFallback().decompose_operation(operation, labels)
        np.testing.assert_allclose(
            MajoranaOperatorOracle(N_WIRES).gaussian_sum_matrix(gaussian_sum),
            np.asarray(qml.matrix(operation, wire_order=labels)),
            atol=ATOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "operation", [qml.Hadamard(0), qml.CNOT(wires=[0, 1]), qml.RY(0.3, wires=1), qml.CRX(0.2, wires=[2, 0])]
    )
    def test_decompose_refuses_a_parity_odd_gate(self, operation) -> None:
        with pytest.raises(NotImplementedError, match=operation.name):
            PauliMajoranaFallback().decompose_operation(operation, WIRES)

    def test_decompose_refuses_a_batched_matrix(self) -> None:
        operation = qml.CRZ(np.array([0.1, 0.2]), wires=[0, 1])
        with pytest.raises(ValueError, match="batched matrix"):
            PauliMajoranaFallback().decompose_operation(operation, WIRES)

    def test_decompose_refuses_wires_that_do_not_match_the_matrix(self) -> None:
        matrix = qml.CZ(wires=[0, 1]).matrix()
        with pytest.raises(ValueError, match="acts on 2 wires"):
            PauliMajoranaFallback().decompose(matrix, [0], WIRES, "CZ")
        with pytest.raises(ValueError, match="acts on 2 wires"):
            PauliMajoranaFallback().decompose(matrix, [1, 1], WIRES, "CZ")
        with pytest.raises(ValueError, match="not in the device wires"):
            PauliMajoranaFallback().decompose(matrix, [0, 7], WIRES, "CZ")

    def test_decompose_refuses_repeated_device_wires(self) -> None:
        with pytest.raises(ValueError, match="must be distinct"):
            PauliMajoranaFallback().decompose_operation(qml.CRZ(0.7, wires=[0, 1]), [0, 1, 1])

    def test_decompose_refuses_a_gate_on_too_many_wires(self) -> None:
        n_gate_wires = MAX_FALLBACK_WIRES + 1
        with pytest.raises(ValueError, match="at most"):
            PauliMajoranaFallback().decompose(
                np.eye(2**n_gate_wires), list(range(n_gate_wires)), list(range(n_gate_wires)), "Wide"
            )

    def test_decompose_reports_a_gate_without_coefficient_above_the_tolerance(self) -> None:
        matrix = qml.CZ(wires=[0, 1]).matrix()
        with pytest.raises(ValueError, match="lower coefficient_tol"):
            PauliMajoranaFallback(coefficient_tol=10.0).decompose(matrix, [0, 1], WIRES, "CZ")
        with pytest.raises(ValueError, match="no Pauli coefficient"):
            PauliMajoranaFallback().decompose(np.zeros((4, 4)), [0, 1], WIRES, "Vanishing")

    def test_an_explicit_tolerance_drops_the_small_coefficients(self) -> None:
        operation = qml.CRZ(1e-3, wires=[0, 1])
        assert PauliMajoranaFallback().decompose_operation(operation, WIRES).rank == 4
        assert PauliMajoranaFallback(coefficient_tol=1e-2).decompose_operation(operation, WIRES).rank == 1

    def test_the_default_tolerance_follows_the_precision_of_the_matrix(self) -> None:
        """A single-precision gate has round-off on the words it does not contain, parity-odd ones
        included. They must be dropped, not kept as terms or reported as a parity-odd gate."""
        oracle = MajoranaOperatorOracle(N_WIRES)
        operation = qml.CRZ(0.7, wires=[0, 1])
        noise = 1e-7 * torch.randn(4, 4, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
        single = torch.as_tensor(operation.matrix(), dtype=torch.complex64) + noise
        gaussian_sum = PauliMajoranaFallback().decompose(single, [0, 1], WIRES, "CRZ")
        assert gaussian_sum.rank == 4
        assert all(coefficient.dtype == torch.complex64 for coefficient in gaussian_sum.coefficients)
        np.testing.assert_allclose(
            oracle.gaussian_sum_matrix(gaussian_sum),
            np.asarray(qml.matrix(operation, wire_order=WIRES)),
            atol=ATOL_MATRIX_COMPARISON,
        )
        with pytest.raises(NotImplementedError, match="CRZ"):
            PauliMajoranaFallback().decompose(single.to(torch.complex128), [0, 1], WIRES, "CRZ")

    def test_the_coefficients_are_differentiable_in_the_parameter_of_a_pennylane_gate(self) -> None:
        def coefficients(angle: torch.Tensor) -> torch.Tensor:
            gaussian_sum = PauliMajoranaFallback().decompose_operation(qml.CRZ(angle, wires=[0, 2]), WIRES)
            return torch.view_as_real(torch.stack(gaussian_sum.coefficients))

        angle = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(coefficients, (angle,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    def test_the_coefficients_are_differentiable_in_the_parameters_of_a_gate_matrix(self) -> None:
        def coefficients(angles: torch.Tensor) -> torch.Tensor:
            gaussian_sum = PauliMajoranaFallback().decompose(self.even_gate_matrix(angles), [1, 3], WIRES, "Even")
            assert gaussian_sum.rank == 8
            return torch.view_as_real(torch.stack(gaussian_sum.coefficients))

        angles = torch.rand(
            len(EVEN_TWO_QUBIT_WORDS), dtype=torch.float64, generator=torch.Generator().manual_seed(3)
        ).requires_grad_()
        assert torch.autograd.gradcheck(coefficients, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    def test_the_gradient_of_a_coefficient_is_the_analytic_one(self) -> None:
        angle = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        gaussian_sum = PauliMajoranaFallback().decompose_operation(qml.IsingZZ(angle, wires=[0, 2]), WIRES)
        assert gaussian_sum.rank == 2
        torch.testing.assert_close(gaussian_sum.coefficients[0].real, torch.cos(angle / 2))
        (gradient,) = torch.autograd.grad(gaussian_sum.coefficients[0].real, angle)
        torch.testing.assert_close(gradient, -torch.sin(angle.detach() / 2) / 2)

    @pytest.mark.parametrize(
        "gate",
        [
            lambda angle: qml.RZ(angle, wires=1),
            lambda angle: qml.CRZ(angle, wires=[0, 2]),
            lambda angle: qml.ControlledPhaseShift(angle, wires=[3, 1]),
            lambda angle: qml.IsingZZ(angle, wires=[0, 3]),
        ],
    )
    def test_the_gradient_is_kept_where_a_coefficient_vanishes(self, gate) -> None:
        """At a zero angle the gate is the identity, and the words of its generator have a zero
        coefficient with a derivative that is not zero. They must stay in the sum."""
        oracle = MajoranaOperatorOracle(N_WIRES)

        def rebuilt(angle: torch.Tensor) -> torch.Tensor:
            gaussian_sum = PauliMajoranaFallback().decompose_operation(gate(angle), WIRES)
            dense_terms = torch.as_tensor(np.stack([oracle.term_matrix(term) for term in gaussian_sum.terms]))
            matrix = torch.einsum("a,aij->ij", torch.stack(gaussian_sum.coefficients), dense_terms)
            return torch.view_as_real(matrix)

        def dense(angle: torch.Tensor) -> torch.Tensor:
            return torch.view_as_real(qml.matrix(gate(angle), wire_order=WIRES))

        angle = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(rebuilt, (angle,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)
        torch.testing.assert_close(
            torch.autograd.functional.jacobian(rebuilt, angle), torch.autograd.functional.jacobian(dense, angle)
        )

    def test_a_word_with_a_zero_coefficient_and_a_zero_derivative_is_dropped(self) -> None:
        angle = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        assert PauliMajoranaFallback().decompose_operation(qml.IsingZZ(angle, wires=[0, 1]), WIRES).rank == 2
        assert PauliMajoranaFallback().decompose_operation(qml.IsingZZ(0.0, wires=[0, 1]), WIRES).rank == 1
        with torch.no_grad():
            assert PauliMajoranaFallback().decompose_operation(qml.IsingZZ(angle, wires=[0, 1]), WIRES).rank == 1

    def test_an_explicit_tolerance_drops_a_coefficient_whatever_its_derivative(self) -> None:
        angle = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        fallback = PauliMajoranaFallback(coefficient_tol=1e-9)
        assert fallback.decompose_operation(qml.IsingZZ(angle, wires=[0, 1]), WIRES).rank == 1

    def test_a_parity_odd_family_is_refused_where_it_is_the_identity_when_it_is_differentiated(self) -> None:
        angle = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        with pytest.raises(NotImplementedError, match="RX"):
            PauliMajoranaFallback().decompose_operation(qml.RX(angle, wires=0), WIRES)

    def test_a_matrix_that_is_the_differentiated_leaf_is_decomposed_from_its_values(self) -> None:
        matrix = torch.as_tensor(qml.CZ(wires=[0, 1]).matrix(), dtype=torch.complex128).requires_grad_()
        gaussian_sum = PauliMajoranaFallback().decompose(matrix, [0, 1], WIRES, "CZ")
        assert gaussian_sum.rank == 4
        assert all(coefficient.requires_grad for coefficient in gaussian_sum.coefficients)

    @pytest.mark.parametrize(
        "dtype, accepted_noise, refused_noise",
        [(torch.complex64, 1e-6, 1e-4), (torch.complex128, 1e-13, 1e-10)],
    )
    def test_the_round_off_tolerance_is_pinned_at_each_precision(self, dtype, accepted_noise, refused_noise) -> None:
        matrix = torch.eye(4, dtype=dtype)
        matrix[0, 1] = accepted_noise
        PauliMajoranaFallback.assert_parity_even_matrix(matrix, "Noisy")
        assert PauliMajoranaFallback().decompose(matrix, [0, 1], WIRES, "Noisy").rank == 1
        matrix[0, 1] = refused_noise
        with pytest.raises(NotImplementedError, match="Noisy"):
            PauliMajoranaFallback.assert_parity_even_matrix(matrix, "Noisy")
        with pytest.raises(NotImplementedError, match="Noisy"):
            PauliMajoranaFallback().decompose(matrix, [0, 1], WIRES, "Noisy")

    def test_a_gate_on_the_largest_number_of_wires_is_decomposed(self) -> None:
        wires = list(range(MAX_FALLBACK_WIRES))
        gaussian_sum = PauliMajoranaFallback().decompose(np.eye(2**MAX_FALLBACK_WIRES), wires, wires, "Wide")
        assert gaussian_sum.is_free

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_a_matrix_with_an_entry_that_is_not_finite_is_refused(self, value: float) -> None:
        matrix = torch.eye(4, dtype=torch.complex128)
        matrix[3, 3] = value
        with pytest.raises(ValueError, match="not finite"):
            PauliMajoranaFallback().decompose(matrix, [0, 1], WIRES, "Broken")
        with pytest.raises(ValueError, match="not finite"):
            PauliMajoranaFallback.assert_parity_even_matrix(matrix, "Broken")

    def test_a_matrix_that_is_not_a_torch_tensor_is_converted(self) -> None:
        real_matrix = PauliMajoranaFallback.as_matrix_tensor(np.eye(4))
        assert real_matrix.dtype == torch.complex128
        single = PauliMajoranaFallback.as_matrix_tensor(torch.eye(4, dtype=torch.float32))
        assert single.dtype == torch.complex64
        complex_matrix = torch.eye(4, dtype=torch.complex64)
        assert PauliMajoranaFallback.as_matrix_tensor(complex_matrix) is complex_matrix

    @pytest.mark.parametrize("operation", [qml.CZ(wires=[0, 1]), qml.IsingXX(0.3, wires=[0, 1]), qml.RZ(0.1, wires=0)])
    def test_the_matrix_guard_accepts_a_parity_even_gate(self, operation) -> None:
        PauliMajoranaFallback.assert_parity_even_matrix(operation.matrix(), operation.name)

    @pytest.mark.parametrize("operation", [qml.CNOT(wires=[0, 1]), qml.Hadamard(0), qml.RX(0.3, wires=0)])
    def test_the_matrix_guard_refuses_a_parity_odd_gate(self, operation) -> None:
        with pytest.raises(NotImplementedError, match=f"'{operation.name}' does not commute with the fermion parity"):
            PauliMajoranaFallback.assert_parity_even_matrix(operation.matrix(), operation.name)

    def test_the_matrix_guard_tests_every_element_of_a_batch(self) -> None:
        even = qml.RZ(np.array([0.1, 0.2]), wires=0).matrix()
        PauliMajoranaFallback.assert_parity_even_matrix(even, "RZ")
        mixed = np.stack([qml.RZ(0.1, wires=0).matrix(), qml.RX(0.2, wires=0).matrix()])
        with pytest.raises(NotImplementedError, match="Mixed"):
            PauliMajoranaFallback.assert_parity_even_matrix(mixed, "Mixed")

    def test_the_matrix_guard_follows_the_precision_of_the_matrix(self) -> None:
        noisy = torch.eye(4, dtype=torch.complex128)
        noisy[0, 1] = 1e-7
        PauliMajoranaFallback.assert_parity_even_matrix(noisy.to(torch.complex64), "Noisy")
        with pytest.raises(NotImplementedError, match="Noisy"):
            PauliMajoranaFallback.assert_parity_even_matrix(noisy, "Noisy")

    def test_the_matrix_guard_refuses_a_matrix_that_is_not_a_gate_matrix(self) -> None:
        with pytest.raises(ValueError, match="power of two"):
            PauliMajoranaFallback.assert_parity_even_matrix(np.eye(3), "Odd size")

    def test_the_operation_guard_accepts_a_matchgate(self) -> None:
        PauliMajoranaFallback.assert_parity_even_operation(MatchgateOperation.random(wires=[0, 1]))

    @pytest.mark.parametrize("gate", [qml.CNOT, qml.CY])
    def test_the_operation_guard_refuses_a_matchgate_operation_built_from_a_parity_odd_matrix(self, gate) -> None:
        """The class of the operation is not a proof: an operation typed as a matchgate whose matrix
        is not one must be refused with the parity error."""
        with mock.patch.object(MatchgateOperation, "_check_is_matchgate"):
            operation = MatchgateOperation(gate.compute_matrix(), wires=[0, 1])
        assert isinstance(operation, MatchgateOperation)
        with pytest.raises(NotImplementedError, match="does not commute with the fermion parity"):
            PauliMajoranaFallback.assert_parity_even_operation(operation)
        with pytest.raises(NotImplementedError, match="parity-even sector"):
            PauliMajoranaFallback().decompose_operation(operation, WIRES)

    def test_the_operation_guard_accepts_a_transition_matrix_operation(self) -> None:
        PauliMajoranaFallback.assert_parity_even_operation(SptmCompZX(wires=[0, 1]))
        rotation = torch.eye(4, dtype=torch.float64)
        PauliMajoranaFallback.assert_parity_even_operation(
            SingleParticleTransitionMatrixOperation(rotation, wires=[0, 1])
        )

    def test_the_operation_guard_refuses_a_transition_matrix_that_is_a_reflection(self) -> None:
        reflection = np.eye(4)
        reflection[0, 0] = -1.0
        operation = SingleParticleTransitionMatrixOperation(reflection, wires=[0, 1])
        with pytest.raises(NotImplementedError, match="flips the fermion parity"):
            PauliMajoranaFallback.assert_parity_even_operation(operation)

    def test_the_operation_guard_refuses_an_operation_without_matrix(self) -> None:
        with pytest.raises(ValueError, match="has no matrix"):
            PauliMajoranaFallback.assert_parity_even_operation(qml.Barrier(wires=0))

    def test_repr_shows_the_coefficient_tolerance(self) -> None:
        assert repr(PauliMajoranaFallback()) == "PauliMajoranaFallback(coefficient_tol=None)"
        assert repr(PauliMajoranaFallback(coefficient_tol=1e-3)) == "PauliMajoranaFallback(coefficient_tol=0.001)"
