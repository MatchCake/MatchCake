import itertools

import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.operations.state_preparation import ProductState
from matchcake.utils import (
    BranchCovarianceToolbox,
    CovarianceMatrixToolbox,
    signed_pfaffian,
    signed_pfaffian_complex,
)

from ..configs import (
    ATOL_MATRIX_COMPARISON,
    ATOL_SCALAR_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    RTOL_MATRIX_COMPARISON,
    RTOL_SCALAR_COMPARISON,
)

OCCUPIED_BLOCK = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=float)

# Bounds of the calibration of the degeneracy threshold, see the test that uses them.
CALIBRATION_OVERLAP_RANGE = (1e-2, 0.9)
MAX_CONDITIONING_RATIO = 10.0
MAX_ERROR_AT_THRESHOLD = 1e-3


class TestBranchCovarianceToolbox:
    @staticmethod
    def orthogonal_covariance(dim, seed):
        """Covariance of a pure Gaussian state: ``M @ M = -I`` and ``M = -M^T``."""
        generator = torch.Generator().manual_seed(seed)
        antisymmetric = torch.randn(dim, dim, dtype=torch.float64, generator=generator)
        antisymmetric = antisymmetric - antisymmetric.T
        rotation = torch.matrix_exp(antisymmetric)
        base = torch.zeros(dim, dim, dtype=torch.float64)
        for qubit in range(dim // 2):
            base[2 * qubit, 2 * qubit + 1] = 1.0
            base[2 * qubit + 1, 2 * qubit] = -1.0
        return rotation.T @ base @ rotation

    @staticmethod
    def random_orthogonal(dim, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64, generator=generator))[0]

    @staticmethod
    def random_amplitudes(n_wires, seed):
        rng = np.random.default_rng(seed)
        amplitudes = rng.normal(size=(n_wires, 2)) + 1j * rng.normal(size=(n_wires, 2))
        return amplitudes / np.linalg.norm(amplitudes, axis=1, keepdims=True)

    @staticmethod
    def product_state_data(amplitudes):
        """Physical covariance and displacement of a ``ProductState``, as torch float64."""
        amplitudes = np.asarray(amplitudes, dtype=complex)
        n_wires = amplitudes.shape[0]
        preparation = ProductState(amplitudes, wires=range(n_wires))
        covariance = torch.as_tensor(np.asarray(preparation.covariance_matrix), dtype=torch.float64)
        displacement = torch.as_tensor(
            np.asarray(
                CovarianceMatrixToolbox.displacement_vector(
                    torch.as_tensor(amplitudes, dtype=torch.complex128), qml.wires.Wires(range(n_wires))
                )
            ),
            dtype=torch.float64,
        )
        return covariance, displacement

    @staticmethod
    def product_state_from_angles(angles):
        """Covariance and displacement of the product state of the Bloch angles ``(n, 2)``, with
        gradients."""
        polar, azimuth = angles[..., 0], angles[..., 1]
        amplitudes = torch.stack(
            [torch.cos(polar / 2).to(torch.complex128), torch.exp(1j * azimuth) * torch.sin(polar / 2)], dim=-1
        )
        state = amplitudes[0]
        for qubit_amplitudes in amplitudes[1:]:
            state = torch.kron(state, qubit_amplitudes)
        covariance = CovarianceMatrixToolbox.from_density_matrix(torch.outer(state, state.conj()))
        displacement = CovarianceMatrixToolbox.displacement_vector(amplitudes, range(amplitudes.shape[0]))
        return covariance, displacement

    @staticmethod
    def overlap_squared(cov_a, cov_b):
        """``|<phi_a|phi_b>|^2 = 2^{-D/2} |Pf(Lambda_a + Lambda_b)|``."""
        dim = cov_a.shape[-1]
        pfaffian = signed_pfaffian_complex((cov_a + cov_b).to(torch.complex128))
        return float(2.0 ** (-dim / 2) * abs(complex(pfaffian)))

    @pytest.mark.parametrize("dim", [2, 4, 6])
    def test_lift_sptm_is_the_direct_sum_with_the_two_by_two_identity(self, dim):
        sptm = self.random_orthogonal(dim, seed=dim)
        lifted = BranchCovarianceToolbox.lift_sptm(sptm)
        assert tuple(lifted.shape) == (dim + 2, dim + 2)
        np.testing.assert_allclose(
            qml.math.toarray(lifted[:dim, :dim]), qml.math.toarray(sptm), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(qml.math.toarray(lifted[dim:, dim:]), np.eye(2), atol=ATOL_MATRIX_COMPARISON, rtol=0)
        np.testing.assert_allclose(qml.math.toarray(lifted[:dim, dim:]), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)
        np.testing.assert_allclose(qml.math.toarray(lifted[dim:, :dim]), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    @pytest.mark.parametrize("dim", [2, 4, 6])
    def test_lift_sptm_preserves_orthogonality(self, dim):
        """The ancilla block must not break the property every downstream sandwich relies on."""
        lifted = BranchCovarianceToolbox.lift_sptm(self.random_orthogonal(dim, seed=dim + 50))
        np.testing.assert_allclose(
            qml.math.toarray(lifted @ lifted.T), np.eye(dim + 2), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )

    @pytest.mark.parametrize("batch_shape", [(3,), (2, 4)])
    def test_lift_sptm_supports_leading_batch_dimensions(self, batch_shape):
        sptm = torch.randn(*batch_shape, 4, 4, dtype=torch.float64)
        lifted = BranchCovarianceToolbox.lift_sptm(sptm)
        assert tuple(lifted.shape) == batch_shape + (6, 6)
        for index in np.ndindex(*batch_shape):
            np.testing.assert_allclose(
                qml.math.toarray(lifted[index]),
                qml.math.toarray(BranchCovarianceToolbox.lift_sptm(sptm[index])),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=0,
            )

    def test_lift_sptm_keeps_the_dtype_of_a_complex_matrix(self):
        sptm = self.random_orthogonal(4, seed=62)
        lifted = BranchCovarianceToolbox.lift_sptm(sptm.to(torch.complex128))
        assert lifted.dtype == torch.complex128
        torch.testing.assert_close(
            lifted,
            BranchCovarianceToolbox.lift_sptm(sptm).to(torch.complex128),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    def test_lift_sptm_returns_the_input_backend_and_dtype(self):
        sptm = self.random_orthogonal(4, seed=61)
        assert isinstance(BranchCovarianceToolbox.lift_sptm(sptm), torch.Tensor)
        assert BranchCovarianceToolbox.lift_sptm(sptm.to(torch.float32)).dtype == torch.float32
        assert isinstance(BranchCovarianceToolbox.lift_sptm(sptm.numpy()), np.ndarray)

    @pytest.mark.parametrize(
        "amplitudes",
        [
            [[0.6, 0.8]],
            [[0.6, 0.8], [1.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            [[0.6, 0.8], [1.0, 0.0], [0.3, np.sqrt(1 - 0.09)], [0.0, 1.0]],
        ],
    )
    def test_the_lift_of_a_product_state_squares_to_minus_the_identity(self, amplitudes):
        """``M_lift @ M_lift = -I`` is what makes the lifted frame a real Majorana covariance; if it
        failed, every Pfaffian downstream would be meaningless."""
        covariance, displacement = self.product_state_data(amplitudes)
        dim = covariance.shape[-1]
        lifted = torch.as_tensor(
            qml.math.toarray(BranchCovarianceToolbox.lift_from_product_state(covariance, displacement))
        )
        assert tuple(lifted.shape) == (dim + 2, dim + 2)
        np.testing.assert_allclose(
            qml.math.toarray(lifted @ lifted), -np.eye(dim + 2), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(qml.math.toarray(lifted + lifted.T), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    def test_the_lift_keeps_the_physical_block_and_marks_the_displacement(self):
        covariance, displacement = self.product_state_data([[0.6, 0.8], [1.0, 0.0]])
        dim = covariance.shape[-1]
        lifted = torch.as_tensor(
            qml.math.toarray(BranchCovarianceToolbox.lift_from_product_state(covariance, displacement))
        )
        np.testing.assert_allclose(
            qml.math.toarray(lifted[:dim, :dim]), qml.math.toarray(covariance), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(
            qml.math.toarray(lifted[:dim, dim + 1]),
            -qml.math.toarray(displacement),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    @pytest.mark.parametrize("dim", [2, 4, 6])
    def test_a_zero_displacement_decouples_the_ancilla(self, dim):
        covariance = self.orthogonal_covariance(dim, seed=dim + 70)
        lifted = torch.as_tensor(
            qml.math.toarray(
                BranchCovarianceToolbox.lift_from_product_state(covariance, torch.zeros(dim, dtype=torch.float64))
            )
        )
        np.testing.assert_allclose(
            qml.math.toarray(lifted[:dim, :dim]), qml.math.toarray(covariance), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(qml.math.toarray(lifted[:dim, dim:]), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)
        parity = (-1) ** (dim // 2) * float(signed_pfaffian(covariance))
        np.testing.assert_allclose(
            qml.math.toarray(lifted[dim:, dim:]),
            parity * np.array([[0.0, 1.0], [-1.0, 0.0]]),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    @pytest.mark.parametrize("n_wires", [1, 2, 4])
    def test_the_lift_accepts_a_state_with_a_vanishing_ancilla_scale(self, n_wires):
        """``|+>^n`` has ``m = 0``, which a formula that divides by ``m`` cannot lift."""
        covariance, displacement = self.product_state_data([[np.sqrt(0.5), np.sqrt(0.5)]] * n_wires)
        dim = covariance.shape[-1]
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)
        torch.testing.assert_close(
            lifted @ lifted, -torch.eye(dim + 2, dtype=torch.float64), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        torch.testing.assert_close(
            lifted[dim, dim + 1], torch.zeros((), dtype=torch.float64), atol=ATOL_SCALAR_COMPARISON, rtol=0
        )

    @pytest.mark.parametrize("n_wires, seed", [(1, 0), (2, 1), (3, 2), (5, 3)])
    def test_the_ancilla_column_matches_its_closed_form(self, n_wires, seed):
        """The lift has ``m^2 = -d^T Lambda^2 d / d^T d`` and ``m b0 = Lambda d``."""
        covariance, displacement = self.product_state_data(self.random_amplitudes(n_wires, seed))
        dim = covariance.shape[-1]
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)
        scale = lifted[dim, dim + 1]
        torch.testing.assert_close(
            torch.abs(scale),
            torch.linalg.norm(covariance @ displacement) / torch.linalg.norm(displacement),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )
        torch.testing.assert_close(
            scale * lifted[:dim, dim],
            covariance @ displacement,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("n_wires, seed", [(8, 0), (10, 1), (12, 2)])
    def test_the_lift_stays_orthogonal_for_many_qubits(self, n_wires, seed):
        """The ancilla scale is the product of the ``|<Z_k>|``, so it shrinks with the number of
        qubits. The check runs at the round-off of double precision, which a division by that scale
        does not reach."""
        covariance, displacement = self.product_state_data(self.random_amplitudes(n_wires, seed))
        dim = covariance.shape[-1]
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)
        defect = torch.max(torch.abs(lifted @ lifted + torch.eye(dim + 2, dtype=torch.float64)))
        assert float(defect) < dim * float(torch.finfo(torch.float64).eps) * 10

    @pytest.mark.parametrize("polar_angle", [1e-8, 1e-6, 1e-5, 1e-4, 1e-3])
    def test_the_lift_is_continuous_at_a_basis_state(self, polar_angle):
        angles = torch.tensor([[polar_angle, 0.4], [np.pi, 0.0]], dtype=torch.float64)
        lifted = BranchCovarianceToolbox.lift_from_product_state(*self.product_state_from_angles(angles))
        basis_state = BranchCovarianceToolbox.lift_from_product_state(
            *self.product_state_from_angles(torch.tensor([[0.0, 0.4], [np.pi, 0.0]], dtype=torch.float64))
        )
        torch.testing.assert_close(
            lifted @ lifted, -torch.eye(6, dtype=torch.float64), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        torch.testing.assert_close(lifted, basis_state, atol=ATOL_MATRIX_COMPARISON + 2 * polar_angle, rtol=0)

    @pytest.mark.parametrize("batch_shape", [(3,), (2, 2)])
    def test_the_lift_supports_leading_batch_dimensions(self, batch_shape):
        pairs = [self.product_state_data(self.random_amplitudes(2, seed)) for seed in range(int(np.prod(batch_shape)))]
        covariances = torch.stack([pair[0] for pair in pairs]).reshape(*batch_shape, 4, 4)
        displacements = torch.stack([pair[1] for pair in pairs]).reshape(*batch_shape, 4)
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariances, displacements)
        assert tuple(lifted.shape) == batch_shape + (6, 6)
        for index in np.ndindex(*batch_shape):
            torch.testing.assert_close(
                lifted[index],
                BranchCovarianceToolbox.lift_from_product_state(covariances[index], displacements[index]),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=0,
            )

    def test_the_lift_broadcasts_one_displacement_over_a_batch_of_covariances(self):
        covariances = torch.stack([self.orthogonal_covariance(4, seed=seed) for seed in (91, 92)])
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariances, torch.zeros(4, dtype=torch.float64))
        assert tuple(lifted.shape) == (2, 6, 6)
        torch.testing.assert_close(lifted[..., :4, :4], covariances, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    @pytest.mark.parametrize(
        "covariance_shape, displacement_shape", [((4, 4), (2,)), ((3, 3), (3,)), ((4, 2), (2,)), ((4,), (4,))]
    )
    def test_the_lift_rejects_inputs_of_the_wrong_shape(self, covariance_shape, displacement_shape):
        with pytest.raises(ValueError, match="expected a"):
            BranchCovarianceToolbox.lift_from_product_state(
                torch.zeros(covariance_shape, dtype=torch.float64), torch.zeros(displacement_shape, dtype=torch.float64)
            )

    def test_the_lift_rejects_a_state_that_needs_more_than_one_ancilla_mode(self):
        """A partially mixed two-qubit covariance cannot be purified by a single ancilla mode."""
        purity = 0.6
        covariance = torch.zeros(4, 4, dtype=torch.float64)
        for qubit in range(2):
            covariance[2 * qubit, 2 * qubit + 1] = purity
            covariance[2 * qubit + 1, 2 * qubit] = -purity
        displacement = torch.zeros(4, dtype=torch.float64)
        displacement[0] = 0.5
        with pytest.raises(ValueError, match="one ancilla mode"):
            BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)

    @pytest.mark.filterwarnings("ignore:Pfaffian is not finite")
    def test_the_lift_rejects_a_covariance_with_nan(self):
        covariance = torch.full((2, 2), float("nan"), dtype=torch.float64)
        with pytest.raises(ValueError, match="one ancilla mode"):
            BranchCovarianceToolbox.lift_from_product_state(covariance, torch.zeros(2, dtype=torch.float64))

    @pytest.mark.parametrize("n_wires, seed", [(1, 0), (2, 1), (3, 2)])
    def test_the_lift_is_differentiable_in_the_state(self, n_wires, seed):
        generator = torch.Generator().manual_seed(seed)
        angles = torch.rand(n_wires, 2, dtype=torch.float64, generator=generator) * 0.8 + 0.3
        angles.requires_grad_(True)

        def lift(angles_):
            return BranchCovarianceToolbox.lift_from_product_state(*self.product_state_from_angles(angles_))

        assert torch.autograd.gradcheck(lift, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    def test_the_lift_is_differentiable_at_a_vanishing_ancilla_scale(self):
        angles = torch.tensor([[np.pi / 2, 0.3], [np.pi / 2, 1.1]], dtype=torch.float64, requires_grad=True)

        def lift(angles_):
            return BranchCovarianceToolbox.lift_from_product_state(*self.product_state_from_angles(angles_))

        assert torch.autograd.gradcheck(lift, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    @pytest.mark.parametrize("n_wires, seed", [(1, 0), (2, 1), (3, 2), (4, 3)])
    def test_the_ancilla_scale_is_the_expectation_value_of_the_parity(self, n_wires, seed):
        amplitudes = self.random_amplitudes(n_wires, seed)
        covariance, displacement = self.product_state_data(amplitudes)
        lifted = BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)
        parity = np.prod(np.abs(amplitudes[:, 0]) ** 2 - np.abs(amplitudes[:, 1]) ** 2)
        np.testing.assert_allclose(float(lifted[-2, -1]), parity, atol=ATOL_SCALAR_COMPARISON, rtol=0)

    @pytest.mark.parametrize("n_wires", [1, 2, 3, 4])
    def test_the_overlap_of_two_lifts_is_the_overlap_of_the_two_states(self, n_wires):
        """Holds only if every lift is in the same parity sector, whatever the sign of its parity."""
        states = [self.random_amplitudes(n_wires, seed) for seed in range(6)]
        lifts = [BranchCovarianceToolbox.lift_from_product_state(*self.product_state_data(state)) for state in states]
        for (state_a, lift_a), (state_b, lift_b) in itertools.combinations(zip(states, lifts), 2):
            expected = np.prod(np.abs(np.sum(state_a.conj() * state_b, axis=1)) ** 2)
            np.testing.assert_allclose(
                self.overlap_squared(lift_a, lift_b), expected, atol=ATOL_SCALAR_COMPARISON, rtol=0
            )

    def test_the_lift_rejects_batch_dimensions_that_do_not_broadcast(self):
        with pytest.raises(ValueError, match="do not broadcast"):
            BranchCovarianceToolbox.lift_from_product_state(
                torch.zeros(2, 4, 4, dtype=torch.float64), torch.zeros(3, 4, dtype=torch.float64)
            )

    def test_the_lift_of_an_empty_batch_is_empty(self):
        lifted = BranchCovarianceToolbox.lift_from_product_state(
            torch.zeros(0, 4, 4, dtype=torch.float64), torch.zeros(0, 4, dtype=torch.float64)
        )
        assert tuple(lifted.shape) == (0, 6, 6)

    def test_the_lift_rejects_a_covariance_whose_pfaffian_alone_looks_valid(self):
        """The two blocks have a product of 1, so only ``M^2 = -1`` tells that the input is invalid."""
        covariance = torch.zeros(4, 4, dtype=torch.float64)
        covariance[0, 1], covariance[1, 0] = 2.0, -2.0
        covariance[2, 3], covariance[3, 2] = 0.5, -0.5
        with pytest.raises(ValueError, match="one ancilla mode"):
            BranchCovarianceToolbox.lift_from_product_state(covariance, torch.zeros(4, dtype=torch.float64))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")
    def test_the_lift_stays_on_the_device_of_the_input(self):
        covariance, displacement = self.product_state_data(self.random_amplitudes(3, seed=4))
        on_cuda = BranchCovarianceToolbox.lift_from_product_state(covariance.to("cuda"), displacement.to("cuda"))
        assert on_cuda.device.type == "cuda"
        torch.testing.assert_close(
            on_cuda.cpu(),
            BranchCovarianceToolbox.lift_from_product_state(covariance, displacement),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("n_wires, seed", [(2, 0), (3, 1), (5, 2), (8, 3)])
    def test_the_lift_accepts_a_product_state_in_single_precision(self, n_wires, seed):
        """The validity check must follow the precision of the input."""
        covariance, displacement = self.product_state_data(self.random_amplitudes(n_wires, seed))
        lifted = BranchCovarianceToolbox.lift_from_product_state(
            covariance.to(torch.float32), displacement.to(torch.float32)
        )
        reference = BranchCovarianceToolbox.lift_from_product_state(covariance, displacement)
        assert lifted.dtype == torch.float32
        torch.testing.assert_close(
            lifted.to(torch.float64), reference, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    def test_the_lift_returns_the_input_backend_and_dtype(self):
        covariance = self.orthogonal_covariance(4, seed=101)
        displacement = torch.zeros(4, dtype=torch.float64)
        assert isinstance(BranchCovarianceToolbox.lift_from_product_state(covariance, displacement), torch.Tensor)
        assert isinstance(
            BranchCovarianceToolbox.lift_from_product_state(covariance.numpy(), displacement.numpy()), np.ndarray
        )
        assert BranchCovarianceToolbox.lift_from_product_state(
            covariance.to(torch.float32), displacement.to(torch.float32)
        ).dtype == (torch.float32)

    @pytest.mark.parametrize("dim", [4, 6, 8])
    def test_the_transition_covariance_of_a_branch_with_itself_is_that_branch(self, dim):
        covariance = self.orthogonal_covariance(dim, seed=dim)
        gamma = BranchCovarianceToolbox.transition_cov(covariance, covariance)
        np.testing.assert_allclose(
            qml.math.toarray(gamma),
            qml.math.toarray(covariance.to(torch.complex128)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    @pytest.mark.parametrize("dim", [4, 6, 8])
    def test_the_transition_covariance_is_antisymmetric_with_a_zero_diagonal(self, dim):
        """Pfaffian routines are only defined on antisymmetric input, and the raw projector form
        has a nonzero imaginary diagonal that the antisymmetrization is there to remove."""
        gamma = BranchCovarianceToolbox.transition_cov(
            self.orthogonal_covariance(dim, seed=dim), self.orthogonal_covariance(dim, seed=dim + 5)
        )
        gamma = torch.as_tensor(qml.math.toarray(gamma))
        np.testing.assert_allclose(
            qml.math.toarray(gamma + gamma.transpose(-1, -2)), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(qml.math.toarray(torch.diagonal(gamma)), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    def test_the_transition_covariance_broadcasts_into_a_pair_grid(self):
        """One call must give the same grid as the per-pair loop it replaces."""
        covariances = torch.stack([self.orthogonal_covariance(6, seed=seed) for seed in (1, 2, 3)])
        grid = torch.as_tensor(
            qml.math.toarray(BranchCovarianceToolbox.transition_cov(covariances[:, None], covariances[None, :]))
        )
        assert tuple(grid.shape) == (3, 3, 6, 6)
        for row in range(3):
            for column in range(3):
                np.testing.assert_allclose(
                    qml.math.toarray(grid[row, column]),
                    qml.math.toarray(BranchCovarianceToolbox.transition_cov(covariances[row], covariances[column])),
                    atol=ATOL_MATRIX_COMPARISON,
                    rtol=0,
                )

    def test_the_marker_rescale_matches_an_explicit_rescale(self):
        """The marker row and column are multiplied by ``-i`` before antisymmetrization, so the
        marker entry itself picks up ``-i`` once and the crossing entry twice."""
        cov_a = self.orthogonal_covariance(6, seed=21)
        cov_b = self.orthogonal_covariance(6, seed=22)
        marker = 5
        plain = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.transition_cov(cov_a, cov_b)))
        marked = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.transition_cov(cov_a, cov_b, marker=marker)))
        expected = plain.clone()
        expected[marker, :] = expected[marker, :] * (-1j)
        expected[:, marker] = expected[:, marker] * (-1j)
        expected = 0.5 * (expected - expected.transpose(-1, -2))
        np.testing.assert_allclose(
            qml.math.toarray(marked), qml.math.toarray(expected), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )

    def test_the_transition_covariance_of_an_orthogonal_pair_stays_finite(self):
        """Orthogonal branches make the projector sum singular. The pseudo-inverse must return a
        finite (meaningless, later reweighted to zero) result rather than raise or produce NaN."""
        cov_a = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([0, 0]), 4)
        cov_b = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([1, 1]), 4)
        assert self.overlap_squared(cov_a, cov_b) == pytest.approx(0.0, abs=ATOL_SCALAR_COMPARISON)
        gamma = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.transition_cov(cov_a, cov_b)))
        assert torch.isfinite(gamma.real).all() and torch.isfinite(gamma.imag).all()

    def test_the_transition_covariance_returns_the_input_backend(self):
        cov_a, cov_b = self.orthogonal_covariance(4, seed=33), self.orthogonal_covariance(4, seed=34)
        assert isinstance(BranchCovarianceToolbox.transition_cov(cov_a, cov_b), torch.Tensor)
        from_numpy = BranchCovarianceToolbox.transition_cov(cov_a.numpy(), cov_b.numpy())
        assert isinstance(from_numpy, np.ndarray)
        np.testing.assert_allclose(
            from_numpy,
            qml.math.toarray(BranchCovarianceToolbox.transition_cov(cov_a, cov_b)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    def test_the_transition_covariance_preserves_the_working_precision(self):
        cov_a = self.orthogonal_covariance(4, seed=31).to(torch.complex64)
        cov_b = self.orthogonal_covariance(4, seed=32).to(torch.complex64)
        assert BranchCovarianceToolbox.transition_cov(cov_a, cov_b).dtype == torch.complex64
        assert (
            BranchCovarianceToolbox.transition_cov(cov_a.to(torch.complex128), cov_b.to(torch.complex128)).dtype
            == torch.complex128
        )

    @pytest.mark.parametrize("dim, j, k", [(4, 0, 1), (6, 0, 2), (8, 1, 3), (8, 0, 3)])
    def test_conditioning_pins_the_projected_modes_and_zeroes_the_cross_block(self, dim, j, k):
        conditioned = torch.as_tensor(
            qml.math.toarray(
                BranchCovarianceToolbox.condition_occupied(self.orthogonal_covariance(dim, seed=dim + j), j, k)
            )
        )
        occupied = [2 * j, 2 * j + 1, 2 * k, 2 * k + 1]
        rest = [mode for mode in range(dim) if mode not in occupied]
        np.testing.assert_allclose(
            qml.math.toarray(conditioned[np.ix_(occupied, occupied)]),
            OCCUPIED_BLOCK,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )
        np.testing.assert_allclose(
            qml.math.toarray(conditioned[np.ix_(occupied, rest)]), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        np.testing.assert_allclose(
            qml.math.toarray(conditioned[np.ix_(rest, occupied)]), 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0
        )

    @pytest.mark.parametrize("dim, j, k", [(6, 0, 2), (8, 1, 3)])
    def test_the_conditioned_rest_block_is_the_schur_complement(self, dim, j, k):
        """The back-action term ``C + B^T (A + Lambda_occ)^{-1} B`` recomputed independently."""
        covariance = self.orthogonal_covariance(dim, seed=dim * 7 + j)
        conditioned = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.condition_occupied(covariance, j, k)))
        occupied = [2 * j, 2 * j + 1, 2 * k, 2 * k + 1]
        rest = [mode for mode in range(dim) if mode not in occupied]
        block_a = covariance.numpy()[np.ix_(occupied, occupied)]
        block_b = covariance.numpy()[np.ix_(occupied, rest)]
        block_c = covariance.numpy()[np.ix_(rest, rest)]
        expected = block_c + block_b.T @ np.linalg.inv(block_a + OCCUPIED_BLOCK) @ block_b
        np.testing.assert_allclose(
            qml.math.toarray(conditioned[np.ix_(rest, rest)]),
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("dim, j, k", [(4, 0, 1), (6, 0, 2)])
    def test_the_conditioned_covariance_is_antisymmetric(self, dim, j, k):
        conditioned = torch.as_tensor(
            qml.math.toarray(
                BranchCovarianceToolbox.condition_occupied(self.orthogonal_covariance(dim, seed=dim + 200), j, k)
            )
        )
        np.testing.assert_allclose(
            qml.math.toarray(conditioned + conditioned.transpose(-1, -2)),
            0.0,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    def test_conditioning_an_already_occupied_basis_state_is_idempotent(self):
        """Projecting ``|1 1>`` onto occupied must leave it exactly where it is."""
        covariance = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([1, 1]), 4)
        conditioned = BranchCovarianceToolbox.condition_occupied(covariance, 0, 1)
        np.testing.assert_allclose(
            qml.math.toarray(conditioned), qml.math.toarray(covariance), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )

    def test_conditioning_a_vanishing_branch_stays_finite(self):
        """``|0 0>`` has zero weight in the occupied sector, which makes ``A + Lambda_occ``
        singular. The pseudo-inverse must give a finite result for the branch that is pruned next,
        rather than raising or producing NaN."""
        covariance = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([0, 0, 1]), 6)
        conditioned = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.condition_occupied(covariance, 0, 1)))
        assert torch.isfinite(conditioned).all()
        np.testing.assert_allclose(
            qml.math.toarray(conditioned[:4, :4]), OCCUPIED_BLOCK, atol=ATOL_MATRIX_COMPARISON, rtol=0
        )

    def test_conditioning_supports_leading_batch_dimensions(self):
        covariances = torch.stack([self.orthogonal_covariance(6, seed=seed) for seed in (41, 42, 43)])
        batched = torch.as_tensor(qml.math.toarray(BranchCovarianceToolbox.condition_occupied(covariances, 0, 2)))
        assert tuple(batched.shape) == (3, 6, 6)
        for index in range(3):
            np.testing.assert_allclose(
                qml.math.toarray(batched[index]),
                qml.math.toarray(BranchCovarianceToolbox.condition_occupied(covariances[index], 0, 2)),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=0,
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")
    def test_conditioning_stays_on_the_device_of_the_input(self):
        covariances = torch.stack([self.orthogonal_covariance(8, seed=seed) for seed in range(3)])
        on_cuda = BranchCovarianceToolbox.condition_occupied(covariances.to("cuda"), 0, 2)
        assert on_cuda.device.type == "cuda"
        torch.testing.assert_close(
            on_cuda.cpu(),
            BranchCovarianceToolbox.condition_occupied(covariances, 0, 2),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_conditioning_returns_the_input_backend(self):
        covariance = self.orthogonal_covariance(4, seed=51)
        assert isinstance(BranchCovarianceToolbox.condition_occupied(covariance, 0, 1), torch.Tensor)
        assert isinstance(BranchCovarianceToolbox.condition_occupied(covariance.numpy(), 0, 1), np.ndarray)

    def test_conditioning_promotes_an_integer_covariance_instead_of_truncating_it(self):
        """The Schur back-action is generally non-integral. Casting the result back to an integer
        input dtype would floor it to zero, so the promoted precision has to be the one returned.

        The fixture is chosen so the back-action is genuinely fractional (2/3): a basis-state
        covariance would have an integral one and would pass either way.
        """
        covariance = torch.tensor(
            [
                [0, 2, 1, 0, 0, 0],
                [-2, 0, 0, 0, 1, 0],
                [-1, 0, 0, 3, 0, 0],
                [0, 0, -3, 0, 0, 1],
                [0, -1, 0, 0, 0, 2],
                [0, 0, 0, -1, -2, 0],
            ],
            dtype=torch.int64,
        )
        conditioned = BranchCovarianceToolbox.condition_occupied(covariance, 0, 2)
        reference = BranchCovarianceToolbox.condition_occupied(covariance.to(torch.float64), 0, 2)
        assert conditioned.dtype == torch.float64
        np.testing.assert_allclose(
            qml.math.toarray(conditioned), qml.math.toarray(reference), atol=ATOL_MATRIX_COMPARISON, rtol=0
        )
        rest = [2, 3]
        assert np.abs(qml.math.toarray(reference)[np.ix_(rest, rest)]).max() > 0.1

    def test_conditioning_promotes_an_integer_numpy_covariance_on_its_own_backend(self):
        covariance = np.zeros((4, 4), dtype=np.int64)
        covariance[0, 1], covariance[1, 0] = 1, -1
        covariance[2, 3], covariance[3, 2] = 1, -1
        conditioned = BranchCovarianceToolbox.condition_occupied(covariance, 0, 1)
        assert isinstance(conditioned, np.ndarray)
        assert conditioned.dtype == np.float64

    @pytest.mark.parametrize("j, k", [(0, 3), (-1, 1), (0, -2), (3, 0)])
    def test_conditioning_refuses_qubits_outside_the_covariance(self, j, k):
        """A negative index would wrap around and an oversized one would fail deep inside
        ``index_select``; both should be named at the boundary instead."""
        covariance = self.orthogonal_covariance(6, seed=57)
        with pytest.raises(ValueError, match="out of range"):
            BranchCovarianceToolbox.condition_occupied(covariance, j, k)

    def test_conditioning_refuses_a_complex_covariance(self):
        """The Schur complement below is real, so a complex input would lose its imaginary part
        silently. That is the same class of defect the torchpfaffian floor bump exists to fix."""
        covariance = self.orthogonal_covariance(4, seed=53).to(torch.complex128)
        with pytest.raises(ValueError, match="expects a real covariance"):
            BranchCovarianceToolbox.condition_occupied(covariance, 0, 1)

    def test_the_degeneracy_threshold_is_unchanged_at_complex128(self):
        """The published certificate is a complex128 certificate; the dtype-aware form must not
        move the value it was calibrated at."""
        assert BranchCovarianceToolbox.degenerate_overlap_tol(torch.complex128) == pytest.approx(
            BranchCovarianceToolbox.DEGENERATE_OVERLAP_TOL, rel=RTOL_SCALAR_COMPARISON
        )
        assert isinstance(BranchCovarianceToolbox.DEGENERATE_OVERLAP_TOL, float)

    @pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64])
    def test_the_degeneracy_threshold_is_a_probability(self, dtype):
        assert 0.0 < BranchCovarianceToolbox.degenerate_overlap_tol(dtype) < 1.0

    def test_the_degeneracy_threshold_loosens_as_precision_drops(self):
        assert BranchCovarianceToolbox.degenerate_overlap_tol(
            torch.complex64
        ) > BranchCovarianceToolbox.degenerate_overlap_tol(torch.complex128)

    @pytest.mark.parametrize(
        "tensor_dtype, expected_dtype",
        [(torch.complex64, torch.complex64), (torch.complex128, torch.complex128), (torch.float32, torch.complex64)],
    )
    def test_the_degeneracy_threshold_accepts_a_tensor_reference(self, tensor_dtype, expected_dtype):
        reference = torch.zeros(2, 2, dtype=tensor_dtype)
        assert BranchCovarianceToolbox.degenerate_overlap_tol(reference) == pytest.approx(
            BranchCovarianceToolbox.degenerate_overlap_tol(expected_dtype), rel=RTOL_SCALAR_COMPARISON
        )

    def test_the_degeneracy_threshold_refuses_a_precision_with_no_sound_value(self, monkeypatch):
        """No dtype torch ships reaches this, but the guard is what keeps the certificate from
        silently becoming vacuous if the scaling is ever retuned."""
        monkeypatch.setattr(BranchCovarianceToolbox, "_TOL_EPS_EXPONENT", 1.0)
        with pytest.raises(ValueError, match="no sound degeneracy threshold"):
            BranchCovarianceToolbox.degenerate_overlap_tol(torch.complex64)

    def test_the_degeneracy_threshold_bounds_the_conditioning_error(self):
        """Calibration pin for ``_TOL_EPS_EXPONENT``.

        The overlap-normalized path loses accuracy like ``eps / overlap``, so the threshold and the
        worst-case error at the threshold are two ends of one budget. This measures the law at
        complex64 against a complex128 reference and checks that the threshold the module derives
        leaves the error where the docstring claims it does.
        """
        dim = 8
        generator = torch.Generator().manual_seed(7)
        rotation_generator = torch.randn(dim, dim, dtype=torch.float64, generator=generator)
        rotation_generator = rotation_generator - rotation_generator.T
        cov_a = CovarianceMatrixToolbox.basis_state_covariance_block(torch.zeros(dim // 2, dtype=torch.long))

        ratios = []
        for angle in np.linspace(0.0, np.pi / 2, 60):
            rotation = torch.matrix_exp(angle * rotation_generator)
            cov_b = rotation.T @ cov_a @ rotation
            overlap = self.overlap_squared(cov_a, cov_b)
            if not CALIBRATION_OVERLAP_RANGE[0] < overlap < CALIBRATION_OVERLAP_RANGE[1]:
                continue
            reference = BranchCovarianceToolbox.transition_cov(cov_a.to(torch.complex128), cov_b.to(torch.complex128))
            low = BranchCovarianceToolbox.transition_cov(cov_a.to(torch.complex64), cov_b.to(torch.complex64))
            error = float(torch.linalg.norm(low.to(torch.complex128) - reference) / torch.linalg.norm(reference))
            ratios.append(error * overlap / float(torch.finfo(torch.complex64).eps))

        assert len(ratios) >= 10
        assert max(ratios) < MAX_CONDITIONING_RATIO
        tolerance = BranchCovarianceToolbox.degenerate_overlap_tol(torch.complex64)
        implied_error = max(ratios) * float(torch.finfo(torch.complex64).eps) / tolerance
        assert implied_error < MAX_ERROR_AT_THRESHOLD

    def test_conditioning_the_same_qubit_against_itself_is_rejected(self):
        covariance = self.orthogonal_covariance(6, seed=301)
        with pytest.raises(ValueError, match="two distinct qubits"):
            BranchCovarianceToolbox.condition_occupied(covariance, 1, 1)
