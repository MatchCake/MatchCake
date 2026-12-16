import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.operations.single_particle_transition_matrices import (
    SingleParticleTransitionMatrixOperation,
)
from matchcake.operations.state_preparation import ProductState
from matchcake.utils import signed_pfaffian_complex
from matchcake.utils.covariance_matrix_toolbox import CovarianceMatrixToolbox
from matchcake.utils.majorana import get_majorana

from ..configs import (
    ATOL_MATRIX_COMPARISON,
    ATOL_SCALAR_COMPARISON,
    GRADCHECK_ATOL,
    GRADCHECK_EPS,
    RTOL_MATRIX_COMPARISON,
    RTOL_SCALAR_COMPARISON,
    TEST_SEED,
)


class TestCovarianceMatrixToolbox:
    @staticmethod
    def random_covariance(n_modes: int, seed: int, batch_size=None) -> np.ndarray:
        """Build a random valid covariance matrix by rotating random polarizations.

        :param n_modes: Number of modes.
        :type n_modes: int
        :param seed: Seed of the random generator.
        :type seed: int
        :param batch_size: Optional leading batch size.
        :type batch_size: Optional[int]
        :return: Real antisymmetric matrix of shape ``(2 * n_modes, 2 * n_modes)`` or batched.
        :rtype: np.ndarray
        """
        rng = np.random.default_rng(seed)
        shape = (n_modes,) if batch_size is None else (batch_size, n_modes)
        polarizations = rng.uniform(-1.0, 1.0, size=shape)
        rotation = SingleParticleTransitionMatrixOperation.random_params(
            batch_size=batch_size, wires=list(range(n_modes)), seed=seed
        ).real
        block = np.asarray(CovarianceMatrixToolbox.from_polarizations(polarizations))
        return np.einsum("...ij,...ik,...kl->...jl", rotation, block, rotation)

    @staticmethod
    def reconstruct(sptm, polarizations):
        """Return ``R^T Lambda_D R`` in the backend of the inputs.

        :param sptm: Transition matrix of shape ``(..., 2m, 2m)``.
        :param polarizations: Polarizations of shape ``(..., m)``.
        :return: The reconstructed covariance matrix.
        """
        block = CovarianceMatrixToolbox.from_polarizations(polarizations)
        if isinstance(sptm, torch.Tensor):
            return torch.einsum("...ji,...jk,...kl->...il", sptm, block, sptm)
        return np.einsum("...ji,...jk,...kl->...il", sptm, block, sptm)

    @staticmethod
    def random_product_moments(n_modes: int, seed: int, batch_size=None, requires_grad=False):
        """Covariance matrix and displacement vector of a random product state evolved by a random rotation.

        :param n_modes: Number of modes.
        :type n_modes: int
        :param seed: Seed of the random generator.
        :type seed: int
        :param batch_size: Optional leading batch size.
        :type batch_size: Optional[int]
        :param requires_grad: Whether the moments are torch tensors that require a gradient.
        :type requires_grad: bool
        :return: The covariance matrix and the displacement vector.
        """
        rng = np.random.default_rng(seed)
        shape = ((n_modes,) if batch_size is None else (batch_size, n_modes)) + (2,)
        amplitudes = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        amplitudes = amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)
        state = ProductState(amplitudes, wires=range(n_modes))
        rotation = SingleParticleTransitionMatrixOperation.random_params(wires=list(range(n_modes)), seed=seed).real
        covariance = np.einsum("ij,...ik,kl->...jl", rotation, np.asarray(state.covariance_matrix), rotation)
        displacement = np.einsum("ij,...i->...j", rotation, np.asarray(state.displacement_vector))
        if requires_grad:
            return torch.tensor(covariance, requires_grad=True), torch.tensor(displacement, requires_grad=True)
        return covariance, displacement

    @staticmethod
    def product_state_moments(angles: torch.Tensor):
        """Covariance matrix and displacement vector of the product state with the given Bloch angles.

        :param angles: Polar and azimuthal angles, shape ``(n, 2)``.
        :type angles: torch.Tensor
        :return: The covariance matrix and the displacement vector.
        """
        thetas, phis = angles[:, 0], angles[:, 1]
        amplitudes = torch.stack([torch.cos(thetas / 2) + 0j, torch.sin(thetas / 2) * torch.exp(1j * phis)], dim=-1)
        state = ProductState(amplitudes, wires=range(len(angles)))
        return state.covariance_matrix, state.displacement_vector

    @pytest.mark.parametrize("polarizations", [[1.0], [1.0, -1.0], [0.3, -0.7, 0.0], [[0.5, 0.5], [-0.2, 1.0]]])
    def test_from_polarizations_entries(self, polarizations):
        polarizations = np.asarray(polarizations)
        covariance = CovarianceMatrixToolbox.from_polarizations(polarizations)
        n_modes = polarizations.shape[-1]
        expected = np.zeros(polarizations.shape[:-1] + (2 * n_modes, 2 * n_modes))
        for mode in range(n_modes):
            expected[..., 2 * mode, 2 * mode + 1] = -polarizations[..., mode]
            expected[..., 2 * mode + 1, 2 * mode] = polarizations[..., mode]
        np.testing.assert_allclose(covariance, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_from_polarizations_matches_basis_state_convention(self):
        bits = np.array([0, 1, 1, 0])
        expected = ProductState.from_basis_state(bits, wires=range(4)).covariance_matrix
        covariance = CovarianceMatrixToolbox.from_polarizations((-1.0) ** bits)
        np.testing.assert_allclose(
            covariance, np.asarray(expected), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_from_polarizations_preserves_backend_and_dtype(self, dtype):
        polarizations = torch.tensor([0.1, -0.4], dtype=dtype)
        covariance = CovarianceMatrixToolbox.from_polarizations(polarizations)
        assert isinstance(covariance, torch.Tensor)
        assert covariance.dtype == dtype
        assert isinstance(CovarianceMatrixToolbox.from_polarizations(np.array([0.1, -0.4])), np.ndarray)

    @pytest.mark.parametrize("n_modes, batch_size", [(1, None), (2, None), (4, None), (3, 2), (5, 3)])
    def test_block_diagonalize_reconstructs_input(self, n_modes, batch_size):
        covariance = self.random_covariance(n_modes, TEST_SEED, batch_size)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        np.testing.assert_allclose(
            self.reconstruct(sptm, polarizations), covariance, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("n_modes, batch_size", [(2, None), (4, None), (3, 2)])
    def test_block_diagonalize_returns_special_orthogonal_sptm(self, n_modes, batch_size):
        covariance = self.random_covariance(n_modes, TEST_SEED + 1, batch_size)
        sptm, _ = CovarianceMatrixToolbox.block_diagonalize(covariance)
        identity = np.broadcast_to(np.eye(2 * n_modes), sptm.shape)
        np.testing.assert_allclose(
            sptm @ np.swapaxes(sptm, -1, -2), identity, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            np.linalg.det(sptm), np.ones(sptm.shape[:-2]), atol=ATOL_SCALAR_COMPARISON, rtol=RTOL_SCALAR_COMPARISON
        )

    @pytest.mark.parametrize("n_modes", [2, 3, 5])
    def test_block_diagonalize_produces_block_diagonal_form(self, n_modes):
        covariance = self.random_covariance(n_modes, TEST_SEED + 2)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        rotated = sptm @ covariance @ sptm.T
        np.testing.assert_allclose(
            rotated,
            CovarianceMatrixToolbox.from_polarizations(polarizations),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_block_diagonalize_recovers_polarization_magnitudes(self):
        rng = np.random.default_rng(TEST_SEED)
        expected = rng.uniform(-1.0, 1.0, size=4)
        covariance = self.random_covariance(4, TEST_SEED + 3)
        # The random covariance was built from the polarizations drawn first with the same seed.
        rotation = SingleParticleTransitionMatrixOperation.random_params(wires=list(range(4)), seed=TEST_SEED + 3).real
        covariance = rotation.T @ CovarianceMatrixToolbox.from_polarizations(expected) @ rotation
        _, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        np.testing.assert_allclose(
            np.sort(np.abs(polarizations)),
            np.sort(np.abs(expected)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "covariance",
        [
            np.zeros((4, 4)),
            CovarianceMatrixToolbox.from_polarizations(np.array([1.0, 1.0, 1.0])),
            CovarianceMatrixToolbox.from_polarizations(np.array([1.0, -1.0, 0.0, 0.0])),
            CovarianceMatrixToolbox.from_polarizations(np.array([0.5, 0.5, -0.5])),
        ],
    )
    def test_block_diagonalize_handles_degenerate_inputs(self, covariance):
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        np.testing.assert_allclose(
            self.reconstruct(sptm, polarizations), covariance, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            sptm @ sptm.T, np.eye(sptm.shape[-1]), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(np.linalg.det(sptm), 1.0, atol=ATOL_SCALAR_COMPARISON, rtol=RTOL_SCALAR_COMPARISON)

    def test_block_diagonalize_rotated_maximally_mixed_pair(self):
        rotation = SingleParticleTransitionMatrixOperation.random_params(wires=[0, 1, 2], seed=TEST_SEED).real
        covariance = rotation.T @ CovarianceMatrixToolbox.from_polarizations(np.array([0.0, 0.0, 1.0])) @ rotation
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        np.testing.assert_allclose(
            self.reconstruct(sptm, polarizations), covariance, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            np.sort(np.abs(polarizations)), [0.0, 0.0, 1.0], atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_block_diagonalize_preserves_backend_and_dtype(self, dtype):
        covariance = torch.tensor(self.random_covariance(3, TEST_SEED), dtype=dtype)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        assert isinstance(sptm, torch.Tensor) and sptm.dtype == dtype
        assert isinstance(polarizations, torch.Tensor) and polarizations.dtype == dtype
        sptm_np, polarizations_np = CovarianceMatrixToolbox.block_diagonalize(np.asarray(covariance))
        assert isinstance(sptm_np, np.ndarray) and isinstance(polarizations_np, np.ndarray)

    def test_block_diagonalize_accepts_complex_input_with_zero_imaginary_part(self):
        covariance = self.random_covariance(2, TEST_SEED).astype(complex)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        np.testing.assert_allclose(
            self.reconstruct(sptm.real, polarizations.real),
            covariance.real,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("n_modes, batch_size", [(2, None), (3, None), (2, 2)])
    def test_block_diagonalize_gradient_of_reconstruction(self, n_modes, batch_size):
        covariance = torch.tensor(self.random_covariance(n_modes, TEST_SEED + 4, batch_size), requires_grad=True)

        def reconstruction(raw):
            antisymmetric = 0.5 * (raw - raw.mT)
            sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(antisymmetric)
            return self.reconstruct(sptm, polarizations)

        assert torch.autograd.gradcheck(
            reconstruction, (covariance,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, raise_exception=True
        )

    def test_block_diagonalize_gradient_of_gauge_invariant_loss(self):
        covariance = torch.tensor(self.random_covariance(3, TEST_SEED + 5), requires_grad=True)
        weight = torch.tensor(np.random.default_rng(TEST_SEED).normal(size=(6, 6)))

        def loss(raw):
            antisymmetric = 0.5 * (raw - raw.mT)
            sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(antisymmetric)
            evolved = sptm.mT @ CovarianceMatrixToolbox.from_polarizations(polarizations) @ sptm
            return torch.sum(weight * evolved) + torch.sum(polarizations**2)

        assert torch.autograd.gradcheck(
            loss, (covariance,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, raise_exception=True
        )

    def test_block_diagonalize_gradient_at_pure_degenerate_point(self):
        # Every mode of a pure state has polarization +-1, a degenerate point of the decomposition. Along the
        # physical perturbations (rotations of the state) a loss on the reconstructed covariance matrix still
        # has a well-defined gradient, checked against finite differences with respect to the rotation angles.
        generator_indices = torch.triu_indices(6, 6, offset=1)
        initial = CovarianceMatrixToolbox.from_polarizations(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
        weight = torch.tensor(np.random.default_rng(TEST_SEED).normal(size=(6, 6)))

        def loss(angles):
            generator = torch.zeros(6, 6, dtype=angles.dtype)
            generator = generator.index_put((generator_indices[0], generator_indices[1]), angles)
            rotation = torch.linalg.matrix_exp(generator - generator.mT)
            covariance = rotation.mT @ initial @ rotation
            sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
            evolved = sptm.mT @ CovarianceMatrixToolbox.from_polarizations(polarizations) @ sptm
            return torch.sum(weight * evolved)

        angles = torch.tensor(np.random.default_rng(TEST_SEED + 1).normal(size=15), requires_grad=True)
        assert torch.autograd.gradcheck(loss, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, raise_exception=True)

    def test_block_diagonalize_gradient_projects_gauge_directions(self):
        # The polarization gradient alone must map to a block-diagonal gradient in the rotated frame.
        covariance = torch.tensor(self.random_covariance(3, TEST_SEED + 6), requires_grad=True)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(covariance)
        (gradient,) = torch.autograd.grad(torch.sum(polarizations * torch.arange(1.0, 4.0)), covariance)
        rotated = (sptm @ gradient @ sptm.mT).detach().numpy()
        expected = np.zeros((6, 6))
        for mode in range(3):
            expected[2 * mode, 2 * mode + 1] = -0.5 * (mode + 1)
            expected[2 * mode + 1, 2 * mode] = 0.5 * (mode + 1)
        np.testing.assert_allclose(rotated, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    def test_from_polarizations_promotes_integer_polarizations(self):
        covariance = CovarianceMatrixToolbox.from_polarizations([1, 0, -1])
        assert np.issubdtype(covariance.dtype, np.floating)
        np.testing.assert_allclose(
            covariance, CovarianceMatrixToolbox.from_polarizations([1.0, 0.0, -1.0]), atol=ATOL_MATRIX_COMPARISON
        )

    def test_block_diagonalize_promotes_integer_input(self):
        integer_covariance = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(integer_covariance)
        assert np.issubdtype(sptm.dtype, np.floating)
        assert np.issubdtype(polarizations.dtype, np.floating)
        np.testing.assert_allclose(
            self.reconstruct(sptm, polarizations), integer_covariance, atol=ATOL_MATRIX_COMPARISON
        )

    def test_block_diagonalize_returns_real_for_complex_input(self):
        real_covariance = self.random_covariance(2, TEST_SEED + 7)
        sptm, polarizations = CovarianceMatrixToolbox.block_diagonalize(
            torch.tensor(real_covariance).to(torch.complex128)
        )
        assert sptm.dtype == torch.float64
        assert polarizations.dtype == torch.float64
        np.testing.assert_allclose(
            self.reconstruct(sptm, polarizations).numpy(),
            real_covariance,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @staticmethod
    def dense_entropy(density_matrix: np.ndarray) -> float:
        """Von Neumann entropy of a dense density matrix from its spectrum.

        :param density_matrix: Density matrix of shape ``(2^m, 2^m)``.
        :type density_matrix: np.ndarray
        :return: The entropy in nats.
        :rtype: float
        """
        eigenvalues = np.linalg.eigvalsh(density_matrix)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        return float(-np.sum(eigenvalues * np.log(eigenvalues)))

    def test_displacement_vector_of_product_state(self):
        rng = np.random.default_rng(TEST_SEED)
        amplitudes = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
        amplitudes = amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)
        state = ProductState(amplitudes, wires=range(3)).state_vector().reshape(-1)
        expected = [np.real(state.conj() @ get_majorana(index, 3) @ state) for index in range(6)]
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.displacement_vector(amplitudes, range(3)),
            expected,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_displacement_vector_gradient(self):
        rng = np.random.default_rng(TEST_SEED)
        amplitudes = torch.tensor(rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2)), requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda raw: CovarianceMatrixToolbox.displacement_vector(raw, range(3)),
            (amplitudes,),
            eps=GRADCHECK_EPS,
            atol=GRADCHECK_ATOL,
        )

    def test_majorana_indices(self):
        np.testing.assert_array_equal(CovarianceMatrixToolbox.majorana_indices([2, 0]), [4, 5, 0, 1])

    @pytest.mark.parametrize(
        "wire_indices, expected",
        [([0], True), ([1, 2, 3], True), ([0, 2], False), ([1, 0], False), ([], False), ([2, 2], False)],
    )
    def test_are_wires_contiguous(self, wire_indices, expected):
        assert CovarianceMatrixToolbox.are_wires_contiguous(wire_indices) is expected

    @pytest.mark.parametrize("wire_indices", [[0], [1, 2], [0, 1, 2, 3]])
    def test_validate_reduced_wire_indices_accepts_contiguous_blocks(self, wire_indices):
        CovarianceMatrixToolbox.validate_reduced_wire_indices(wire_indices)

    @pytest.mark.parametrize("wire_indices", [[0, 2], [1, 0]])
    def test_validate_reduced_wire_indices_needs_opt_in_for_gaps(self, wire_indices):
        with pytest.raises(ValueError, match="not a contiguous block"):
            CovarianceMatrixToolbox.validate_reduced_wire_indices(wire_indices)
        CovarianceMatrixToolbox.validate_reduced_wire_indices(wire_indices, allow_gaps=True)

    @pytest.mark.parametrize("wire_indices, message", [([], "At least one wire"), ([1, 1], "distinct")])
    def test_validate_reduced_wire_indices_rejects_empty_and_repeated(self, wire_indices, message):
        with pytest.raises(ValueError, match=message):
            CovarianceMatrixToolbox.validate_reduced_wire_indices(wire_indices, allow_gaps=True)

    @pytest.mark.parametrize("batch_size", [None, 2])
    def test_reduce_is_principal_submatrix(self, batch_size):
        covariance = self.random_covariance(4, TEST_SEED, batch_size)
        reduced = CovarianceMatrixToolbox.reduce(covariance, [1, 3])
        indices = [2, 3, 6, 7]
        np.testing.assert_array_equal(reduced, covariance[..., indices, :][..., :, indices])
        reduced_t = CovarianceMatrixToolbox.reduce(torch.tensor(covariance, dtype=torch.float32), [1, 3])
        assert isinstance(reduced_t, torch.Tensor) and reduced_t.dtype == torch.float32

    @pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
    def test_mode_polarizations_recovers_magnitudes(self, batch_shape):
        rng = np.random.default_rng(TEST_SEED)
        expected = rng.uniform(-1.0, 1.0, size=batch_shape + (3,))
        rotation = SingleParticleTransitionMatrixOperation.random_params(wires=[0, 1, 2], seed=TEST_SEED).real
        covariance = np.einsum(
            "ij,...ik,kl->...jl", rotation, CovarianceMatrixToolbox.from_polarizations(expected), rotation
        )
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.mode_polarizations(covariance),
            np.sort(np.abs(expected), axis=-1),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_spectral_functions_preserve_backend_and_dtype(self, dtype):
        covariance = self.random_covariance(2, TEST_SEED)
        for function in (
            CovarianceMatrixToolbox.mode_polarizations,
            CovarianceMatrixToolbox.von_neumann_entropy,
            CovarianceMatrixToolbox.purity,
        ):
            result = function(torch.tensor(covariance, dtype=dtype))
            assert isinstance(result, torch.Tensor) and result.dtype == dtype
            assert isinstance(function(covariance), np.ndarray)

    @pytest.mark.parametrize("n_modes, batch_size", [(1, None), (2, None), (3, None), (3, 2)])
    def test_entropy_and_purity_match_dense_spectrum(self, n_modes, batch_size):
        covariance = self.random_covariance(n_modes, TEST_SEED + 8, batch_size)
        density = np.asarray(CovarianceMatrixToolbox.to_density_matrix(covariance))
        flat_density = density.reshape(-1, 2**n_modes, 2**n_modes)
        expected_entropy = np.array([self.dense_entropy(rho) for rho in flat_density])
        expected_purity = np.array([np.real(np.trace(rho @ rho)) for rho in flat_density])
        np.testing.assert_allclose(
            np.reshape(CovarianceMatrixToolbox.von_neumann_entropy(covariance), -1),
            expected_entropy,
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )
        np.testing.assert_allclose(
            np.reshape(CovarianceMatrixToolbox.purity(covariance), -1),
            expected_purity,
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_entropy_base(self):
        covariance = CovarianceMatrixToolbox.from_polarizations(np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.von_neumann_entropy(covariance, base=2),
            2.0,
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.von_neumann_entropy(covariance),
            2.0 * np.log(2.0),
            atol=ATOL_SCALAR_COMPARISON,
            rtol=RTOL_SCALAR_COMPARISON,
        )

    def test_pure_state_has_zero_entropy_and_unit_purity(self):
        covariance = ProductState.from_basis_state(np.array([0, 1, 1]), wires=range(3)).covariance_matrix
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.von_neumann_entropy(covariance), 0.0, atol=ATOL_SCALAR_COMPARISON
        )
        np.testing.assert_allclose(CovarianceMatrixToolbox.purity(covariance), 1.0, atol=ATOL_SCALAR_COMPARISON)

    def test_entropy_gradient_is_finite_for_a_pure_state(self):
        covariance = CovarianceMatrixToolbox.from_polarizations(
            torch.tensor([1.0, -1.0], dtype=torch.float64)
        ).requires_grad_(True)
        (gradient,) = torch.autograd.grad(CovarianceMatrixToolbox.von_neumann_entropy(covariance), covariance)
        assert torch.all(torch.isfinite(gradient))

    @pytest.mark.parametrize(
        "function",
        [
            CovarianceMatrixToolbox.von_neumann_entropy,
            CovarianceMatrixToolbox.purity,
            CovarianceMatrixToolbox.mode_polarizations,
        ],
    )
    def test_spectral_functions_gradient(self, function):
        covariance = torch.tensor(self.random_covariance(3, TEST_SEED + 9, 2), requires_grad=True)

        def antisymmetrized(raw):
            return function(0.5 * (raw - raw.mT))

        assert torch.autograd.gradcheck(
            antisymmetrized, (covariance,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, raise_exception=True
        )

    def test_to_density_matrix_of_product_of_mixtures(self):
        polarizations = np.array([0.4, -0.2])
        density = CovarianceMatrixToolbox.to_density_matrix(CovarianceMatrixToolbox.from_polarizations(polarizations))
        single_mode = [np.diag([(1 + value) / 2, (1 - value) / 2]) for value in polarizations]
        np.testing.assert_allclose(
            density, np.kron(*single_mode), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("bits", [[0, 0], [1, 0, 1]])
    def test_to_density_matrix_of_basis_state(self, bits):
        prep = ProductState.from_basis_state(np.array(bits), wires=range(len(bits)))
        state = np.asarray(prep.state_vector()).reshape(-1)
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.to_density_matrix(prep.covariance_matrix),
            np.outer(state, state.conj()),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("n_modes, batch_size", [(1, None), (2, None), (3, None), (2, 3)])
    def test_density_matrix_round_trip(self, n_modes, batch_size):
        covariance = self.random_covariance(n_modes, TEST_SEED + 10, batch_size)
        density = CovarianceMatrixToolbox.to_density_matrix(covariance)
        np.testing.assert_allclose(
            np.trace(density, axis1=-2, axis2=-1), np.ones(covariance.shape[:-2]), atol=ATOL_SCALAR_COMPARISON
        )
        np.testing.assert_allclose(
            density, np.conj(np.swapaxes(density, -1, -2)), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.from_density_matrix(density),
            covariance,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    def test_from_density_matrix_matches_product_state(self):
        rng = np.random.default_rng(TEST_SEED)
        amplitudes = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
        amplitudes = amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)
        prep = ProductState(amplitudes, wires=range(3))
        state = np.asarray(prep.state_vector()).reshape(-1)
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.from_density_matrix(np.outer(state, state.conj())),
            np.asarray(prep.covariance_matrix),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize(
        "dtype, complex_dtype", [(torch.float32, torch.complex64), (torch.float64, torch.complex128)]
    )
    def test_density_matrix_conversions_preserve_backend_and_precision(self, dtype, complex_dtype):
        covariance = torch.tensor(self.random_covariance(2, TEST_SEED), dtype=dtype)
        density = CovarianceMatrixToolbox.to_density_matrix(covariance)
        assert isinstance(density, torch.Tensor) and density.dtype == complex_dtype
        recovered = CovarianceMatrixToolbox.from_density_matrix(density)
        assert isinstance(recovered, torch.Tensor) and recovered.dtype == dtype
        assert isinstance(CovarianceMatrixToolbox.to_density_matrix(covariance.numpy()), np.ndarray)
        assert isinstance(CovarianceMatrixToolbox.from_density_matrix(density.numpy()), np.ndarray)

    def test_density_matrix_conversions_gradient(self):
        covariance = torch.tensor(self.random_covariance(2, TEST_SEED + 11), requires_grad=True)

        def round_trip(raw):
            density = CovarianceMatrixToolbox.to_density_matrix(0.5 * (raw - raw.mT))
            return torch.real(density), torch.imag(density), CovarianceMatrixToolbox.from_density_matrix(density)

        assert torch.autograd.gradcheck(
            round_trip, (covariance,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL, raise_exception=True
        )

    def test_from_polarizations_gradient(self):
        polarizations = torch.tensor([[0.3, -0.5], [0.1, 0.9]], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            CovarianceMatrixToolbox.from_polarizations,
            (polarizations,),
            eps=GRADCHECK_EPS,
            atol=GRADCHECK_ATOL,
            raise_exception=True,
        )

    def test_reduce_matches_qubit_partial_trace(self):
        covariance = self.random_covariance(3, TEST_SEED + 12)
        density = np.asarray(CovarianceMatrixToolbox.to_density_matrix(covariance))
        reduced_density = np.asarray(qml.math.partial_trace(density, [0]))
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.to_density_matrix(CovarianceMatrixToolbox.reduce(covariance, [1, 2])),
            reduced_density,
            atol=ATOL_MATRIX_COMPARISON,
            rtol=RTOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("bits", [[0], [1], [0, 1], [1, 1, 0]])
    def test_the_basis_state_block_encodes_the_outcome_bits(self, bits):
        block = CovarianceMatrixToolbox.basis_state_covariance_block(np.asarray(bits), dtype=torch.complex128)
        expected = np.zeros((2 * len(bits), 2 * len(bits)), dtype=complex)
        for qubit, bit in enumerate(bits):
            expected[2 * qubit, 2 * qubit + 1] = 2 * bit - 1
            expected[2 * qubit + 1, 2 * qubit] = -(2 * bit - 1)
        np.testing.assert_allclose(block, expected, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    @pytest.mark.parametrize("bits", [[0, 1], [1, 1, 0]])
    def test_the_basis_state_block_matches_from_polarizations(self, bits):
        polarizations = (-1.0) ** np.asarray(bits)
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.basis_state_covariance_block(np.asarray(bits)),
            CovarianceMatrixToolbox.from_polarizations(polarizations),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    @pytest.mark.parametrize("bits", [[0, 1], [1, 1, 0]])
    def test_a_larger_dim_leaves_the_trailing_block_zero(self, bits):
        physical = 2 * len(bits)
        block = CovarianceMatrixToolbox.basis_state_covariance_block(np.asarray(bits), physical + 2)
        assert tuple(block.shape) == (physical + 2, physical + 2)
        np.testing.assert_allclose(
            block[:physical, :physical],
            CovarianceMatrixToolbox.basis_state_covariance_block(np.asarray(bits)),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )
        np.testing.assert_allclose(block[physical:, :], 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)
        np.testing.assert_allclose(block[:, physical:], 0.0, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    @pytest.mark.parametrize("bits", [[0], [0, 1], [1, 1, 0], [0, 1, 1, 0]])
    def test_the_pfaffian_of_the_basis_state_block_is_the_product_of_the_signs(self, bits):
        block = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor(bits), dtype=torch.complex128)
        expected = float(np.prod([2 * bit - 1 for bit in bits]))
        np.testing.assert_allclose(
            complex(signed_pfaffian_complex(block)), expected + 0.0j, atol=ATOL_SCALAR_COMPARISON
        )

    @pytest.mark.parametrize("batch_shape", [(3,), (2, 2)])
    def test_the_basis_state_block_supports_leading_batch_dimensions(self, batch_shape):
        bits = np.random.default_rng(TEST_SEED).integers(0, 2, size=batch_shape + (3,))
        blocks = CovarianceMatrixToolbox.basis_state_covariance_block(bits, 8)
        assert blocks.shape == batch_shape + (8, 8)
        for index in np.ndindex(*batch_shape):
            np.testing.assert_allclose(
                blocks[index],
                CovarianceMatrixToolbox.basis_state_covariance_block(bits[index], 8),
                atol=ATOL_MATRIX_COMPARISON,
                rtol=0,
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
    def test_the_basis_state_block_honours_the_requested_dtype(self, dtype):
        assert CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([0, 1]), 4, dtype).dtype == dtype
        from_numpy = CovarianceMatrixToolbox.basis_state_covariance_block(np.array([0, 1]), 4, dtype)
        assert from_numpy.dtype == np.dtype(str(dtype).rsplit(".", 1)[-1])

    def test_the_basis_state_block_defaults_to_float64(self):
        assert CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([0, 1])).dtype == torch.float64
        assert CovarianceMatrixToolbox.basis_state_covariance_block(np.array([0, 1])).dtype == np.float64

    def test_the_basis_state_block_returns_the_backend_of_the_bits(self):
        from_numpy = CovarianceMatrixToolbox.basis_state_covariance_block(np.array([1, 0, 1]), 6)
        from_torch = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([1, 0, 1]), 6)
        assert isinstance(from_numpy, np.ndarray)
        assert isinstance(from_torch, torch.Tensor)
        np.testing.assert_allclose(from_torch.numpy(), from_numpy, atol=ATOL_MATRIX_COMPARISON, rtol=0)

    def test_the_basis_state_block_accepts_boolean_bits(self):
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array([True, False])),
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array([1, 0])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")
    def test_the_basis_state_block_stays_on_the_device_of_the_bits(self):
        block = CovarianceMatrixToolbox.basis_state_covariance_block(torch.tensor([1, 0], device="cuda"), 6)
        assert block.device.type == "cuda"

    @pytest.mark.parametrize("bits", [[0, 2], [-1, 1], [0.5, 1.0]])
    def test_the_basis_state_block_rejects_values_that_are_not_bits(self, bits):
        with pytest.raises(ValueError, match="0 or 1"):
            CovarianceMatrixToolbox.basis_state_covariance_block(np.asarray(bits))

    def test_the_basis_state_block_rejects_a_dim_that_is_too_small(self):
        with pytest.raises(ValueError, match="too small"):
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array([0, 1, 1]), 4)

    def test_the_basis_state_block_rejects_a_scalar(self):
        with pytest.raises(ValueError, match="got a scalar"):
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array(1))

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, bool])
    def test_the_basis_state_block_accepts_every_integer_dtype(self, dtype):
        np.testing.assert_allclose(
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array([0, 1, 1], dtype=dtype)),
            CovarianceMatrixToolbox.basis_state_covariance_block(np.array([0, 1, 1])),
            atol=ATOL_MATRIX_COMPARISON,
            rtol=0,
        )

    def test_insert_modes_after_the_others_is_the_covariance_of_a_tensor_product(self):
        left = self.random_covariance(2, TEST_SEED)
        right = self.random_covariance(1, TEST_SEED + 1)

        result = CovarianceMatrixToolbox.insert_modes(left, right, [2])

        expected = CovarianceMatrixToolbox.from_density_matrix(
            np.kron(CovarianceMatrixToolbox.to_density_matrix(left), CovarianceMatrixToolbox.to_density_matrix(right))
        )
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("wire_indices", [[0, 1], [1, 2], [3, 4], [0, 4], [3, 1]])
    def test_insert_modes_puts_each_block_on_its_wires(self, wire_indices):
        kept = self.random_covariance(3, TEST_SEED)
        inserted = self.random_covariance(2, TEST_SEED + 1)
        kept_indices = [index for index in range(5) if index not in wire_indices]

        result = CovarianceMatrixToolbox.insert_modes(kept, inserted, wire_indices)

        np.testing.assert_allclose(CovarianceMatrixToolbox.reduce(result, kept_indices), kept)
        np.testing.assert_allclose(CovarianceMatrixToolbox.reduce(result, wire_indices), inserted)
        np.testing.assert_allclose(result, -result.T, atol=ATOL_MATRIX_COMPARISON)
        np.testing.assert_allclose(np.abs(result).sum(), np.abs(kept).sum() + np.abs(inserted).sum())

    @pytest.mark.parametrize("kept_batch, inserted_batch", [(3, None), (None, 3), (3, 3)])
    def test_insert_modes_broadcasts_the_batch_dimensions(self, kept_batch, inserted_batch):
        kept = self.random_covariance(2, TEST_SEED, batch_size=kept_batch)
        inserted = self.random_covariance(1, TEST_SEED + 1, batch_size=inserted_batch)

        result = CovarianceMatrixToolbox.insert_modes(kept, inserted, [1])

        assert result.shape == (3, 6, 6)
        np.testing.assert_allclose(CovarianceMatrixToolbox.reduce(result, [0, 2]), np.broadcast_to(kept, (3, 4, 4)))
        np.testing.assert_allclose(CovarianceMatrixToolbox.reduce(result, [1]), np.broadcast_to(inserted, (3, 2, 2)))

    @pytest.mark.parametrize("torch_side", ["kept", "inserted", "both"])
    def test_insert_modes_is_a_torch_tensor_when_an_input_is(self, torch_side):
        kept = self.random_covariance(2, TEST_SEED).astype(np.float32)
        inserted = self.random_covariance(1, TEST_SEED + 1)
        if torch_side in ("kept", "both"):
            kept = torch.tensor(kept, requires_grad=True)
        if torch_side in ("inserted", "both"):
            inserted = torch.tensor(inserted, requires_grad=True)

        result = CovarianceMatrixToolbox.insert_modes(kept, inserted, [0])
        result.sum().backward()

        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float32
        for tensor in (kept, inserted):
            if isinstance(tensor, torch.Tensor):
                torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))

    @pytest.mark.parametrize("wire_indices", [[0], [0, 0], [0, 5], [-1, 2]])
    def test_insert_modes_rejects_invalid_positions(self, wire_indices):
        kept = self.random_covariance(3, TEST_SEED)
        inserted = self.random_covariance(2, TEST_SEED + 1)

        with pytest.raises(ValueError, match="distinct positions"):
            CovarianceMatrixToolbox.insert_modes(kept, inserted, wire_indices)

    @pytest.mark.parametrize("batch_size", [None, 3])
    def test_is_pure(self, batch_size):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        covariance, displacement = self.random_product_moments(3, TEST_SEED, batch_size=batch_size)
        assert CovarianceMatrixToolbox.is_pure(covariance, displacement)
        assert CovarianceMatrixToolbox.is_pure(covariance.astype(np.float32), displacement.astype(np.float32))
        assert not CovarianceMatrixToolbox.is_pure(covariance, np.zeros_like(displacement))
        reduced = CovarianceMatrixToolbox.reduce(covariance, [0, 1])
        assert not CovarianceMatrixToolbox.is_pure(reduced, displacement[..., :4])

    def test_is_pure_of_a_batch_with_one_mixed_element(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        polarizations = np.array([[1.0, -1.0], [1.0, 0.9]])
        covariance = CovarianceMatrixToolbox.from_polarizations(polarizations)
        assert CovarianceMatrixToolbox.is_pure(covariance[:1], np.zeros((1, 4)))
        assert not CovarianceMatrixToolbox.is_pure(covariance, np.zeros((2, 4)))

    @pytest.mark.parametrize("n_modes", [1, 2, 3])
    def test_parity_vector_holds_the_expectation_values_with_the_parity(self, n_modes):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        rng = np.random.default_rng(TEST_SEED)
        amplitudes = rng.normal(size=(n_modes, 2)) + 1j * rng.normal(size=(n_modes, 2))
        amplitudes = amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)
        state_vector, parity = np.ones(1), np.ones(1)
        for qubit_amplitudes in amplitudes:
            state_vector = np.kron(state_vector, qubit_amplitudes)
            parity = np.kron(parity, [1.0, -1.0])
        state = ProductState(amplitudes, wires=range(n_modes))
        expected = [
            (-1j * state_vector.conj() @ get_majorana(index, n_modes) @ (parity * state_vector)).real
            for index in range(2 * n_modes)
        ]
        expected.append((state_vector.conj() @ (parity * state_vector)).real)

        vector = CovarianceMatrixToolbox.parity_vector(state.covariance_matrix, state.displacement_vector)

        np.testing.assert_allclose(
            np.asarray(vector), expected, atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("bits, parity", [([0, 0, 0], 1.0), ([1, 0, 0], -1.0), ([1, 0, 1], 1.0), ([1, 1, 1], -1.0)])
    def test_parity_vector_of_a_basis_state(self, bits, parity):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        state = ProductState.from_basis_state(np.array(bits), wires=range(3))
        vector = CovarianceMatrixToolbox.parity_vector(state.covariance_matrix, state.displacement_vector)
        np.testing.assert_allclose(np.asarray(vector), [0.0] * 6 + [parity], atol=ATOL_MATRIX_COMPARISON)

    def test_parity_vector_of_a_batch(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        covariance, displacement = self.random_product_moments(3, TEST_SEED, batch_size=4)
        vectors = CovarianceMatrixToolbox.parity_vector(covariance, displacement)
        assert vectors.shape == (4, 7)
        for index in range(4):
            np.testing.assert_allclose(
                vectors[index],
                CovarianceMatrixToolbox.parity_vector(covariance[index], displacement[index]),
                atol=ATOL_MATRIX_COMPARISON,
            )

    @pytest.mark.parametrize("thetas", [[0.7, 1.9], [np.pi / 2, np.pi / 2], [0.0, 0.0], [0.0, np.pi]])
    def test_parity_vector_gradients(self, thetas):
        """
        The gradients are also defined where the parity or other entries of the vector vanish.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        angles = torch.tensor([[theta, 0.4 + index] for index, theta in enumerate(thetas)], dtype=torch.float64)

        def vector_of(parameters):
            return CovarianceMatrixToolbox.parity_vector(*self.product_state_moments(parameters))

        assert torch.autograd.gradcheck(vector_of, (angles.requires_grad_(),), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    @pytest.mark.parametrize("wire_indices", [[0], [2], [0, 1], [1, 2], [0, 2]])
    def test_insert_modes_from_front_keeps_a_pure_product_gaussian(self, wire_indices):
        """
        A pure state in front of a pure state is pure, whatever the positions its modes are moved to, and the
        reduced covariance matrix of the inserted modes is their own.

        From https://github.com/MatchCake/MatchCake/issues/315.
        """
        kept = self.random_product_moments(2, TEST_SEED)
        inserted = self.random_product_moments(len(wire_indices), TEST_SEED + 1)

        covariance, displacement = CovarianceMatrixToolbox.insert_modes_from_front(*kept, *inserted, wire_indices)

        indices = CovarianceMatrixToolbox.majorana_indices(wire_indices)
        assert isinstance(covariance, np.ndarray)
        assert CovarianceMatrixToolbox.is_pure(covariance, displacement)
        np.testing.assert_allclose(CovarianceMatrixToolbox.reduce(covariance, wire_indices), inserted[0])
        np.testing.assert_allclose(displacement[indices], inserted[1])
        np.testing.assert_allclose(covariance, -covariance.T, atol=ATOL_MATRIX_COMPARISON)

    def test_insert_modes_from_front_of_product_states_is_their_product(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        rng = np.random.default_rng(TEST_SEED)
        amplitudes = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
        amplitudes = amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)
        front, back, product = (
            ProductState(block, wires=range(len(block))) for block in (amplitudes[:2], amplitudes[2:], amplitudes)
        )

        covariance, displacement = CovarianceMatrixToolbox.insert_modes_from_front(
            back.covariance_matrix,
            back.displacement_vector,
            front.covariance_matrix,
            front.displacement_vector,
            [0, 1],
        )

        np.testing.assert_allclose(
            np.asarray(covariance), np.asarray(product.covariance_matrix), atol=ATOL_MATRIX_COMPARISON
        )
        np.testing.assert_allclose(
            np.asarray(displacement), np.asarray(product.displacement_vector), atol=ATOL_MATRIX_COMPARISON
        )

    @pytest.mark.parametrize("kept_batch, inserted_batch", [(3, None), (None, 3), (3, 3)])
    def test_insert_modes_from_front_broadcasts_the_batch_dimensions(self, kept_batch, inserted_batch):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        kept = self.random_product_moments(2, TEST_SEED, batch_size=kept_batch)
        inserted = self.random_product_moments(1, TEST_SEED + 1, batch_size=inserted_batch)

        covariance, displacement = CovarianceMatrixToolbox.insert_modes_from_front(*kept, *inserted, [1])

        assert covariance.shape == (3, 6, 6) and displacement.shape == (3, 6)
        for index in range(3):
            expected = CovarianceMatrixToolbox.insert_modes_from_front(
                *(moment if kept_batch is None else moment[index] for moment in kept),
                *(moment if inserted_batch is None else moment[index] for moment in inserted),
                [1],
            )
            np.testing.assert_allclose(covariance[index], expected[0], atol=ATOL_MATRIX_COMPARISON)
            np.testing.assert_allclose(displacement[index], expected[1], atol=ATOL_MATRIX_COMPARISON)

    @pytest.mark.parametrize("torch_side", ["kept", "inserted", "both"])
    def test_insert_modes_from_front_is_a_torch_tensor_when_an_input_is(self, torch_side):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        kept = self.random_product_moments(2, TEST_SEED, requires_grad=torch_side in ("kept", "both"))
        inserted = self.random_product_moments(1, TEST_SEED + 1, requires_grad=torch_side in ("inserted", "both"))

        covariance, displacement = CovarianceMatrixToolbox.insert_modes_from_front(*kept, *inserted, [0])
        (covariance.triu().sum() + displacement.sum()).backward()

        assert covariance.dtype == displacement.dtype == torch.float64
        for moment in (*kept, *inserted):
            if isinstance(moment, torch.Tensor):
                assert torch.any(moment.grad != 0)

    def test_insert_modes_from_front_rejects_invalid_positions(self):
        """From https://github.com/MatchCake/MatchCake/issues/315."""
        kept = self.random_product_moments(2, TEST_SEED)
        inserted = self.random_product_moments(1, TEST_SEED + 1)
        with pytest.raises(ValueError, match="distinct positions"):
            CovarianceMatrixToolbox.insert_modes_from_front(*kept, *inserted, [0, 1])
