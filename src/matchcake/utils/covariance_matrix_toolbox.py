import itertools
from typing import Optional, Sequence, Tuple, Union, cast

import numpy as np
import torch

from ..typing import TensorLike
from ._pfaffian import sector_pfaffian_features, signed_pfaffian
from .block_diagonalize_covariance import BlockDiagonalizeCovariance
from .majorana import MajoranaGetter
from .math import convert_like_and_cast_to
from .torch_utils import infer_complex_dtype, infer_real_dtype, torch_dtype_name


class CovarianceMatrixToolbox:
    r"""
    Static toolbox for the Majorana covariance matrices of fermionic Gaussian states.

    The covariance matrix of a state :math:`\rho` on :math:`m` modes is the real antisymmetric
    :math:`2m \times 2m` matrix

    .. math::
        \Lambda_{\mu\nu} = i\, \mathrm{Tr}(\rho\, c_\mu c_\nu), \quad \mu \neq \nu,

    with the Jordan-Wigner Majorana operators :math:`c_{2k} = Z_{<k} X_k` and
    :math:`c_{2k+1} = Z_{<k} Y_k`. It describes a fermionic Gaussian state without displacement
    completely. The state is pure when :math:`\Lambda^2 = -\mathbb{1}` and mixed otherwise.

    Every method takes tensors with arbitrary leading batch dimensions and returns its result in the
    backend of its input.

    :cvar FERMIONIC_REDUCTION_WARNING: Message of the warning raised when a reduced covariance matrix
        is returned without the gate barriers of the state it comes from.
    :cvar PURITY_ATOL: Absolute tolerance on :math:`1 - \lambda_j^2`, with :math:`\lambda_j` the normal-mode
        polarizations, under which a state is considered pure.
    """

    PURITY_ATOL = 1e-5

    FERMIONIC_REDUCTION_WARNING = (
        "The reduced state is returned without gate barriers: it is the reduced state of the fermionic "
        "modes, not of the qubits. A Pauli word on it stands for the same word with a Z on every removed "
        "wire that its Jordan-Wigner strings cross, and the gates and the observables that act across "
        "the removed wires are no longer checked."
    )

    @staticmethod
    def displacement_vector(
        product_state_amplitudes: TensorLike,
        wires: Sequence[int],
    ) -> torch.Tensor:
        r"""
        Displacement vector :math:`d_\mu = \langle c_\mu \rangle` of a product state.

        The product state is :math:`\bigotimes_k (a_k |0\rangle + b_k |1\rangle)`, with
        ``product_state_amplitudes[..., k, :]`` holding :math:`(a_k, b_k)`. With the Jordan-Wigner
        convention,

        .. math::
            \langle c_{2k} \rangle = \langle X_k \rangle \prod_{l<k} \langle Z_l \rangle,
            \qquad
            \langle c_{2k+1} \rangle = \langle Y_k \rangle \prod_{l<k} \langle Z_l \rangle.

        :param product_state_amplitudes: Complex tensor of shape ``(..., n, 2)``.
        :type product_state_amplitudes: TensorLike
        :param wires: Wire labels (unused for the computation; here for API consistency).
        :type wires: Sequence[int]
        :return: Real tensor of shape ``(..., 2n)``.
        :rtype: torch.Tensor
        """
        # Preserve the precision of the input amplitudes (complex64 -> float32) instead
        # of forcing complex128/float64.
        c_dtype = infer_complex_dtype(product_state_amplitudes)
        r_dtype = infer_real_dtype(product_state_amplitudes)
        psi = torch.as_tensor(
            np.array(product_state_amplitudes)
            if not isinstance(product_state_amplitudes, torch.Tensor)
            else product_state_amplitudes,
            dtype=c_dtype,
        )
        alpha = psi[..., 0]  # (..., n)
        beta = psi[..., 1]  # (..., n)

        x = 2.0 * torch.real(torch.conj(alpha) * beta)
        y = 2.0 * torch.imag(torch.conj(alpha) * beta)
        z = torch.abs(alpha) ** 2 - torch.abs(beta) ** 2  # (..., n), real

        n = psi.shape[-2]
        batch_shape = psi.shape[:-2]

        # Exclusive prefix product: z_prod[k] = z[0] * ... * z[k-1], z_prod[0] = 1.
        if n > 1:
            z_prod = torch.cat(
                [
                    torch.ones(batch_shape + (1,), dtype=r_dtype, device=psi.device),
                    torch.cumprod(z[..., :-1], dim=-1),
                ],
                dim=-1,
            )  # (..., n)
        else:
            z_prod = torch.ones(batch_shape + (n,), dtype=r_dtype, device=psi.device)

        # Interleave without in-place writes so that gradients flow through the amplitudes.
        return torch.stack([z_prod * x, z_prod * y], dim=-1).reshape(batch_shape + (2 * n,))

    @staticmethod
    def majorana_indices(wire_indices: Union[Sequence[int], np.ndarray]) -> np.ndarray:
        r"""
        Return the Majorana indices :math:`(2w, 2w+1)` of the given wire positions, in the given order.

        :param wire_indices: Positions of the wires in the register, shape ``(k,)``.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :return: Integer array of shape ``(2k,)``.
        :rtype: np.ndarray
        """
        positions = np.asarray(wire_indices, dtype=int).reshape(-1)
        return np.stack([2 * positions, 2 * positions + 1], axis=1).reshape(-1)

    @staticmethod
    def are_wires_contiguous(wire_indices: Union[Sequence[int], np.ndarray]) -> bool:
        r"""
        Tell whether wire positions form a contiguous block listed in increasing order.

        For such a block, the principal submatrix of a covariance matrix on the Majorana indices of the block
        is the covariance matrix of the qubit reduced state. Otherwise the Jordan-Wigner strings running
        through the removed wires make the fermionic and the qubit reduced states differ.

        :param wire_indices: Positions of the wires in the register.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :return: ``True`` for positions of the form ``[p, p + 1, ..., p + k - 1]``.
        :rtype: bool
        """
        positions = np.asarray(wire_indices, dtype=int).reshape(-1)
        if positions.size == 0:
            return False
        return bool(np.array_equal(positions, np.arange(positions[0], positions[0] + positions.size)))

    @staticmethod
    def validate_reduced_wire_indices(wire_indices: Union[Sequence[int], np.ndarray], allow_gaps: bool = False) -> None:
        r"""
        Check that the reduced state on the given wire positions is the one the caller expects.

        :param wire_indices: Positions of the kept wires in the register.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :param allow_gaps: Whether the caller accepts the fermionic reduced state, which is defined for any
            set of distinct positions.
        :type allow_gaps: bool
        :raises ValueError: If no wire is kept, if a wire is repeated, or if the positions are not a contiguous
            block in increasing order while ``allow_gaps`` is ``False``.
        """
        positions = np.asarray(wire_indices, dtype=int).reshape(-1)
        if positions.size == 0:
            raise ValueError("At least one wire must be kept.")
        if len(set(positions.tolist())) != positions.size:
            raise ValueError(f"The kept wires must be distinct, got the positions {positions.tolist()}.")
        if not allow_gaps and not CovarianceMatrixToolbox.are_wires_contiguous(positions):
            raise ValueError(
                f"The kept wires (register positions {positions.tolist()}) are not a contiguous block listed in "
                f"register order. The Jordan-Wigner strings of their Majorana operators then run through the "
                f"removed wires, so the covariance matrix restricted to them describes the reduced state of "
                f"the fermionic modes, which differs from the reduced state of the qubits and from what a "
                f"qubit simulator returns."
            )

    @staticmethod
    def reduce(covariance_matrix: TensorLike, wire_indices: Union[Sequence[int], np.ndarray]) -> TensorLike:
        r"""
        Return the covariance matrix of the fermionic reduced state on the given wire positions.

        The reduced state of a fermionic Gaussian state on a subset of its modes is Gaussian, and its
        covariance matrix is the principal submatrix on the Majorana indices of the kept modes. It equals
        the qubit reduced state when the kept positions are contiguous, see :meth:`are_wires_contiguous`.

        :param covariance_matrix: Covariance matrix of shape ``(..., 2n, 2n)``.
        :type covariance_matrix: TensorLike
        :param wire_indices: Positions of the kept wires, shape ``(k,)``.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :return: Principal submatrix of shape ``(..., 2k, 2k)``, in the backend and dtype of the input.
        :rtype: TensorLike
        """
        indices = CovarianceMatrixToolbox.majorana_indices(wire_indices)
        return covariance_matrix[..., indices[:, None], indices[None, :]]  # type: ignore[index]

    @staticmethod
    def insert_modes(
        covariance_matrix: TensorLike,
        inserted_covariance_matrix: TensorLike,
        wire_indices: Union[Sequence[int], np.ndarray],
    ) -> TensorLike:
        r"""
        Return the covariance matrix of a larger register that holds two uncorrelated blocks of modes.

        The modes of ``inserted_covariance_matrix`` take the positions ``wire_indices`` of the new
        register, and the modes of ``covariance_matrix`` take the other positions, in their order. The
        entries between the two blocks are zero. With the inserted modes after the other ones, the
        result is the direct sum of the two matrices.

        :param covariance_matrix: Covariance matrix of shape ``(..., 2n, 2n)``.
        :type covariance_matrix: TensorLike
        :param inserted_covariance_matrix: Covariance matrix of the inserted modes, shape
            ``(..., 2k, 2k)``. Its batch dimensions are broadcast with the ones of ``covariance_matrix``.
        :type inserted_covariance_matrix: TensorLike
        :param wire_indices: Positions of the inserted modes in the new register, shape ``(k,)``.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :return: Covariance matrix of shape ``(..., 2(n + k), 2(n + k))`` in the real dtype of
            ``covariance_matrix``. It is a torch tensor when one of the inputs is, and in the backend of
            ``covariance_matrix`` otherwise.
        :rtype: TensorLike
        :raises ValueError: If the positions are not distinct positions of the new register, one for each
            inserted mode.
        """
        kept_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        inserted_t = CovarianceMatrixToolbox._as_real_torch(inserted_covariance_matrix)
        is_kept_torch = isinstance(covariance_matrix, torch.Tensor)
        if not is_kept_torch:
            kept_t = kept_t.to(inserted_t.device)
        inserted_t = inserted_t.to(dtype=kept_t.dtype, device=kept_t.device)
        n_wires = (kept_t.shape[-1] + inserted_t.shape[-1]) // 2
        inserted_positions = np.asarray(wire_indices, dtype=int).reshape(-1)
        is_valid = (
            2 * inserted_positions.size == inserted_t.shape[-1]
            and len(set(inserted_positions.tolist())) == inserted_positions.size
            and all(0 <= position < n_wires for position in inserted_positions.tolist())
        )
        if not is_valid:
            raise ValueError(
                f"The inserted modes need {inserted_t.shape[-1] // 2} distinct positions in a register of "
                f"{n_wires} wires, got {inserted_positions.tolist()}."
            )
        kept_positions = np.setdiff1d(np.arange(n_wires), inserted_positions)
        kept_indices = CovarianceMatrixToolbox.majorana_indices(kept_positions)
        inserted_indices = CovarianceMatrixToolbox.majorana_indices(inserted_positions)
        batch_shape = torch.broadcast_shapes(kept_t.shape[:-2], inserted_t.shape[:-2])
        result = kept_t.new_zeros(tuple(batch_shape) + (2 * n_wires, 2 * n_wires))
        result[..., kept_indices[:, None], kept_indices[None, :]] = kept_t
        result[..., inserted_indices[:, None], inserted_indices[None, :]] = inserted_t
        is_inserted_torch = isinstance(inserted_covariance_matrix, torch.Tensor)
        like = inserted_covariance_matrix if is_inserted_torch and not is_kept_torch else covariance_matrix
        return CovarianceMatrixToolbox._convert_real_like(result, like, kept_t)

    @staticmethod
    def insert_modes_from_front(
        covariance_matrix: TensorLike,
        displacement_vector: TensorLike,
        inserted_covariance_matrix: TensorLike,
        inserted_displacement_vector: TensorLike,
        wire_indices: Union[Sequence[int], np.ndarray],
    ) -> Tuple[TensorLike, TensorLike]:
        r"""
        Return the state of two independent blocks of modes that may both have a displacement vector.

        The inserted modes are put before the other ones, then moved to the positions ``wire_indices``
        with fermionic swaps, which only permute the Majorana operators. At the front of the register, the
        Majorana operators of the inserted block :math:`P` hold no Jordan-Wigner string, and the ones of
        the other block :math:`K` hold the parity :math:`Z_P` of the inserted block. For a product
        :math:`A` of Majorana operators of :math:`P` and a product :math:`B` of :math:`|B|` local
        Majorana operators of :math:`K`,

        .. math::
            \langle A\, Z_P^{|B|} B \rangle = \langle A\, Z_P^{|B|} \rangle_P\, \langle B \rangle_K .

        When :math:`P` is pure, this is the Gaussian state with

        .. math::
            \Lambda_{PK} = -v_P\, d_K^\top, \qquad d = (d_P,\ \langle Z_P \rangle\, d_K),

        where :math:`(v_P, \langle Z_P \rangle)` is the :meth:`parity_vector` of :math:`P`. Indeed, a pure
        :math:`P` is :math:`U_P |0\rangle` with :math:`U_P` generated by the products of one and two
        Majorana operators of :math:`P`, and :math:`K` is prepared first, while :math:`Z_P = 1`. The state
        of :math:`K` can be mixed. The result does not hold for a mixed :math:`P` when :math:`K` has a
        displacement vector, see :meth:`is_pure`.

        :param covariance_matrix: Covariance matrix of the modes of :math:`K`, shape ``(..., 2n, 2n)``.
        :type covariance_matrix: TensorLike
        :param displacement_vector: Displacement vector of the modes of :math:`K`, shape ``(..., 2n)``.
        :type displacement_vector: TensorLike
        :param inserted_covariance_matrix: Covariance matrix of the pure state of :math:`P`, shape
            ``(..., 2k, 2k)``. The batch dimensions of all the inputs are broadcast together.
        :type inserted_covariance_matrix: TensorLike
        :param inserted_displacement_vector: Displacement vector of :math:`P`, shape ``(..., 2k)``.
        :type inserted_displacement_vector: TensorLike
        :param wire_indices: Positions of the inserted modes in the new register, shape ``(k,)``, in
            increasing order.
        :type wire_indices: Union[Sequence[int], np.ndarray]
        :return: Covariance matrix of shape ``(..., 2(n + k), 2(n + k))`` and displacement vector of shape
            ``(..., 2(n + k))``, in the real dtype of ``covariance_matrix``. They are torch tensors when one
            of the inputs is, and in the backend of ``covariance_matrix`` otherwise.
        :rtype: Tuple[TensorLike, TensorLike]
        :raises ValueError: If the positions are not distinct positions of the new register, one for each
            inserted mode.
        """
        block_diagonal = CovarianceMatrixToolbox.insert_modes(
            covariance_matrix, inserted_covariance_matrix, wire_indices
        )
        covariance_t = CovarianceMatrixToolbox._as_real_torch(block_diagonal)
        kept_displacement = CovarianceMatrixToolbox._as_real_torch(displacement_vector).to(covariance_t)
        inserted_displacement = CovarianceMatrixToolbox._as_real_torch(inserted_displacement_vector).to(covariance_t)
        parity_vector = CovarianceMatrixToolbox.parity_vector(inserted_covariance_matrix, inserted_displacement_vector)
        parity_vector = CovarianceMatrixToolbox._as_real_torch(parity_vector).to(covariance_t)  # (..., 2k + 1)
        n_majoranas = covariance_t.shape[-1]
        inserted_positions = np.asarray(wire_indices, dtype=int).reshape(-1)
        kept_positions = np.setdiff1d(np.arange(n_majoranas // 2), inserted_positions)
        inserted_indices = CovarianceMatrixToolbox.majorana_indices(inserted_positions)
        kept_indices = CovarianceMatrixToolbox.majorana_indices(kept_positions)
        cross_block = -parity_vector[..., :-1, None] * kept_displacement[..., None, :]  # (..., 2k, 2n)
        batch_shape = tuple(torch.broadcast_shapes(covariance_t.shape[:-2], cross_block.shape[:-2]))
        correlations = covariance_t.new_zeros(batch_shape + (n_majoranas, n_majoranas))
        correlations[..., inserted_indices[:, None], kept_indices[None, :]] = cross_block
        result = covariance_t + correlations - correlations.mT
        displacement = covariance_t.new_zeros(batch_shape + (n_majoranas,))
        displacement[..., inserted_indices] = inserted_displacement
        displacement[..., kept_indices] = parity_vector[..., -1:] * kept_displacement
        inputs = (covariance_matrix, inserted_covariance_matrix, displacement_vector, inserted_displacement_vector)
        like = next((tensor for tensor in inputs if isinstance(tensor, torch.Tensor)), covariance_matrix)
        return (
            CovarianceMatrixToolbox._convert_real_like(result, like, covariance_t),
            CovarianceMatrixToolbox._convert_real_like(displacement, like, covariance_t),
        )

    @staticmethod
    def is_pure(covariance_matrix: TensorLike, displacement_vector: TensorLike) -> bool:
        r"""
        Tell whether a Gaussian state, possibly with a displacement vector, is pure.

        With the bordered matrix

        .. math::
            \widetilde\Lambda = \begin{pmatrix} \Lambda & d \\ -d^\top & 0 \end{pmatrix},

        the eigenvalues of :math:`\mathbb{1} + \widetilde\Lambda^2` are :math:`1`, for the kernel of
        :math:`\widetilde\Lambda`, and :math:`1 - \lambda_j^2` twice for every normal mode. The state is pure
        when all the :math:`\lambda_j^2` are :math:`1` within :attr:`PURITY_ATOL`.

        :param covariance_matrix: Covariance matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :param displacement_vector: Displacement vector of shape ``(..., 2m)``.
        :type displacement_vector: TensorLike
        :return: ``True`` when the state is pure, for every element of a batch.
        :rtype: bool
        """
        with torch.no_grad():
            bordered = CovarianceMatrixToolbox._bordered_matrix(covariance_matrix, displacement_vector)
            eigenvalues = torch.linalg.eigvalsh(CovarianceMatrixToolbox._kernel_projector(bordered))  # ascending
        return bool(torch.all(torch.abs(eigenvalues[..., :-1]) <= CovarianceMatrixToolbox.PURITY_ATOL))

    @staticmethod
    def parity_vector(covariance_matrix: TensorLike, displacement_vector: TensorLike) -> TensorLike:
        r"""
        Expectation values of the Majorana operators of a pure state multiplied by its total parity.

        With :math:`Z = Z_0 Z_1 \cdots Z_{m-1}`, the entries are

        .. math::
            v_\mu = -i\, \langle c_\mu Z \rangle \ \text{for}\ \mu < 2m, \qquad v_{2m} = \langle Z \rangle .

        By Wick's theorem, :math:`v_\mu` is :math:`(-1)^{m + \mu}` times the Pfaffian of the bordered
        matrix :math:`\widetilde\Lambda` of :meth:`is_pure` without its row and column :math:`\mu`, so
        :math:`v` spans the kernel of :math:`\widetilde\Lambda`. For a pure state it is a unit vector and
        :math:`v v^\top = \mathbb{1} + \widetilde\Lambda^2`. The vector is read from this projector, with its
        sign from a single Pfaffian: unlike the gradients of the Pfaffians, the ones of the projector are
        also defined where the Pfaffians vanish.

        :param covariance_matrix: Covariance matrix of a pure state, shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :param displacement_vector: Displacement vector of the state, shape ``(..., 2m)``.
        :type displacement_vector: TensorLike
        :return: Real vector of shape ``(..., 2m + 1)``, a torch tensor when one of the inputs is, and in
            the backend of ``covariance_matrix`` otherwise.
        :rtype: TensorLike
        """
        bordered = CovarianceMatrixToolbox._bordered_matrix(covariance_matrix, displacement_vector)
        size = bordered.shape[-1]
        projector = CovarianceMatrixToolbox._kernel_projector(bordered)  # (..., 2m + 1, 2m + 1)
        flat_projector = projector.reshape(-1, size, size)
        batch_indices = torch.arange(flat_projector.shape[0], device=bordered.device)
        # the largest entry of the unit vector is at least 1 / sqrt(2m + 1), so neither the division
        # nor the sign of its Pfaffian is ill-conditioned
        pivots = torch.argmax(torch.diagonal(flat_projector.detach(), dim1=-2, dim2=-1), dim=-1)
        with torch.no_grad():
            remaining = torch.arange(size - 1, device=bordered.device).expand(flat_projector.shape[0], -1)
            remaining = remaining + (remaining >= pivots[:, None]).to(remaining.dtype)  # (b, 2m)
            minors = bordered.reshape(-1, size, size)[
                batch_indices[:, None, None], remaining[:, :, None], remaining[:, None, :]
            ]
            pfaffians = torch.as_tensor(signed_pfaffian(minors)).to(bordered)
            alternating_signs = 1.0 - 2.0 * ((size // 2 + pivots) % 2).to(bordered.dtype)
            signs = torch.sign(pfaffians) * alternating_signs
        columns = flat_projector[batch_indices, :, pivots]  # (b, 2m + 1)
        pivot_values = flat_projector[batch_indices, pivots, pivots]
        vector = (signs / torch.sqrt(pivot_values))[:, None] * columns
        vector = vector.reshape(bordered.shape[:-1])
        is_displacement_torch = isinstance(displacement_vector, torch.Tensor)
        like = displacement_vector if is_displacement_torch else covariance_matrix
        return CovarianceMatrixToolbox._convert_real_like(vector, like, bordered)

    @staticmethod
    def mode_polarizations(covariance_matrix: TensorLike) -> TensorLike:
        r"""
        Return the magnitudes :math:`|\lambda_j|` of the normal-mode polarizations of a covariance matrix.

        They are the non-negative eigenvalues of the Hermitian matrix :math:`i\Lambda`, in ascending order.
        A mode with :math:`|\lambda_j| = 1` is pure and a mode with :math:`\lambda_j = 0` is maximally mixed.
        Only eigenvalues are used, so the result is differentiable with the native autograd of the backend.

        :param covariance_matrix: Real antisymmetric matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :return: Polarization magnitudes of shape ``(..., m)``, in the backend of the input and in the real
            floating dtype of its precision.
        :rtype: TensorLike
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        covariance_t = 0.5 * (covariance_t - covariance_t.mT)
        n_modes = covariance_t.shape[-1] // 2
        hermitian = 1j * covariance_t.to(infer_complex_dtype(covariance_t))
        eigenvalues = torch.linalg.eigvalsh(hermitian)  # ascending: (-lambda_j, ..., +lambda_j)
        return CovarianceMatrixToolbox._convert_real_like(eigenvalues[..., n_modes:], covariance_matrix, covariance_t)

    @staticmethod
    def von_neumann_entropy(covariance_matrix: TensorLike, base: Optional[float] = None) -> TensorLike:
        r"""
        Von Neumann entropy of the fermionic Gaussian state with the given covariance matrix.

        With :math:`p_j = (1 + |\lambda_j|) / 2` the occupation probabilities of the normal modes,

        .. math::
            S = -\sum_j \left[ p_j \ln p_j + (1 - p_j) \ln (1 - p_j) \right].

        The terms with a vanishing probability are dropped, so the value and the gradient stay finite for
        pure modes.

        :param covariance_matrix: Real antisymmetric matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :param base: Base of the logarithm. Defaults to the natural logarithm.
        :type base: Optional[float]
        :return: Entropy of shape ``(...)``, in the backend of the input and in the real floating dtype of
            its precision.
        :rtype: TensorLike
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        polarizations = CovarianceMatrixToolbox._as_real_torch(CovarianceMatrixToolbox.mode_polarizations(covariance_t))
        probabilities = 0.5 * (1.0 + polarizations)
        entropy = -torch.sum(
            CovarianceMatrixToolbox._entropy_term(probabilities)
            + CovarianceMatrixToolbox._entropy_term(1.0 - probabilities),
            dim=-1,
        )
        if base is not None:
            entropy = entropy / np.log(base)
        return CovarianceMatrixToolbox._convert_real_like(entropy, covariance_matrix, covariance_t)

    @staticmethod
    def purity(covariance_matrix: TensorLike) -> TensorLike:
        r"""
        Purity :math:`\mathrm{Tr}\,\rho^2` of the fermionic Gaussian state with the given covariance matrix.

        In terms of the normal-mode polarizations, the purity is :math:`\prod_j (1 + \lambda_j^2) / 2`. It is
        computed without any eigendecomposition as :math:`2^{-m} \sqrt{\det(\mathbb{1} - \Lambda^2)}`, which is
        smooth everywhere.

        :param covariance_matrix: Real antisymmetric matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :return: Purity of shape ``(...)``, in the backend of the input and in the real floating dtype of
            its precision.
        :rtype: TensorLike
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        covariance_t = 0.5 * (covariance_t - covariance_t.mT)
        size = covariance_t.shape[-1]
        identity = torch.eye(size, dtype=covariance_t.dtype, device=covariance_t.device)
        determinant = torch.linalg.det(identity - covariance_t @ covariance_t)
        result = torch.sqrt(determinant) / 2 ** (size // 2)
        return CovarianceMatrixToolbox._convert_real_like(result, covariance_matrix, covariance_t)

    @staticmethod
    def to_density_matrix(covariance_matrix: TensorLike) -> TensorLike:
        r"""
        Dense density matrix of the fermionic Gaussian state with the given covariance matrix.

        The state has no displacement, so only even Majorana products contribute to the Wick expansion

        .. math::
            \rho = \frac{1}{2^m} \sum_{|S| \,\mathrm{even}} i^{|S|/2}\, \mathrm{Pf}(\Lambda|_S)\, c_S,

        where :math:`c_S` is the ordered product of the Majorana operators of the index set :math:`S`. The
        sum has :math:`2^{2m-1}` terms of size :math:`2^m \times 2^m`: this is meant for small systems.

        :param covariance_matrix: Real antisymmetric matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :return: Density matrix of shape ``(..., 2^m, 2^m)``, in the backend of the input and in the complex
            dtype of its precision.
        :rtype: TensorLike
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        n_modes = covariance_t.shape[-1] // 2
        dimension = 2**n_modes
        complex_dtype = infer_complex_dtype(covariance_t)
        majoranas = np.asarray(MajoranaGetter(n_modes).majorana_tensor, dtype=complex)  # (2m, 2^m, 2^m)
        batch_shape = covariance_t.shape[:-2]
        density = torch.eye(dimension, dtype=complex_dtype, device=covariance_t.device).expand(
            *batch_shape, dimension, dimension
        )
        for subset_size in range(2, 2 * n_modes + 1, 2):
            index_sets = np.array(list(itertools.combinations(range(2 * n_modes), subset_size)), dtype=int)
            operators = np.stack([np.linalg.multi_dot([majoranas[index] for index in subset]) for subset in index_sets])
            operators_t = torch.as_tensor(operators, dtype=complex_dtype, device=covariance_t.device)
            pfaffians = sector_pfaffian_features(covariance_t, index_sets).to(complex_dtype)  # (..., n_terms)
            density = density + (1j ** (subset_size // 2)) * torch.einsum("...s,sij->...ij", pfaffians, operators_t)
        density = density / dimension
        return convert_like_and_cast_to(density, covariance_matrix, dtype=torch_dtype_name(complex_dtype))

    @staticmethod
    def from_density_matrix(density_matrix: TensorLike) -> TensorLike:
        r"""
        Majorana covariance matrix of a dense density matrix.

        The entries are :math:`\Lambda_{\mu\nu} = i\, \mathrm{Tr}(\rho\, c_\mu c_\nu)` for
        :math:`\mu \neq \nu` and zero on the diagonal, with the Jordan-Wigner Majorana operators of the
        register. The covariance matrix describes the state completely only when the state is a fermionic
        Gaussian state without displacement.

        :param density_matrix: Density matrix of shape ``(..., 2^m, 2^m)``.
        :type density_matrix: TensorLike
        :return: Real antisymmetric matrix of shape ``(..., 2m, 2m)``, in the backend of the input and in the
            real floating dtype of its precision.
        :rtype: TensorLike
        """
        is_tensor = isinstance(density_matrix, torch.Tensor)
        density_t = torch.as_tensor(density_matrix if is_tensor else np.asarray(density_matrix))
        complex_dtype = infer_complex_dtype(density_t)
        density_t = density_t.to(complex_dtype)
        n_modes = int(np.round(np.log2(density_t.shape[-1])))
        majoranas = torch.as_tensor(
            np.asarray(MajoranaGetter(n_modes).majorana_tensor, dtype=complex),
            dtype=complex_dtype,
            device=density_t.device,
        )  # (2m, 2^m, 2^m)
        products = torch.einsum("mab,nbc->mnac", majoranas, majoranas)  # (2m, 2m, 2^m, 2^m)
        traces = torch.einsum("...ca,mnac->...mn", density_t, products)
        covariance = torch.real(1j * traces)
        off_diagonal = 1.0 - torch.eye(2 * n_modes, dtype=covariance.dtype, device=covariance.device)
        covariance = covariance * off_diagonal
        return convert_like_and_cast_to(covariance, density_matrix, dtype=torch_dtype_name(covariance.dtype))

    @staticmethod
    def from_polarizations(polarizations: TensorLike) -> TensorLike:
        r"""
        Build the block-diagonal covariance matrix of a product of single-mode states.

        The matrix is :math:`\Lambda_D = \bigoplus_j (-\lambda_j) J` with
        :math:`J = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}`, so that
        :math:`(\Lambda_D)_{2j, 2j+1} = -\lambda_j`. A computational-basis state :math:`|x\rangle` has
        :math:`\lambda_j = (-1)^{x_j}`, and a single-mode mixture :math:`p_j |0\rangle\langle 0| + (1 - p_j)
        |1\rangle\langle 1|` has :math:`\lambda_j = 2 p_j - 1`.

        :param polarizations: Polarizations :math:`\lambda_j = \langle Z_j \rangle` of shape ``(..., m)``.
        :type polarizations: TensorLike
        :return: Real antisymmetric matrix of shape ``(..., 2m, 2m)``, in the backend of the input and in the real
            floating dtype of its precision (``float64`` for an integer input).
        :rtype: TensorLike
        """
        polarizations_t = CovarianceMatrixToolbox._as_real_torch(polarizations)
        zeros = torch.zeros_like(polarizations_t)
        # Each mode contributes the block [[0, -lambda], [lambda, 0]]. Built out-of-place to keep gradients.
        blocks = torch.stack(
            [torch.stack([zeros, -polarizations_t], dim=-1), torch.stack([polarizations_t, zeros], dim=-1)], dim=-2
        )  # (..., m, 2, 2)
        n_modes = polarizations_t.shape[-1]
        mode_identity = torch.eye(n_modes, dtype=polarizations_t.dtype, device=polarizations_t.device)
        covariance = torch.einsum("jk,...jab->...jakb", mode_identity, blocks).reshape(
            *polarizations_t.shape[:-1], 2 * n_modes, 2 * n_modes
        )
        return CovarianceMatrixToolbox._convert_real_like(covariance, polarizations, polarizations_t)

    @staticmethod
    def block_diagonalize(covariance_matrix: TensorLike) -> Tuple[TensorLike, TensorLike]:
        r"""
        Block-diagonalize a Majorana covariance matrix with a single-particle transition matrix.

        Any real antisymmetric matrix :math:`\Lambda` of even size can be written as

        .. math::
            \Lambda = R^\top \Lambda_D R,
            \qquad
            \Lambda_D = \bigoplus_{j=0}^{m-1} (-\lambda_j) \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix},

        with :math:`R \in SO(2m)` a single-particle transition matrix and :math:`\lambda_j` real. When
        :math:`\Lambda` is the covariance matrix of a fermionic Gaussian state, the :math:`\lambda_j` lie in
        :math:`[-1, 1]` and are the polarizations :math:`\langle Z_j \rangle` of the normal modes: the state
        is the product of single-mode mixtures :math:`\tfrac{1 + \lambda_j}{2} |0\rangle\langle 0| +
        \tfrac{1 - \lambda_j}{2} |1\rangle\langle 1|` evolved by the Gaussian unitary whose transition
        matrix is :math:`R`. A mode with :math:`|\lambda_j| = 1` is pure and a mode with :math:`\lambda_j = 0`
        is maximally mixed.

        The decomposition is not unique: rotations inside a mode, and rotations mixing modes with equal or
        opposite polarizations, leave :math:`\Lambda` unchanged. The function is differentiable with respect to
        ``covariance_matrix`` for any downstream quantity that only depends on :math:`\Lambda` through the
        reconstructed state, with the gradient along these gauge directions projected out.

        :param covariance_matrix: Real antisymmetric matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :return: The transition matrix ``R`` of shape ``(..., 2m, 2m)`` and the polarizations of shape
            ``(..., m)``, both in the backend of the input and in the real floating dtype of its precision
            (``float64`` for an integer input, the real counterpart for a complex input).
        :rtype: Tuple[TensorLike, TensorLike]
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        sptm, polarizations = BlockDiagonalizeCovariance.apply(covariance_t)
        return (
            CovarianceMatrixToolbox._convert_real_like(sptm, covariance_matrix, covariance_t),
            CovarianceMatrixToolbox._convert_real_like(polarizations, covariance_matrix, covariance_t),
        )

    @staticmethod
    def basis_state_covariance_block(
        bits: TensorLike, dim: Optional[int] = None, dtype: Optional[torch.dtype] = None
    ) -> TensorLike:
        r"""
        Build the covariance matrix of a computational-basis state, padded with zeros to a given size.

        For the bits :math:`y` of :math:`n` qubits, the matrix is

        .. math::
            (\Lambda_y)_{2k, 2k+1} = -(\Lambda_y)_{2k+1, 2k} = 2 y_k - 1 = -(-1)^{y_k},

        which is :meth:`from_polarizations` at :math:`\lambda_k = (-1)^{y_k}`. The rows and columns
        from :math:`2n` on are zero, so that the block of an outcome on the physical modes can be added
        to a covariance matrix that has more modes.

        :param bits: Bits of shape ``(..., n)``, each equal to 0 or 1.
        :type bits: TensorLike
        :param dim: Size of the matrix, at least ``2n``. Defaults to ``None``, for ``2n``.
        :type dim: Optional[int]
        :param dtype: Dtype of the matrix. Defaults to ``None``, for ``float64``.
        :type dtype: Optional[torch.dtype]
        :return: Antisymmetric matrix of shape ``(..., dim, dim)``, in the backend of ``bits`` and on
            its device.
        :rtype: TensorLike
        :raises ValueError: If a bit is not 0 or 1, or if ``dim`` is smaller than ``2n``.
        """
        if dtype is None:
            dtype = torch.float64
        bits_t = bits if isinstance(bits, torch.Tensor) else torch.as_tensor(np.asarray(bits))
        if bits_t.ndim == 0:
            raise ValueError("expected bits of shape (..., n), got a scalar.")
        bits_t = bits_t.to(infer_real_dtype(torch.empty(0, dtype=dtype)))
        if not bool(torch.all((bits_t == 0) | (bits_t == 1))):
            raise ValueError("every bit must be equal to 0 or 1.")
        n_modes = bits_t.shape[-1]
        if dim is None:
            dim = 2 * n_modes
        if dim < 2 * n_modes:
            raise ValueError(f"dim = {dim} is too small for {n_modes} bits, which need at least {2 * n_modes}.")
        polarizations = 1 - 2 * bits_t
        covariance = cast(torch.Tensor, CovarianceMatrixToolbox.from_polarizations(polarizations))
        padding = dim - 2 * n_modes
        covariance = torch.nn.functional.pad(covariance, (0, padding, 0, padding))
        return convert_like_and_cast_to(covariance, bits, dtype=torch_dtype_name(dtype))

    @staticmethod
    def _as_real_torch(tensor: TensorLike) -> torch.Tensor:
        r"""
        Convert a tensor-like to a real floating ``torch.Tensor`` of the same precision.

        Torch inputs keep their device and their autograd graph. Integer inputs are promoted to ``float64``
        and complex inputs are reduced to their real part.

        :param tensor: The tensor to convert.
        :type tensor: TensorLike
        :return: A real floating tensor.
        :rtype: torch.Tensor
        """
        tensor_t = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(np.asarray(tensor))
        if torch.is_complex(tensor_t):
            tensor_t = torch.real(tensor_t)
        return tensor_t.to(infer_real_dtype(tensor_t))

    @staticmethod
    def _bordered_matrix(covariance_matrix: TensorLike, displacement_vector: TensorLike) -> torch.Tensor:
        r"""
        Border a covariance matrix with a displacement vector, see :meth:`is_pure`.

        :param covariance_matrix: Covariance matrix of shape ``(..., 2m, 2m)``.
        :type covariance_matrix: TensorLike
        :param displacement_vector: Displacement vector of shape ``(..., 2m)``, whose batch dimensions are
            broadcast with the ones of ``covariance_matrix``.
        :type displacement_vector: TensorLike
        :return: The bordered matrix of shape ``(..., 2m + 1, 2m + 1)``, in the precision of
            ``covariance_matrix``.
        :rtype: torch.Tensor
        """
        covariance_t = CovarianceMatrixToolbox._as_real_torch(covariance_matrix)
        displacement_t = CovarianceMatrixToolbox._as_real_torch(displacement_vector)
        if not isinstance(covariance_matrix, torch.Tensor):
            covariance_t = covariance_t.to(displacement_t.device)
        displacement_t = displacement_t.to(covariance_t)
        size = covariance_t.shape[-1] + 1
        batch_shape = tuple(torch.broadcast_shapes(covariance_t.shape[:-2], displacement_t.shape[:-1]))
        bordered = covariance_t.new_zeros(batch_shape + (size, size))
        bordered[..., :-1, :-1] = covariance_t
        bordered[..., :-1, -1] = displacement_t
        bordered[..., -1, :-1] = -displacement_t
        return bordered

    @staticmethod
    def _convert_real_like(result: torch.Tensor, like: TensorLike, real_reference: torch.Tensor) -> TensorLike:
        r"""
        Convert a real result to the backend of ``like`` with the real dtype of ``real_reference``.

        :param result: The tensor to convert.
        :type result: torch.Tensor
        :param like: The tensor whose backend is used.
        :type like: TensorLike
        :param real_reference: The real tensor whose dtype is used.
        :type real_reference: torch.Tensor
        :return: The converted tensor.
        :rtype: TensorLike
        """
        return convert_like_and_cast_to(result, like, dtype=torch_dtype_name(real_reference.dtype))

    @staticmethod
    def _entropy_term(probability: torch.Tensor) -> torch.Tensor:
        r"""
        Return :math:`p \ln p` with the convention :math:`0 \ln 0 = 0` and a finite gradient at zero.

        :param probability: Probabilities of any shape.
        :type probability: torch.Tensor
        :return: The entropy terms, of the same shape.
        :rtype: torch.Tensor
        """
        is_positive = probability > 0
        safe_probability = torch.where(is_positive, probability, torch.ones_like(probability))
        return torch.where(is_positive, probability * torch.log(safe_probability), torch.zeros_like(probability))

    @staticmethod
    def _kernel_projector(bordered_matrix: torch.Tensor) -> torch.Tensor:
        r"""
        Return :math:`\mathbb{1} + \widetilde\Lambda^2`, the projector on the kernel of the bordered matrix of a
        pure state.

        :param bordered_matrix: Real antisymmetric matrix of shape ``(..., 2m + 1, 2m + 1)``.
        :type bordered_matrix: torch.Tensor
        :return: Symmetric matrix of the same shape.
        :rtype: torch.Tensor
        """
        identity = torch.eye(bordered_matrix.shape[-1], dtype=bordered_matrix.dtype, device=bordered_matrix.device)
        return identity + bordered_matrix @ bordered_matrix
