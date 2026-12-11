from typing import Optional, Union

import pennylane as qml
import torch

from ..typing import TensorLike
from ._pfaffian import signed_pfaffian
from .math import complex_dtype_name_like, convert_and_cast_like, convert_like_and_cast_to
from .torch_utils import infer_complex_dtype, infer_real_dtype


class BranchCovarianceToolbox:
    r"""
    Static toolbox for the covariance matrices of a state written as a sum of Gaussian branches.

    A branch is one fermionic Gaussian state of the sum. Its covariance matrix is stored in a lifted
    frame of :math:`2n + 2` Majorana modes: the :math:`2n` physical modes, one ancilla mode at index
    :math:`2n` and a parity marker at index :math:`2n + 1`. In that frame every branch has a definite
    parity, also when the input state is a product state with a displacement.

    The methods lift a transition matrix or a product state into that frame, build the transition
    covariance of a pair of branches, and project a branch on two occupied modes.
    :class:`~matchcake.utils.covariance_matrix_toolbox.CovarianceMatrixToolbox` holds the tools for the
    physical covariance matrix of a single state.

    :cvar DEGENERATE_OVERLAP_TOL: Squared overlap below which two branches count as orthogonal, in
        double precision. See :meth:`degenerate_overlap_tol` for the value at another precision.
    """

    DEGENERATE_OVERLAP_TOL = 1e-4
    _OCCUPIED_BLOCK = torch.tensor([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=torch.float64)
    _REFERENCE_EPS = float(torch.finfo(torch.complex128).eps)
    _TOL_EPS_EXPONENT = 0.25

    @staticmethod
    def degenerate_overlap_tol(reference: Union[torch.dtype, TensorLike]) -> float:
        r"""
        Squared overlap below which two branches count as orthogonal, at the given precision.

        An observable normalized by the overlap of a branch pair loses accuracy as the pair approaches
        orthogonality: its relative error grows as :math:`\epsilon / |\langle\phi_a|\phi_b\rangle|^2`,
        with :math:`\epsilon` the machine epsilon. A pair below the threshold must be treated as
        orthogonal and evaluated without that normalization.

        The threshold scales with the precision as

        .. math::
            \mathrm{tol}(\epsilon) = \mathrm{tol}_{128}\, (\epsilon / \epsilon_{128})^{1/4},

        where :math:`\mathrm{tol}_{128}` is :attr:`DEGENERATE_OVERLAP_TOL`. This gives ``1e-4`` at
        ``complex128`` and about ``1.5e-2`` at ``complex64``. The relative error at the threshold is
        :math:`\epsilon / \mathrm{tol}`, about ``2e-12`` at ``complex128`` and ``8e-6`` at ``complex64``.
        The exponent was calibrated on 375 branch pairs with squared overlaps from ``5e-3`` to ``0.8``.

        :param reference: A torch dtype, or a tensor from which the complex precision is inferred.
        :type reference: Union[torch.dtype, TensorLike]
        :return: Threshold on the squared overlap, in ``(0, 1)``.
        :rtype: float
        :raises ValueError: If the threshold reaches 1 at this precision, since every pair would then
            count as orthogonal.
        """
        dtype = reference if isinstance(reference, torch.dtype) else infer_complex_dtype(reference)
        tol = (
            BranchCovarianceToolbox.DEGENERATE_OVERLAP_TOL
            * (float(torch.finfo(dtype).eps) / BranchCovarianceToolbox._REFERENCE_EPS)
            ** BranchCovarianceToolbox._TOL_EPS_EXPONENT
        )
        if tol >= 1.0:
            raise ValueError(
                f"no sound degeneracy threshold exists at {dtype}: the scaled threshold is {tol:.3g}, "
                f"so every branch pair would be flagged degenerate. Work at a higher precision."
            )
        return tol

    @staticmethod
    def lift_sptm(sptm: TensorLike) -> TensorLike:
        r"""
        Lift a single-particle transition matrix to the frame of :math:`2n + 2` Majorana modes.

        A matchgate circuit does not act on the ancilla mode and the parity marker, so the lift is

        .. math::
            \widetilde{Q} = \begin{bmatrix} Q & 0 \\ 0 & \mathbb{1}_2 \end{bmatrix}.

        It differs from
        :func:`~matchcake.devices.expval_strategies.m_pfaffian._extended_covariance.sptm_lift`, which
        adds a single row and column for the frame of :math:`2n + 1` modes.

        :param sptm: Orthogonal transition matrix of shape ``(..., 2n, 2n)``.
        :type sptm: TensorLike
        :return: Lifted matrix of shape ``(..., 2n+2, 2n+2)``, in the backend and dtype of the input.
        :rtype: TensorLike
        """
        real_dtype = infer_real_dtype(sptm)
        sptm_real = torch.as_tensor(qml.math.real(sptm), dtype=real_dtype)
        batch = sptm_real.shape[:-2]
        two_n = sptm_real.shape[-1]

        lifted = torch.zeros(*batch, two_n + 2, two_n + 2, dtype=real_dtype, device=sptm_real.device)
        lifted[..., :two_n, :two_n] = sptm_real
        lifted[..., two_n, two_n] = 1.0
        lifted[..., two_n + 1, two_n + 1] = 1.0
        return convert_and_cast_like(lifted, sptm)

    @staticmethod
    def lift_from_product_state(covariance: TensorLike, displacement: TensorLike) -> TensorLike:
        r"""
        Lift a product state to the frame of :math:`2n + 2` Majorana modes.

        With :math:`\Lambda` the covariance matrix and :math:`d` the displacement vector of the product
        state, the lifted covariance matrix is

        .. math::
            M = \begin{bmatrix} \Lambda & b_0 & -d \\ -b_0^T & 0 & m \\ d^T & -m & 0 \end{bmatrix}.

        It is real, antisymmetric and satisfies :math:`M^2 = -\mathbb{1}`. The column at index
        :math:`2n` belongs to the ancilla mode and the column at index :math:`2n + 1` to the parity
        marker.

        The vector :math:`u = (b_0, -m)` is the unit null vector of the antisymmetric matrix of odd size

        .. math::
            K = \begin{bmatrix} \Lambda & -d \\ d^T & 0 \end{bmatrix}, \qquad
            u_\mu = (-1)^{n + 1 + \mu}\, \mathrm{Pf}(K_{\hat\mu}),

        where :math:`K_{\hat\mu}` is :math:`K` without its row and column :math:`\mu`. This gives
        :math:`m = (-1)^n \mathrm{Pf}(\Lambda)`, which is the expectation value of the parity
        :math:`\prod_k Z_k`. No division is involved, so a state with :math:`m = 0`, such as
        :math:`|+\rangle^{\otimes n}`, is lifted like any other. A basis state has :math:`d = 0` and
        gives :math:`M = \Lambda \oplus m \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}` with
        :math:`m = \pm 1` its parity.

        The lift is a polynomial of its inputs, hence differentiable, and :math:`\mathrm{Pf}(M) =
        (-1)^n` for every state. The lifts of two product states are then in the same parity sector
        and their overlap is the overlap of the two states.

        :param covariance: Real antisymmetric covariance matrices of shape ``(..., 2n, 2n)``.
        :type covariance: TensorLike
        :param displacement: Real displacement vectors :math:`d_\mu = \langle c_\mu \rangle` of shape
            ``(..., 2n)``. Its batch dimensions broadcast against those of ``covariance``.
        :type displacement: TensorLike
        :return: Lifted covariance matrices of shape ``(..., 2n+2, 2n+2)``, in the backend and dtype of
            ``covariance``.
        :rtype: TensorLike
        :raises ValueError: If the shapes of the inputs do not match, or if the lifted matrix does not
            satisfy :math:`M^2 = -\mathbb{1}`, which means that the inputs do not describe a state that
            one ancilla mode can lift.
        """
        real_dtype = infer_real_dtype(covariance)
        covariance_real = torch.as_tensor(qml.math.real(covariance), dtype=real_dtype)
        displacement_real = torch.as_tensor(
            qml.math.real(displacement), dtype=real_dtype, device=covariance_real.device
        )
        dim = covariance_real.shape[-1]
        if covariance_real.ndim < 2 or covariance_real.shape[-2] != dim or dim % 2 == 1:
            raise ValueError(f"expected a covariance of shape (..., 2n, 2n), got {tuple(covariance_real.shape)}.")
        if displacement_real.ndim < 1 or displacement_real.shape[-1] != dim:
            raise ValueError(
                f"expected a displacement of shape (..., {dim}) for a covariance of size {dim}, "
                f"got {tuple(displacement_real.shape)}."
            )
        try:
            batch = torch.broadcast_shapes(covariance_real.shape[:-2], displacement_real.shape[:-1])
        except RuntimeError as error:
            raise ValueError(
                f"the batch dimensions of a covariance of shape {tuple(covariance_real.shape)} and of a "
                f"displacement of shape {tuple(displacement_real.shape)} do not broadcast."
            ) from error
        device = covariance_real.device

        marked = torch.zeros(*batch, dim + 1, dim + 1, dtype=real_dtype, device=device)
        marked[..., :dim, :dim] = covariance_real
        marked[..., :dim, dim] = -displacement_real
        marked[..., dim, :dim] = displacement_real

        modes = torch.arange(dim + 1, device=device)
        kept_modes = modes.expand(dim + 1, dim + 1)[modes[:, None] != modes[None, :]].reshape(dim + 1, dim)
        minors = marked[..., kept_modes[:, :, None], kept_modes[:, None, :]]  # (..., 2n+1, 2n, 2n)
        alternating_signs = ((-1) ** (dim // 2 + 1) * (1 - 2 * (modes % 2))).to(real_dtype)
        null_vector = alternating_signs * signed_pfaffian(minors, dtype=real_dtype)  # (..., 2n+1)
        ancilla_coupling, scale = null_vector[..., :dim], -null_vector[..., dim]

        lifted = torch.zeros(*batch, dim + 2, dim + 2, dtype=real_dtype, device=device)
        lifted[..., :dim, :dim] = covariance_real
        lifted[..., :dim, dim] = ancilla_coupling
        lifted[..., dim, :dim] = -ancilla_coupling
        lifted[..., :dim, dim + 1] = -displacement_real
        lifted[..., dim + 1, :dim] = displacement_real
        lifted[..., dim, dim + 1] = scale
        lifted[..., dim + 1, dim] = -scale

        identity = torch.eye(dim + 2, dtype=real_dtype, device=device)
        defects = torch.abs(lifted.detach() @ lifted.detach() + identity).flatten(start_dim=-2)
        defect = float(defects.max()) if defects.numel() > 0 else 0.0
        if not defect <= float(torch.finfo(real_dtype).eps) ** 0.5:
            raise ValueError(
                f"lift_from_product_state: the lifted matrix is {defect:.3g} away from M^2 = -1, so the "
                f"covariance and displacement do not describe a product state and one ancilla mode "
                f"cannot lift them."
            )
        return convert_and_cast_like(lifted, covariance)

    @staticmethod
    def transition_cov(cov_a: TensorLike, cov_b: TensorLike, marker: Optional[int] = None) -> TensorLike:
        r"""
        Transition covariance matrix of pairs of branches.

        For two branches with real orthogonal covariance matrices :math:`M_a` and :math:`M_b` of even
        size :math:`D`, it is

        .. math::
            \Gamma = 2i\, \bar P_a (\bar P_a + P_b)^{+} \bar P_b, \qquad
            P_x = \tfrac{1}{2}(\mathbb{1} + i M_x), \quad \bar P_x = \tfrac{1}{2}(\mathbb{1} - i M_x),

        made antisymmetric as :math:`(\Gamma - \Gamma^T) / 2`. This removes the diagonal of the raw
        product and leaves its other entries unchanged. The transition covariance of a branch with
        itself is its covariance matrix.

        The matrix :math:`\bar P_a + P_b` is singular exactly when the two branches are orthogonal. The
        pseudo-inverse then returns a finite matrix without physical meaning, which the caller must
        discard; see :meth:`degenerate_overlap_tol`.

        In the lifted frame, pass the index of the parity marker as ``marker``: its row and column are
        multiplied by :math:`-i`, so that the same Wick rule holds for operators of both parities.

        The two inputs broadcast against each other: ``cov[:, None]`` and ``cov[None, :]`` give the
        transition covariance of every pair of a stack of branches.

        :param cov_a: Real orthogonal covariance matrices of shape ``(..., D, D)``.
        :type cov_a: TensorLike
        :param cov_b: Real orthogonal covariance matrices of shape ``(..., D, D)``.
        :type cov_b: TensorLike
        :param marker: Index of the parity marker in the lifted frame. Defaults to ``None``, for
            covariance matrices that are not lifted.
        :type marker: Optional[int]
        :return: Complex antisymmetric matrices of the broadcast shape ``(..., D, D)``, in the backend
            of ``cov_a`` and in the complex dtype of its precision.
        :rtype: TensorLike
        """
        complex_dtype = infer_complex_dtype(cov_a)
        matrix_a = torch.as_tensor(
            qml.math.toarray(cov_a) if not isinstance(cov_a, torch.Tensor) else cov_a, dtype=complex_dtype
        )
        matrix_b = torch.as_tensor(
            qml.math.toarray(cov_b) if not isinstance(cov_b, torch.Tensor) else cov_b, dtype=complex_dtype
        )
        dim = matrix_a.shape[-1]
        eye = torch.eye(dim, dtype=complex_dtype, device=matrix_a.device)

        proj_b = (eye + 1j * matrix_b) / 2
        proj_bar_a = (eye - 1j * matrix_a) / 2
        proj_bar_b = (eye - 1j * matrix_b) / 2
        gamma = 1j * (2 * proj_bar_a @ torch.linalg.pinv(proj_bar_a + proj_b) @ proj_bar_b)

        if marker is not None:
            gamma[..., marker, :] = gamma[..., marker, :] * (-1j)
            gamma[..., :, marker] = gamma[..., :, marker] * (-1j)

        gamma = 0.5 * (gamma - gamma.transpose(-1, -2))
        # The inputs are real, so the result is cast to the complex dtype and not to their dtype.
        return convert_like_and_cast_to(gamma, cov_a, dtype=complex_dtype_name_like(matrix_a))

    @staticmethod
    def condition_occupied(covariance: TensorLike, j: int, k: int) -> TensorLike:
        r"""
        Covariance matrix of a branch after the projection of qubits ``j`` and ``k`` on :math:`|11\rangle`.

        Let :math:`S = \{2j, 2j+1, 2k, 2k+1\}` be the Majorana modes of the two qubits and :math:`R` the
        other modes, so that the covariance matrix reads
        :math:`\Lambda = \begin{bmatrix} A & B \\ -B^T & C \end{bmatrix}` in the blocks :math:`(S, R)`.
        With :math:`\Lambda_{\mathrm{occ}}` the covariance matrix of :math:`|11\rangle`, the projected
        branch has

        .. math::
            \Lambda'|_{S} = \Lambda_{\mathrm{occ}}, \quad \Lambda'|_{S, R} = 0, \quad
            \Lambda'|_R = C + B^T (A + \Lambda_{\mathrm{occ}})^{+} B.

        The matrix :math:`A + \Lambda_{\mathrm{occ}}` is singular exactly when the projection
        annihilates the branch. The pseudo-inverse then returns a finite matrix without physical
        meaning, for a branch of zero weight that the caller must discard.

        :param covariance: Real antisymmetric covariance matrices of shape ``(..., D, D)``.
        :type covariance: TensorLike
        :param j: Index of the first qubit.
        :type j: int
        :param k: Index of the second qubit, different from ``j``.
        :type k: int
        :return: Covariance matrices of shape ``(..., D, D)``, in the backend and dtype of the input.
            An integer input is returned as ``float64``, since the result is not integer in general.
        :rtype: TensorLike
        :raises ValueError: If ``covariance`` is complex, if ``j == k``, or if a qubit is out of range.
        """
        covariance_t = torch.as_tensor(
            qml.math.toarray(covariance) if not isinstance(covariance, torch.Tensor) else covariance
        )
        if torch.is_complex(covariance_t):
            raise ValueError(
                "condition_occupied expects a real covariance; the Schur complement below is real, so "
                "a complex input would have its imaginary part silently discarded."
            )
        integer_input = not torch.is_floating_point(covariance_t)
        if integer_input:
            covariance_t = covariance_t.to(torch.float64)
        dim = covariance_t.shape[-1]
        if j == k:
            raise ValueError(f"condition_occupied expects two distinct qubits, got j = k = {j}.")
        if min(j, k) < 0 or 2 * max(j, k) + 1 >= dim:
            raise ValueError(f"qubits j = {j} and k = {k} are out of range for a covariance of size {dim}.")
        occupied_modes = [2 * j, 2 * j + 1, 2 * k, 2 * k + 1]
        rest_modes = [mode for mode in range(dim) if mode not in occupied_modes]
        occupied_index = torch.as_tensor(occupied_modes, dtype=torch.long, device=covariance_t.device)
        rest_index = torch.as_tensor(rest_modes, dtype=torch.long, device=covariance_t.device)
        occupied_block = BranchCovarianceToolbox._OCCUPIED_BLOCK.to(
            dtype=covariance_t.dtype, device=covariance_t.device
        )

        block_pinned = covariance_t.index_select(-2, occupied_index).index_select(-1, occupied_index)
        block_cross = covariance_t.index_select(-2, occupied_index).index_select(-1, rest_index)
        block_rest = covariance_t.index_select(-2, rest_index).index_select(-1, rest_index)
        conditioned_rest = (
            block_rest + block_cross.transpose(-1, -2) @ torch.linalg.pinv(block_pinned + occupied_block) @ block_cross
        )

        conditioned = torch.zeros_like(covariance_t)
        conditioned[..., occupied_index[:, None], occupied_index[None, :]] = occupied_block
        conditioned[..., rest_index[:, None], rest_index[None, :]] = conditioned_rest
        if integer_input:
            return convert_like_and_cast_to(conditioned, covariance, dtype="float64")
        return convert_and_cast_like(conditioned, covariance)
