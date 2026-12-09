from typing import Optional

import torch


@torch.no_grad()
def sample_outcomes(
    m_fixed: torch.Tensor,
    shots: int,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    r"""
    Draw outcome bitstrings from the distribution :math:`p(y) = 2^{-k} |\mathrm{Pf}(M + \Lambda_y)|`.

    The bits are drawn one after the other. With :math:`m` the entry ``(0, 1)`` of the current matrix,
    the next bit is 1 with probability :math:`(1 + m) / 2`. The two modes of that bit are then
    eliminated by a Schur complement for the drawn value only. A shot costs :math:`O(k^3)` and no
    Pfaffian is evaluated, whereas the samplers of :mod:`~matchcake.devices.sampling_strategies`
    evaluate a Pfaffian for every candidate prefix.

    The bits follow the convention :math:`(\Lambda_y)_{2j, 2j+1} = 2 y_j - 1` of
    :meth:`~matchcake.utils.covariance_matrix_toolbox.CovarianceMatrixToolbox.basis_state_covariance_block`,
    in the big-endian order of ``NIFDevice.states_to_binary``.

    :param m_fixed: Real antisymmetric matrices :math:`M` of shape ``(..., 2k, 2k)`` for which
        :math:`p` is a probability distribution, such as the covariance matrix of a fermionic Gaussian
        state.
    :type m_fixed: torch.Tensor
    :param shots: Number of samples, at least 1.
    :type shots: int
    :param generator: Random generator of the draws. Defaults to ``None``, for the global generator.
    :type generator: Optional[torch.Generator]
    :return: Bits of shape ``(shots, ..., k)``.
    :rtype: torch.Tensor
    :raises ValueError: If ``m_fixed`` is complex or is not a batch of square matrices of even size,
        or if ``shots < 1``.
    """
    if m_fixed.dtype.is_complex:
        raise ValueError("sampling requires a real covariance family")
    if m_fixed.ndim < 2 or m_fixed.shape[-1] != m_fixed.shape[-2] or m_fixed.shape[-1] % 2 == 1:
        raise ValueError(f"expected (..., 2k, 2k), got shape {tuple(m_fixed.shape)}")
    if shots < 1:
        raise ValueError("shots must be >= 1")

    n_qubits = m_fixed.shape[-1] // 2
    device = m_fixed.device
    states = m_fixed.unsqueeze(0).expand(shots, *m_fixed.shape).contiguous()
    bits = []
    for level in range(n_qubits):
        pivot_entry = states[..., 0, 1]  # (shots, *batch)
        p_one = (pivot_entry.clamp(-1.0, 1.0) + 1.0) / 2.0
        uniform = torch.rand(p_one.shape, dtype=p_one.dtype, device=device, generator=generator)
        bit = uniform < p_one
        sign = torch.where(bit, torch.ones_like(pivot_entry), -torch.ones_like(pivot_entry))
        pivot = pivot_entry + sign
        bits.append(bit)
        if level < n_qubits - 1:
            safe_pivot = torch.where(pivot.abs() > 0, pivot, torch.ones_like(pivot))
            row_block_0 = states[..., 0, 2:]
            row_block_1 = states[..., 1, 2:]
            update = row_block_1.unsqueeze(-1) * row_block_0.unsqueeze(-2)
            update = update - update.transpose(-1, -2)
            states = states[..., 2:, 2:] + update / safe_pivot[..., None, None]
    return torch.stack(bits, dim=-1).long()
