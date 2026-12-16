from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.operation import Operator
from pennylane.wires import Wires

from ...operations.single_particle_transition_matrices.sptm_fswap import SptmCompZX
from ...typing import TensorLike
from ...utils.torch_utils import infer_complex_dtype
from .gaussian_sum import GaussianSum
from .gaussian_term import GaussianTerm
from .monomial_term import MonomialTerm
from .pauli_majorana_fallback import PauliMajoranaFallback
from .projector_term import ProjectorTerm

# Rotations of a Pauli word that PennyLane names directly. Every other one arrives as PauliRot. They
# all share the convention exp(-i theta/2 P), so one builder serves them. RZ is a Majorana bilinear,
# so its row has the rank 1 and costs no branching.
PAULI_WORD_BY_OP_NAME: Dict[str, str] = {"IsingXX": "XX", "IsingYY": "YY", "IsingZZ": "ZZ", "RZ": "Z"}

# The two exact forms of CZ. "projector" removes the zero-weight branches it creates; "peeled" needs
# no matrix inverse.
CZ_ROUTES: Tuple[str, ...] = ("projector", "peeled")


class GateRegistry:
    r"""Table that gives the canonical form :math:`U = G \sum_a c_a G_a` of a PennyLane operation.

    Support for a gate is one row of this table, and :meth:`supported_op_names` is the list of the
    rows:

    ==================  =====  =========================================================
    row                 ``r``  form
    ==================  =====  =========================================================
    ``IsingXX/YY/ZZ``,   1-2   :math:`\cos\frac{\theta}{2} I - i \sin\frac{\theta}{2} P`,
    ``PauliRot``               ``P`` one Majorana monomial at any wire distance
    ``RZ``               1     the matchgate :math:`e^{-i\frac{\theta}{2} Z}` alone
    ``CZ`` (projector)   2     :math:`I - 2 n_j n_k`
    ``CZ`` (peeled)      2     :math:`G\, e^{i\pi/4} (\cos\frac{\pi}{4} I + i \sin\frac{\pi}{4} Z_jZ_k)`
    adjacent ``SWAP``    2     :math:`\mathrm{fSWAP} \cdot \mathrm{CZ}`
    distant ``SWAP``     4     :math:`\frac{1}{2}(I + X_jX_k + Y_jY_k + Z_jZ_k)`
    ==================  =====  =========================================================

    A rotation of a Pauli word costs at most one branching at any wire distance, and a distant
    ``SWAP`` has the rank 4 whatever the distance.

    A rotation whose monomial is a Majorana bilinear (the adjacent :math:`XX`, :math:`YY`, :math:`XY`
    and :math:`YX` rotations, and a :math:`Z` rotation of one qubit, ``RZ`` included) is a matchgate: the row then has
    the rank 1 and the whole gate is in the matchgate factor, so it costs no branching.

    ``CZ`` has two forms because neither is better in every case. The projector form removes the
    zero-weight branches it creates, which no merge can do afterwards. The peeled form needs no
    :math:`(A + \Lambda_{\mathrm{occ}})^{+}` and is always well conditioned. The default is the
    projector form.

    The coefficients and the matchgate factor of a parametrized row are computed in torch from the
    gate parameter as it is given, so they stay attached to its graph and on its device.

    A transition matrix fixes its matchgate :math:`G` up to a sign. With the convention that a
    rotation in the plane of the modes :math:`(a, b)` by the angle :math:`\phi` in
    :math:`(-2\pi, 2\pi)` is :math:`e^{(\phi/2) c_a c_b}`, and that the fermionic swap is the gate of
    :class:`~matchcake.operations.fermionic_swap.CompZX`, every row is equal to its gate, global
    phase included. The transition matrix has the period :math:`2\pi` in :math:`\phi` and the gate
    has the period :math:`4\pi`, so a row of rank 1 is equal to its gate up to a sign for an angle
    outside this range.

    References: matchgate simulability (Valiant 2002; Jozsa-Miyake, arXiv:0804.4050); matchgates and
    SWAP are universal (Hebenstreit et al., arXiv:1908.08833); fermionic linear optics (Bravyi,
    arXiv:quant-ph/0404180).

    :param cz_route: The exact form of ``CZ`` to use, ``"projector"`` (default) or ``"peeled"``.
    :param real_dtype: The real working dtype. A gate angle of lower precision is raised to it.
    :raises ValueError: if ``cz_route`` is not one of :data:`CZ_ROUTES`.
    """

    @staticmethod
    def as_angle_tensor(angle: TensorLike, real_dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Return a gate angle as a real torch tensor of at least the working precision.

        The precision is only raised: a tensor of higher precision than ``real_dtype`` keeps its
        dtype. A torch tensor stays attached to its graph and on its device.

        :param angle: The angle as a python number, a numpy value or a torch tensor.
        :param real_dtype: The real working dtype.
        :return: Real torch tensor.
        :rtype: torch.Tensor
        """
        if not isinstance(angle, torch.Tensor):
            return torch.as_tensor(np.asarray(angle), dtype=real_dtype)
        if not angle.is_floating_point():
            return angle.to(real_dtype)
        if torch.finfo(angle.dtype).bits < torch.finfo(real_dtype).bits:
            return angle.to(real_dtype)
        return angle

    @staticmethod
    def compose_matchgate_factors(inner: Optional[torch.Tensor], outer: torch.Tensor) -> torch.Tensor:
        r"""Transition matrix of the product of two matchgates, ``outer . inner``, the inner one first.

        The transition matrices compose in the reverse order of the many-body product: from
        :math:`M c_\mu M^\dagger = \sum_\nu Q(M)_{\mu\nu} c_\nu` it follows that
        :math:`Q(M_1 M_2) = Q(M_2)\, Q(M_1)`.

        :param inner: Transition matrix of the matchgate applied first, or ``None`` for the identity.
        :param outer: Transition matrix of the matchgate applied second.
        :return: Real transition matrix of the product, at the higher precision of the two.
        :rtype: torch.Tensor
        """
        if inner is None:
            return outer
        dtype = torch.promote_types(inner.dtype, outer.dtype)
        return inner.to(dtype=dtype, device=outer.device) @ outer.to(dtype)

    @staticmethod
    def planar_rotation_sptm(
        rotations: Sequence[Tuple[int, int, TensorLike]],
        dim: int,
        real_dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        r"""Transition matrix of a product of rotations in disjoint Majorana planes.

        For a Majorana bilinear, :math:`e^{\lambda c_a c_b} c_a e^{-\lambda c_a c_b}
        = \cos(2\lambda) c_a - \sin(2\lambda) c_b` and
        :math:`e^{\lambda c_a c_b} c_b e^{-\lambda c_a c_b} = \sin(2\lambda) c_a + \cos(2\lambda) c_b`,
        so the transition matrix is a rotation by :math:`2\lambda` in the plane :math:`(a, b)`.
        Rotations in disjoint planes commute, and their product has one block per plane.

        :param rotations: Triples ``(mode_a, mode_b, angle)`` where ``angle`` is the full rotation
            angle :math:`2\lambda`, a scalar or a tensor with one batch axis shared by the triples.
            The planes must be disjoint.
        :param dim: Majorana dimension of the matrix.
        :param real_dtype: The real working dtype.
        :return: Real orthogonal matrix of shape ``(dim, dim)``, or ``(batch, dim, dim)``, with the
            dtype and on the device of the angles.
        :rtype: torch.Tensor
        :raises ValueError: if two planes share a mode, or if a mode is not in ``[0, dim)``.
        """
        modes = [mode for mode_a, mode_b, _ in rotations for mode in (int(mode_a), int(mode_b))]
        if len(set(modes)) != len(modes) or any(mode < 0 or mode >= dim for mode in modes):
            raise ValueError(
                f"The rotation planes {[(mode_a, mode_b) for mode_a, mode_b, _ in rotations]} must be "
                f"disjoint and within the Majorana dimension {dim}."
            )
        angles = [GateRegistry.as_angle_tensor(angle, real_dtype) for _, _, angle in rotations]
        working_dtype = real_dtype
        device = None
        batch_shape: Tuple[int, ...] = ()
        for angle in angles:
            working_dtype = torch.promote_types(working_dtype, angle.dtype)
            device = angle.device
            if angle.ndim > 0:
                batch_shape = tuple(angle.shape)
        matrix = torch.eye(dim, dtype=working_dtype, device=device).expand(*batch_shape, dim, dim).clone()
        for (mode_a, mode_b, _), angle in zip(rotations, angles):
            cosine, sine = torch.cos(angle.to(working_dtype)), torch.sin(angle.to(working_dtype))
            matrix[..., mode_a, mode_a] = cosine
            matrix[..., mode_a, mode_b] = -sine
            matrix[..., mode_b, mode_a] = sine
            matrix[..., mode_b, mode_b] = cosine
        return matrix

    @staticmethod
    def supported_op_names() -> FrozenSet[str]:
        """Names of the PennyLane operations that have a row.

        :return: The names.
        :rtype: FrozenSet[str]
        """
        return frozenset({"CZ", "SWAP", "PauliRot", *PAULI_WORD_BY_OP_NAME})

    @classmethod
    def cz_entry(
        cls,
        first_qubit: int,
        second_qubit: int,
        n_wires: int,
        route: str,
        real_dtype: torch.dtype = torch.float64,
    ) -> GaussianSum:
        r"""The row of ``CZ(j, k)``, in one of its two exact forms.

        ``"projector"`` is :math:`I - 2 n_j n_k`. ``"peeled"`` is

        .. math::
            e^{-i\frac{\pi}{4} Z_j} e^{-i\frac{\pi}{4} Z_k}\; e^{i\pi/4}
            \bigl(\cos\tfrac{\pi}{4}\, I + i \sin\tfrac{\pi}{4}\, Z_j Z_k\bigr),

        where the two :math:`Z` rotations are the matchgate factor. Both forms have the rank 2.

        :param first_qubit: Index of the first qubit.
        :param second_qubit: Index of the second qubit.
        :param n_wires: Number of qubits.
        :param route: ``"projector"`` or ``"peeled"``.
        :param real_dtype: The real working dtype.
        :return: The gate in canonical form.
        :rtype: GaussianSum
        :raises ValueError: if ``route`` is not one of :data:`CZ_ROUTES`.
        """
        if route not in CZ_ROUTES:
            raise ValueError(f"Unknown CZ route {route!r}; expected one of {CZ_ROUTES}.")
        low, high = sorted((int(first_qubit), int(second_qubit)))
        complex_dtype = infer_complex_dtype(torch.empty(0, dtype=real_dtype))
        if route == "projector":
            return GaussianSum(
                [torch.tensor(1.0, dtype=complex_dtype), torch.tensor(-2.0, dtype=complex_dtype)],
                [MonomialTerm(()), ProjectorTerm(low, high)],
                matchgate_factor=None,
                name=f"CZ({low},{high})[projector]",
            )
        support = (2 * low, 2 * low + 1, 2 * high, 2 * high + 1)
        quarter_turn = torch.tensor(torch.pi / 4, dtype=real_dtype)
        matchgate_factor = cls.planar_rotation_sptm(
            [
                (2 * low, 2 * low + 1, -2 * quarter_turn),
                (2 * high, 2 * high + 1, -2 * quarter_turn),
            ],
            2 * n_wires,
            real_dtype,
        )
        global_phase = torch.exp(1j * quarter_turn.to(complex_dtype))
        return GaussianSum(
            [global_phase * torch.cos(quarter_turn), 1j * global_phase * torch.sin(quarter_turn)],
            [MonomialTerm(()), MonomialTerm(support)],
            matchgate_factor=matchgate_factor,
            name=f"CZ({low},{high})[peeled]",
        )

    @classmethod
    def pauli_rotation_entry(
        cls,
        angle: TensorLike,
        pauli_word_by_wire: Dict,
        wires: Sequence,
        gate_name: str,
        real_dtype: torch.dtype = torch.float64,
    ) -> GaussianSum:
        r"""The row of :math:`e^{-i\frac{\theta}{2} P}` where ``P`` is a parity-even Pauli word.

        Under the Jordan-Wigner transformation, ``P`` is one Majorana monomial, so the gate is
        :math:`\cos\frac{\theta}{2} I - i \sin\frac{\theta}{2}\, s\, M` where :math:`s = \pm 1` is the
        sign between ``P`` and the Hermitian monomial ``M``.

        When ``M`` is a bilinear, the gate is a matchgate and the row has the rank 1: the whole gate
        is the matchgate factor, a rotation by :math:`s\theta` in the Majorana plane of the monomial.

        :param angle: The rotation angle :math:`\theta`, a scalar or a tensor with one batch axis.
        :param pauli_word_by_wire: Map from a device wire label to the Pauli letter that acts on it.
            A wire that is absent has the identity.
        :param wires: All the device wire labels, in qubit order.
        :param gate_name: Name quoted in the parity error and in the label of the row.
        :param real_dtype: The real working dtype.
        :return: The gate in canonical form.
        :rtype: GaussianSum
        :raises NotImplementedError: if the Pauli word is parity-odd.
        """
        wire_list = list(wires)
        word = "".join(pauli_word_by_wire.get(wire, "I") for wire in wire_list)
        PauliMajoranaFallback.assert_parity_even(word, gate_name)
        term, sign = PauliMajoranaFallback.monomial_from_pauli_word(word, wire_list)
        angle_tensor = cls.as_angle_tensor(angle, real_dtype)
        complex_dtype = infer_complex_dtype(angle_tensor)

        if term.is_gaussian:
            mode_a, mode_b = term.monomial_support
            matchgate_factor = cls.planar_rotation_sptm(
                [(mode_a, mode_b, sign.real * angle_tensor)], 2 * len(wire_list), real_dtype
            )
            return GaussianSum(
                [torch.tensor(1.0, dtype=complex_dtype, device=angle_tensor.device)],
                [MonomialTerm(())],
                matchgate_factor=matchgate_factor,
                name=f"{gate_name}[{word}, gaussian]",
            )

        half_angle = angle_tensor / 2
        coefficients = [
            torch.cos(half_angle).to(complex_dtype),
            (-1j * sign) * torch.sin(half_angle).to(complex_dtype),
        ]
        return GaussianSum(coefficients, [MonomialTerm(()), term], matchgate_factor=None, name=f"{gate_name}[{word}]")

    @classmethod
    def swap_entry(
        cls,
        first_qubit: int,
        second_qubit: int,
        wires: Sequence,
        cz_route: str,
        real_dtype: torch.dtype = torch.float64,
    ) -> GaussianSum:
        r"""The row of ``SWAP(j, k)``: :math:`\mathrm{fSWAP} \cdot \mathrm{CZ}` on adjacent wires, else rank 4.

        On adjacent wires, the swap of two qubits is the fermionic swap times ``CZ``, so the row is
        the one of ``CZ`` with the fermionic swap composed into its matchgate factor, and it costs
        one branching. At any distance, :math:`\mathrm{SWAP} = \frac{1}{2}(I + X_jX_k + Y_jY_k +
        Z_jZ_k)` is a sum of four even Majorana monomials, so a distant swap has the rank 4 and needs
        no chain of adjacent swaps.

        :param first_qubit: Index of the first qubit.
        :param second_qubit: Index of the second qubit.
        :param wires: All the device wire labels, in qubit order.
        :param cz_route: The form of ``CZ`` used on adjacent wires.
        :param real_dtype: The real working dtype.
        :return: The gate in canonical form.
        :rtype: GaussianSum
        :raises ValueError: if ``cz_route`` is not one of :data:`CZ_ROUTES`.
        """
        wire_list = list(wires)
        n_wires = len(wire_list)
        low, high = sorted((int(first_qubit), int(second_qubit)))
        if high - low == 1:
            cz_sum = cls.cz_entry(low, high, n_wires, cz_route, real_dtype)
            fswap = torch.as_tensor(
                np.asarray(qml.math.toarray(SptmCompZX(wires=[low, high]).sptm_matrix(Wires(range(n_wires))))),
                dtype=real_dtype,
            )
            return GaussianSum(
                cz_sum.coefficients,
                cz_sum.terms,
                matchgate_factor=cls.compose_matchgate_factors(cz_sum.matchgate_factor, fswap),
                name=f"SWAP({low},{high})[fSWAP.CZ]",
            )
        complex_dtype = infer_complex_dtype(torch.empty(0, dtype=real_dtype))
        coefficients: List[torch.Tensor] = [torch.tensor(0.5, dtype=complex_dtype)]
        terms: List[GaussianTerm] = [MonomialTerm(())]
        for pauli in "XYZ":
            letters = ["I"] * n_wires
            letters[low], letters[high] = pauli, pauli
            term, sign = PauliMajoranaFallback.monomial_from_pauli_word("".join(letters), wire_list)
            coefficients.append(torch.tensor(0.5 * sign, dtype=complex_dtype))
            terms.append(term)
        return GaussianSum(coefficients, terms, matchgate_factor=None, name=f"SWAP({low},{high})[4-monomial]")

    def __init__(self, cz_route: str = "projector", real_dtype: torch.dtype = torch.float64):
        if cz_route not in CZ_ROUTES:
            raise ValueError(f"Unknown CZ route {cz_route!r}; expected one of {CZ_ROUTES}.")
        self.cz_route = cz_route
        self.real_dtype = real_dtype

    def __repr__(self) -> str:
        return f"{type(self).__name__}(cz_route={self.cz_route!r}, real_dtype={self.real_dtype})"

    def lookup(self, operation: Operator, wires: Sequence) -> Optional[GaussianSum]:
        """Return the canonical form of an operation, or ``None`` when it has no row.

        ``None`` means that the operation is not in the table. The caller then tries the matchgate
        path and, after it,
        :class:`~matchcake.devices.branch_tensor.pauli_majorana_fallback.PauliMajoranaFallback`.

        :param operation: The operation to look up.
        :param wires: All the device wire labels, in qubit order.
        :return: The gate in canonical form, or ``None``.
        :rtype: Optional[GaussianSum]
        :raises ValueError: if the operation has a row and acts on a wire that is not in ``wires``, or
            if a label of ``wires`` is repeated.
        :raises NotImplementedError: if the operation is a rotation of a parity-odd Pauli word.
        """
        if operation.name not in self.supported_op_names():
            return None
        wire_list = list(wires)
        PauliMajoranaFallback.assert_distinct_wires(wire_list)
        unknown_wires = [wire for wire in operation.wires if wire not in wire_list]
        if unknown_wires:
            raise ValueError(
                f"The gate '{operation.name}' acts on wires {unknown_wires}, which are not in the device "
                f"wires {wire_list}."
            )
        qubits = [wire_list.index(wire) for wire in operation.wires]
        if operation.name == "CZ":
            return self.cz_entry(qubits[0], qubits[1], len(wire_list), self.cz_route, self.real_dtype)
        if operation.name == "SWAP":
            return self.swap_entry(qubits[0], qubits[1], wire_list, self.cz_route, self.real_dtype)
        if operation.name == "PauliRot":
            word = operation.hyperparameters["pauli_word"]
        else:
            word = PAULI_WORD_BY_OP_NAME[operation.name]
        pauli_word_by_wire = dict(zip(list(operation.wires), word))
        return self.pauli_rotation_entry(
            operation.data[0], pauli_word_by_wire, wire_list, operation.name, self.real_dtype
        )
