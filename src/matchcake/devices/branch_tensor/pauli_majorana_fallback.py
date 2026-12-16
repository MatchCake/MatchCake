import itertools
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.operation import Operator

from ...operations.single_particle_transition_matrices.single_particle_transition_matrix import (
    SingleParticleTransitionMatrixOperation,
)
from ...typing import TensorLike
from ...utils.jordan_wigner import JordanWigner
from ...utils.torch_utils import infer_complex_dtype, infer_real_dtype
from .gaussian_sum import GaussianSum
from .gaussian_term import GaussianTerm
from .monomial_term import MonomialTerm

PAULI_LETTERS = "IXYZ"

# Power of the machine epsilon, times the largest entry compared, under which a Pauli coefficient or
# a parity-odd entry of a gate matrix is read as round-off: 1.8e-12 in double precision and 6.4e-6
# in single precision.
ROUND_OFF_EXPONENT = 0.75

# Largest number of wires of a gate decomposed from its matrix: the number of Pauli words grows as
# 4 ** wires.
MAX_FALLBACK_WIRES = 6


class PauliMajoranaFallback:
    r"""Canonical form of a gate that has no registry row, built from its Pauli decomposition.

    The matrix :math:`U` of a gate on :math:`k` wires is expanded on the Pauli words,

    .. math::
        U = \sum_P u_P\, P, \qquad u_P = 2^{-k}\, \mathrm{Tr}(P\, U),

    and the Jordan-Wigner transformation maps each word to one Majorana monomial. The result is a
    :class:`~matchcake.devices.branch_tensor.gaussian_sum.GaussianSum` without matchgate factor, of
    rank :math:`r \le 4^k`. A registry row can have a lower rank.

    Each coefficient :math:`u_P` is linear in the gate matrix and is computed in torch from the
    matrix as it is given, so a gate that goes through the fallback stays differentiable in its
    parameters. A word is kept when its coefficient is not zero, or when the first derivative of its
    coefficient in a parameter of the gate is not zero: a coefficient such as
    :math:`\sin\frac{\theta}{2}` vanishes at :math:`\theta = 0` and still carries a gradient there.
    The derivative is read from the autograd graph of the matrix, so this holds for a matrix computed
    from torch parameters, and with the default tolerance only. A word whose coefficient and first
    derivative are both zero is dropped, so derivatives of second order can miss a term at such a
    point. A matrix that is itself the differentiated leaf is decomposed from its values alone.

    As a consequence, a gate family that leaves the even sector is refused at every parameter value
    when its parameter is differentiated, also where the gate is the identity.

    This class also owns the restriction to the even sector, through two guards.
    :meth:`assert_parity_even` tests a Pauli word, which maps to an odd Majorana monomial exactly when
    it has an odd number of :math:`X` and :math:`Y` factors. :meth:`assert_parity_even_matrix` tests a
    gate matrix against the parity operator, for a gate that is never decomposed, such as an
    operation typed as a matchgate whose matrix is not one.

    The restriction excludes :math:`X`, :math:`Y`, :math:`R_x`, :math:`R_y`, :math:`H`, ``CNOT`` and
    every other gate that does not commute with the parity. It depends on the frame: a circuit can
    leave the even sector in one frame and stay in it after a conjugation by a global Clifford, such
    as :math:`H` on every wire.

    A batched gate matrix is refused.

    References: fermionic linear optics (Bravyi, arXiv:quant-ph/0404180); matchgates and SWAP are
    universal (Hebenstreit et al., arXiv:1908.08833).

    :param coefficient_tol: Pauli coefficients of magnitude at or below this are dropped, whatever
        their derivative. ``None`` (default) drops the coefficients below the round-off of the
        precision of the gate matrix, relative to the largest coefficient, unless their first
        derivative is above it.
    """

    @staticmethod
    def as_matrix_tensor(matrix: TensorLike) -> torch.Tensor:
        """Return a gate matrix as a complex torch tensor, attached to its graph.

        A torch tensor keeps its precision and its device. Any other value is converted from numpy.

        :param matrix: The gate matrix.
        :return: The matrix as a complex torch tensor.
        :rtype: torch.Tensor
        """
        if isinstance(matrix, torch.Tensor):
            tensor = matrix
        else:
            tensor = torch.as_tensor(np.asarray(qml.math.toarray(matrix)))
        if torch.is_complex(tensor):
            return tensor
        return tensor.to(infer_complex_dtype(tensor))

    @staticmethod
    def assert_distinct_wires(wires: Sequence) -> None:
        """Refuse device wires with a repeated label, which would place one Pauli letter on two qubits.

        :param wires: All the device wire labels, in qubit order.
        :return: None
        :raises ValueError: if a label is repeated.
        """
        wire_list = list(wires)
        if len(set(wire_list)) != len(wire_list):
            raise ValueError(f"The device wires must be distinct, got {wire_list}.")

    @staticmethod
    def assert_parity_even(pauli_word: str, gate_name: str) -> None:
        r"""Refuse a Pauli word that maps to an odd Majorana monomial.

        :param pauli_word: Pauli string, with characters in ``IXYZ``.
        :param gate_name: Name of the gate the word comes from, quoted in the error.
        :return: None
        :raises NotImplementedError: if the word has an odd number of ``X`` and ``Y`` factors.
        """
        if PauliMajoranaFallback.is_parity_even(pauli_word):
            return
        raise NotImplementedError(
            f"The gate '{gate_name}' has a component on the Pauli word '{pauli_word}', which has an odd "
            f"number of X and Y factors and maps to a Majorana monomial of odd weight. "
            f"{PauliMajoranaFallback._parity_scope_message()}"
        )

    @staticmethod
    def assert_parity_even_matrix(matrix: TensorLike, gate_name: str) -> None:
        r"""Refuse a gate matrix that does not preserve the fermion parity.

        A gate preserves the parity exactly when it commutes with :math:`P = \prod_q Z_q`, and a gate
        on :math:`k` wires commutes with :math:`P` exactly when it commutes with :math:`Z^{\otimes k}`
        on its own wires. In the computational basis this means that the matrix has no entry between
        two basis states of different parities, which is what is tested.

        The entries are compared to the round-off of the precision of the matrix, relative to its
        largest entry.

        :param matrix: The gate matrix of shape ``(..., 2^k, 2^k)``.
        :param gate_name: Name of the gate, quoted in the error.
        :return: None
        :raises NotImplementedError: if the gate does not commute with the parity operator.
        :raises ValueError: if the matrix is not square with a power of two as its size, or if it
            has an entry that is not finite.
        """
        tensor = PauliMajoranaFallback.as_matrix_tensor(matrix).detach()
        n_wires = PauliMajoranaFallback._n_wires_of_matrix(tensor, gate_name)
        PauliMajoranaFallback._assert_finite(tensor, gate_name)
        parities = torch.as_tensor(
            [bin(index).count("1") % 2 for index in range(2**n_wires)], dtype=torch.long, device=tensor.device
        )
        is_odd_entry = parities[:, None] != parities[None, :]  # (2^k, 2^k)
        magnitudes = tensor.abs()
        odd_magnitude = float((magnitudes * is_odd_entry).max())
        if odd_magnitude <= PauliMajoranaFallback._round_off(tensor) * float(magnitudes.max()):
            return
        raise NotImplementedError(
            f"The gate '{gate_name}' does not commute with the fermion parity operator. "
            f"{PauliMajoranaFallback._parity_scope_message()}"
        )

    @staticmethod
    def assert_parity_even_operation(operation: Operator) -> None:
        r"""Refuse an operation whose matrix does not preserve the fermion parity.

        The matrix of the operation is tested, whatever its class: a
        :class:`~matchcake.operations.matchgate_operation.MatchgateOperation` is tested as any other
        gate, so one that carries a matrix that is not a matchgate cannot pass as a matchgate. A
        :class:`~matchcake.operations.single_particle_transition_matrices.single_particle_transition_matrix.SingleParticleTransitionMatrixOperation`
        has no gate matrix. It is Gaussian by construction, and it preserves the parity exactly when
        its transition matrix is a rotation, so the sign of its determinant is tested.

        :param operation: The operation to test.
        :return: None
        :raises NotImplementedError: if the gate does not commute with the parity operator.
        :raises ValueError: if the operation has no matrix.
        """
        if isinstance(operation, SingleParticleTransitionMatrixOperation):
            sptm = operation.sptm_matrix()
            if not isinstance(sptm, torch.Tensor):
                sptm = torch.as_tensor(np.asarray(qml.math.toarray(sptm)))
            if bool((torch.linalg.det(sptm.detach().to(torch.float64)) > 0).all()):
                return
            raise NotImplementedError(
                f"The transition matrix of the gate '{operation.name}' has a negative determinant: it is a "
                f"reflection, which flips the fermion parity. {PauliMajoranaFallback._parity_scope_message()}"
            )
        if not operation.has_matrix:
            raise ValueError(
                f"The gate '{operation.name}' has no matrix, so its parity cannot be tested. Decompose it first."
            )
        PauliMajoranaFallback.assert_parity_even_matrix(operation.matrix(), operation.name)

    @staticmethod
    def is_parity_even(pauli_word: str) -> bool:
        """Whether a Pauli word maps to a Majorana monomial of even weight.

        :param pauli_word: Pauli string, with characters in ``IXYZ``.
        :return: True when the number of ``X`` and ``Y`` factors is even.
        :rtype: bool
        """
        return sum(1 for character in pauli_word if character in "XY") % 2 == 0

    @staticmethod
    def monomial_from_pauli_word(pauli_word: str, wires: Sequence) -> Tuple[MonomialTerm, complex]:
        r"""Map a Pauli word to its Hermitian Majorana monomial and the sign between the two.

        The Jordan-Wigner transformation gives :math:`P = \lambda\, c_S`. With
        :math:`\kappa_w = i^{w(w-1)/2}`, this reads :math:`P = (\lambda / \kappa_w) M` where :math:`M`
        is Hermitian and involutive, and :math:`\lambda / \kappa_w` is always :math:`\pm 1`.

        :param pauli_word: Pauli string over ``wires``, with characters in ``IXYZ``.
        :param wires: Device wire labels in qubit order.
        :return: ``(term, sign)`` with ``sign`` a complex :math:`\pm 1`.
        :rtype: Tuple[MonomialTerm, complex]
        """
        wire_list = list(wires)
        support, phase = JordanWigner(len(wire_list)).pauli_to_majorana(pauli_word, wire_list)
        term = MonomialTerm(tuple(int(mode) for mode in support))
        return term, complex(phase) / MonomialTerm.phase_convention(term.weight)

    @staticmethod
    def pauli_coefficients(matrix: torch.Tensor) -> torch.Tensor:
        r"""Coefficients :math:`u_P = 2^{-k}\, \mathrm{Tr}(P\, U)` of a gate matrix on every Pauli word.

        The trace is taken one wire at a time, which costs :math:`k\, 4^k` operations in place of the
        :math:`16^k` of one trace per word. The map is linear in the matrix, so the coefficients stay
        attached to its graph.

        :param matrix: Complex gate matrix of shape ``(2^k, 2^k)``, with the first wire as the most
            significant bit.
        :return: Complex tensor with ``k`` axes of size 4. The entry ``[p_1, ..., p_k]`` is the
            coefficient of the word whose letter on wire ``q`` is ``"IXYZ"[p_q]``.
        :rtype: torch.Tensor
        :raises ValueError: if the matrix is not square with a power of two as its size.
        """
        n_wires = PauliMajoranaFallback._n_wires_of_matrix(matrix, "matrix")
        single_qubit_paulis = np.stack(
            [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
        )  # (4, 2, 2)
        half_paulis = torch.as_tensor(single_qubit_paulis / 2, dtype=matrix.dtype, device=matrix.device)
        coefficients = matrix.reshape((2,) * (2 * n_wires))  # (rows of the wires, columns of the wires)
        for position in range(n_wires):
            # The leading row axis and the leading column axis belong to the same wire. They are
            # traced against the Pauli matrices, and the letter axis is appended at the end.
            coefficients = torch.tensordot(coefficients, half_paulis, dims=([0, n_wires - position], [2, 1]))
        return coefficients

    @staticmethod
    def _assert_finite(matrix: torch.Tensor, gate_name: str) -> None:
        """Refuse a gate matrix with an entry that is not finite.

        :param matrix: The gate matrix.
        :param gate_name: Name of the gate, quoted in the error.
        :return: None
        :raises ValueError: if an entry is infinite or not a number.
        """
        if not bool(torch.isfinite(matrix.detach()).all()):
            raise ValueError(f"The matrix of the gate '{gate_name}' has an entry that is not finite.")

    @staticmethod
    def _graph_leaves(tensor: torch.Tensor) -> List[torch.Tensor]:
        """Leaf tensors that a tensor is computed from, read from its autograd graph.

        :param tensor: A tensor computed from other tensors.
        :return: The leaves that require a gradient. The list is empty for a tensor that is not
            attached to a graph, and for a tensor that is a leaf itself.
        :rtype: List[torch.Tensor]
        """
        leaves: List[torch.Tensor] = []
        visited = set()
        pending = [tensor.grad_fn]
        while pending:
            node = pending.pop()
            if node is None or node in visited:
                continue
            visited.add(node)
            variable = getattr(node, "variable", None)
            if variable is not None:
                leaves.append(variable)
            pending.extend(next_node for next_node, _ in node.next_functions)
        return leaves

    @staticmethod
    def _has_live_derivative(coefficient: torch.Tensor, leaves: Sequence[torch.Tensor], threshold: float) -> bool:
        """Whether the first derivative of a coefficient in one of the graph leaves is not zero.

        :param coefficient: A complex scalar attached to the graph of ``leaves``.
        :param leaves: The leaf tensors of the graph.
        :param threshold: Magnitude at or below which a derivative is read as zero.
        :return: True when the real or the imaginary part has a derivative above the threshold.
        :rtype: bool
        """
        if not leaves:
            return False
        for part in (coefficient.real, coefficient.imag):
            gradients = torch.autograd.grad(part, leaves, retain_graph=True, allow_unused=True)
            for gradient in gradients:
                if gradient is not None and gradient.numel() > 0 and float(gradient.abs().max()) > threshold:
                    return True
        return False

    @staticmethod
    def _n_wires_of_matrix(matrix: torch.Tensor, gate_name: str) -> int:
        """Number of wires a gate matrix acts on.

        :param matrix: Gate matrix of shape ``(..., 2^k, 2^k)``.
        :param gate_name: Name of the gate, quoted in the error.
        :return: The number of wires ``k``.
        :rtype: int
        :raises ValueError: if the matrix is not square with a power of two as its size.
        """
        size = int(matrix.shape[-1]) if matrix.ndim >= 2 else 0
        n_wires = size.bit_length() - 1
        if matrix.ndim < 2 or matrix.shape[-2] != size or size < 2 or 2**n_wires != size:
            raise ValueError(
                f"The matrix of the gate '{gate_name}' must be square with a power of two as its size, "
                f"got the shape {tuple(matrix.shape)}."
            )
        return n_wires

    @staticmethod
    def _parity_scope_message() -> str:
        """Explanation shared by the errors of the parity guards.

        :return: The message.
        :rtype: str
        """
        return (
            "The branch-tensor engine is restricted to the parity-even sector: a parity-odd term puts "
            "branches in both parity sectors, where two Gaussian states of opposite parities are "
            "exactly orthogonal and the overlap-normalized update is an indeterminate 0/0. The "
            "restriction depends on the frame: a conjugation of the circuit by a global Clifford (such "
            "as H on every wire, which exchanges X and Z) may bring it back into the even sector."
        )

    @staticmethod
    def _round_off(tensor: torch.Tensor) -> float:
        """Relative magnitude under which a value is read as round-off, at the precision of a tensor.

        :param tensor: The tensor that gives the precision.
        :return: The relative tolerance.
        :rtype: float
        """
        return float(torch.finfo(infer_real_dtype(tensor)).eps ** ROUND_OFF_EXPONENT)

    def __init__(self, coefficient_tol: Optional[float] = None):
        self.coefficient_tol = None if coefficient_tol is None else float(coefficient_tol)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(coefficient_tol={self.coefficient_tol})"

    def decompose(self, matrix: TensorLike, gate_wires: Sequence, wires: Sequence, gate_name: str) -> GaussianSum:
        """Decompose a gate matrix into a sum of Majorana monomials, without matchgate factor.

        The coefficients are computed in torch from ``matrix`` as it is given, so they stay attached
        to the graph of the gate parameters.

        :param matrix: The gate matrix of shape ``(2^k, 2^k)``.
        :param gate_wires: The ``k`` wires the matrix acts on, in its own wire order.
        :param wires: All the device wire labels, in qubit order.
        :param gate_name: Name of the gate, quoted in the errors and in the label of the sum.
        :return: The gate in canonical form, without matchgate factor.
        :rtype: GaussianSum
        :raises NotImplementedError: if a Pauli word of the decomposition is parity-odd.
        :raises ValueError: if the matrix has a batch axis, if its size does not match ``gate_wires``,
            if a gate wire is not a device wire, if a device wire is repeated, if the gate acts on more than
            :data:`MAX_FALLBACK_WIRES` wires, if an entry is not finite, or if every coefficient is
            dropped.
        """
        wire_list = list(wires)
        self.assert_distinct_wires(wire_list)
        gate_wire_list = list(gate_wires)
        matrix_tensor = self.as_matrix_tensor(matrix)
        if matrix_tensor.ndim > 2:
            raise ValueError(
                f"The gate '{gate_name}' has a batched matrix of shape {tuple(matrix_tensor.shape)}. The "
                f"Pauli fallback decomposes one matrix at a time; a registry row is needed for batched "
                f"parameters."
            )
        n_gate_wires = self._n_wires_of_matrix(matrix_tensor, gate_name)
        if n_gate_wires != len(gate_wire_list) or len(set(gate_wire_list)) != len(gate_wire_list):
            raise ValueError(
                f"The matrix of the gate '{gate_name}' acts on {n_gate_wires} wires, but the distinct "
                f"wires {gate_wire_list} were given."
            )
        unknown_wires = [wire for wire in gate_wire_list if wire not in wire_list]
        if unknown_wires:
            raise ValueError(
                f"The gate '{gate_name}' acts on wires {unknown_wires}, which are not in the device wires {wire_list}."
            )
        if n_gate_wires > MAX_FALLBACK_WIRES:
            raise ValueError(
                f"The gate '{gate_name}' acts on {n_gate_wires} wires. The Pauli fallback decomposes gates "
                f"on at most {MAX_FALLBACK_WIRES} wires, since the number of Pauli words grows as 4 ** wires."
            )
        self._assert_finite(matrix_tensor, gate_name)
        pauli_coefficients = self.pauli_coefficients(matrix_tensor)
        magnitudes = pauli_coefficients.detach().abs()
        threshold = self.coefficient_tol
        leaves: List[torch.Tensor] = []
        if threshold is None:
            threshold = self._round_off(matrix_tensor) * float(magnitudes.max())
            leaves = self._graph_leaves(matrix_tensor)
        coefficients: List[torch.Tensor] = []
        terms: List[GaussianTerm] = []
        for letter_indices in itertools.product(range(len(PAULI_LETTERS)), repeat=n_gate_wires):
            is_zero = float(magnitudes[letter_indices]) <= threshold
            # A coefficient that vanishes here can still have a gradient, as sin(theta / 2) at 0.
            if is_zero and not self._has_live_derivative(pauli_coefficients[letter_indices], leaves, threshold):
                continue
            letter_by_wire = {wire: PAULI_LETTERS[index] for wire, index in zip(gate_wire_list, letter_indices)}
            word = "".join(letter_by_wire.get(wire, "I") for wire in wire_list)
            self.assert_parity_even(word, gate_name)
            term, sign = self.monomial_from_pauli_word(word, wire_list)
            coefficients.append(pauli_coefficients[letter_indices] * sign)
            terms.append(term)
        if not terms:
            raise ValueError(
                f"The gate '{gate_name}' has no Pauli coefficient above the tolerance {threshold}; lower "
                f"coefficient_tol to keep its terms."
            )
        return GaussianSum(coefficients, terms, matchgate_factor=None, name=f"{gate_name}[fallback]")

    def decompose_operation(self, operation: Operator, wires: Sequence) -> GaussianSum:
        """Decompose an operation from its matrix, see :meth:`decompose`.

        :param operation: The operation to decompose. It must have a matrix.
        :param wires: All the device wire labels, in qubit order.
        :return: The gate in canonical form, without matchgate factor.
        :rtype: GaussianSum
        :raises NotImplementedError: if a Pauli word of the decomposition is parity-odd.
        :raises ValueError: see :meth:`decompose`.
        """
        return self.decompose(operation.matrix(), list(operation.wires), wires, operation.name)
