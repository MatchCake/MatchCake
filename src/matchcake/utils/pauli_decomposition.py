import itertools
import numbers
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from pennylane.operation import Operator
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ
from pennylane.ops.functions import bind_new_parameters
from pennylane.ops.op_math import Adjoint, ChangeOpBasis, CompositeOp, Pow, Prod, SProd, Sum, SymbolicOp
from pennylane.pauli import PauliWord

_PAULI_LETTERS = {PauliX: "X", PauliY: "Y", PauliZ: "Z"}

_ADDITIVE = (LinearCombination, Sum, SProd)
_MULTIPLICATIVE = (Prod, ChangeOpBasis, Adjoint, Pow)

# Multiple of the double-precision epsilon, times the largest coefficient, under which an imaginary
# part is taken as round-off: products of a few dozen terms through i phases stay well inside it.
_ROUND_OFF_FACTOR = 64

# PennyLane's default cutoff in Sum.simplify: when Sum.terms() falls back to simplification, it drops
# every summand whose coefficient is at or under it in magnitude.
_SIMPLIFY_CUTOFF = 1.0e-12

# Largest number of wires of an operator expanded from its matrix: the cost grows as 4 ** wires.
_MAX_MATRIX_WIRES = 6

# Product of two single-qubit Pauli letters as (letter, phase), with "I" the identity:
# X Y = i Z, Y Z = i X, Z X = i Y, and the reversed products carry -i.
_LETTER_PRODUCTS = {
    ("X", "Y"): ("Z", 1j),
    ("Y", "Z"): ("X", 1j),
    ("Z", "X"): ("Y", 1j),
    ("Y", "X"): ("Z", -1j),
    ("Z", "Y"): ("X", -1j),
    ("X", "Z"): ("Y", -1j),
}


class _WholeTerm:
    """Key of a term kept whole in a lenient expansion, compared by the identity of its operator.

    :param operator: The operator kept whole.
    """

    def __init__(self, operator: Operator):
        self.operator = operator

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _WholeTerm) and other.operator is self.operator

    def __hash__(self) -> int:
        return id(self.operator)


class PauliDecomposition:
    """Expansion of an observable into Pauli words by walking its expression tree, coefficients read live.

    The class holds no state and is never instantiated: every method is a static or a class method.
    :meth:`live_pauli_sentence` and :meth:`live_pauli_terms` are the entry points, and the functions
    of the same names in this module are aliases of the public methods.
    """

    @staticmethod
    def pauli_word_product(left: PauliWord, right: PauliWord) -> Tuple[PauliWord, complex]:
        """Product ``left @ right`` of two Pauli words, as a word and a phase in ``{1, -1, i, -i}``.

        :param left: Left factor.
        :param right: Right factor.
        :return: The product word and its phase.
        :rtype: Tuple[PauliWord, complex]
        """
        letters = dict(left)
        phase = 1 + 0j
        for wire, letter in right.items():
            if wire not in letters:
                letters[wire] = letter
            elif letters[wire] == letter:
                del letters[wire]
            else:
                letters[wire], factor = _LETTER_PRODUCTS[(letters[wire], letter)]
                phase = phase * factor
        return PauliWord(letters), phase

    @staticmethod
    def read_coefficient(value: Any) -> Any:
        """A coefficient as read from the tree, in a form every interface can multiply with every other.

        :param value: A python, numpy, pennylane.numpy or torch scalar, or a one-element array, or an
            autograd or jax tracer.
        :return: A double-precision 0-d torch tensor for torch input (differentiable), a python number
            for numpy and python input, and a tracer unchanged.
        :rtype: TensorLike
        """
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                value = value.reshape(())
            return value.to(torch.complex128 if value.is_complex() else torch.float64)
        if isinstance(value, (np.ndarray, np.generic)) and np.size(value) == 1:
            return value.item()
        if not isinstance(value, numbers.Number):
            shape = qml.math.shape(value)
            if len(shape) > 0 and int(np.prod(shape)) == 1:
                return qml.math.reshape(value, ())
        return value

    @staticmethod
    def _has_torch_parameter(operator: Operator) -> bool:
        """Whether an operator holds a torch parameter.

        :param operator: The operator.
        :return: ``True`` if one of its parameters is a torch tensor.
        :rtype: bool
        """
        return any(isinstance(parameter, torch.Tensor) for parameter in operator.data)

    @staticmethod
    def _unshared(operator: Operator) -> Operator:
        """A copy of an operator whose torch parameters share no storage with the caller's tensors.

        PennyLane's ``simplify`` accumulates repeated terms into a coefficient in place. A scalar that
        ``qml.dot`` unbound from the caller's coefficient vector is a view of it, so simplifying the
        caller's operator would write into that vector. Clones keep the gradient.

        :param operator: The operator to simplify.
        :return: The operator itself when it has no torch parameter, otherwise a copy with each one cloned.
        :rtype: Operator
        """
        if not any(isinstance(parameter, torch.Tensor) for parameter in operator.data):
            return operator
        return bind_new_parameters(
            operator,
            [parameter.clone() if isinstance(parameter, torch.Tensor) else parameter for parameter in operator.data],
        )

    @staticmethod
    def _is_constant_zero(value: Any) -> bool:
        """Whether a coefficient read by :meth:`read_coefficient` is exactly zero and carries no gradient.

        :param value: The coefficient.
        :return: ``True`` for a zero python number, or a zero torch tensor that does not require a
            gradient; ``False`` for anything else, a tracer included.
        :rtype: bool
        """
        if isinstance(value, torch.Tensor):
            return not value.requires_grad and bool(torch.all(value == 0))
        return isinstance(value, numbers.Number) and value == 0

    @staticmethod
    def _is_negligible(value: Any) -> bool:
        """Whether ``Sum.terms()`` drops a term of this coefficient when it falls back to simplification.

        :param value: The coefficient.
        :return: ``True`` if it is concrete and at or under PennyLane's cutoff in magnitude.
        :rtype: bool
        """
        if qml.math.is_abstract(value):
            return False
        return bool(np.all(np.abs(qml.math.unwrap(value)) <= _SIMPLIFY_CUTOFF))

    @staticmethod
    def _conjugate(value: Any) -> Any:
        """Complex conjugate of a coefficient, in its own interface.

        :param value: The coefficient.
        :return: Its conjugate.
        :rtype: TensorLike
        """
        if isinstance(value, numbers.Number):
            return complex(value).conjugate() if isinstance(value, complex) else value
        return qml.math.conj(value)

    @staticmethod
    def _is_plain_pauli_word(operator: Operator) -> bool:
        """Whether an operator is a Pauli, an identity, or a product of them on distinct wires.

        :param operator: The operator.
        :return: ``True`` for a plain Pauli word, which carries no coefficient of its own.
        :rtype: bool
        """
        if type(operator) in _PAULI_LETTERS or isinstance(operator, Identity):
            return True
        if not isinstance(operator, Prod):
            return False
        factors = operator.operands
        if not all(type(factor) in _PAULI_LETTERS or isinstance(factor, Identity) for factor in factors):
            return False
        wires = [wire for factor in factors for wire in factor.wires]
        return len(wires) == len(set(wires))

    @staticmethod
    def _word_operator(word: PauliWord, wires: Sequence) -> Operator:
        """Operator of a Pauli word, with the identity placed on ``wires``.

        :param word: The Pauli word.
        :param wires: Wires the identity acts on, or none.
        :return: The operator.
        :rtype: Operator
        """
        if word:
            return word.operation()
        return qml.Identity(wires=wires) if len(wires) else qml.Identity()

    @staticmethod
    def _describe(operator: Operator) -> str:
        """Printable name of an operator for an error message, falling back to its type.

        PennyLane's own ``repr`` raises on some valid trees (a composite holding an empty Hamiltonian),
        which would replace the error being reported by an unrelated one.

        :param operator: The operator.
        :return: Its ``repr``, or its class name if the ``repr`` fails.
        :rtype: str
        """
        try:
            return repr(operator)
        except Exception:
            return type(operator).__name__

    @staticmethod
    def _accumulate(sentence: Dict[Hashable, Any], key: Hashable, value: Any) -> None:
        """Add ``value`` to the coefficient of ``key``, building a new object rather than adding in place.

        :param sentence: The expansion being built, updated in place.
        :param key: The Pauli word, or a whole term.
        :param value: The coefficient to add.
        """
        sentence[key] = sentence[key] + value if key in sentence else value

    @staticmethod
    def _scaled(value: Any, phase: complex) -> Any:
        """``phase * value`` for a phase in ``{1, -1, i, -i}``, keeping a real value real when it can.

        :param value: The coefficient.
        :param phase: The phase.
        :return: The scaled coefficient, a new object.
        :rtype: TensorLike
        """
        if phase == 1:
            return value * 1
        if phase == -1:
            return -value
        return value * phase

    @staticmethod
    def _region_dependencies(
        start: Operator, region_starts: set, operands_of: Dict[int, List[Operator]]
    ) -> List[Operator]:
        """The region starts whose expansions the region beginning at ``start`` reads.

        :param start: First node of the region.
        :param region_starts: Ids of every region's first node.
        :param operands_of: Operands of every node.
        :return: The region starts it depends on.
        :rtype: List[Operator]
        """
        dependencies: List[Operator] = []
        pending = [start]
        while pending:
            node = pending.pop()
            if node is not start and id(node) in region_starts:
                dependencies.append(node)
            elif isinstance(node, _ADDITIVE):
                pending.extend(operands_of[id(node)])
            else:
                dependencies.extend(operands_of[id(node)])
        return dependencies

    @classmethod
    def has_live_terms(cls, observable: Operator) -> bool:
        """Whether an observable can be read safely as it is: a plain Pauli word, or a Hamiltonian of them.

        A plain Pauli word carries no coefficient, and ``LinearCombination.terms()`` returns its own
        coefficient array and operators as they are, so neither can be stale or mutated by the read.
        Anything else (a sum, a scalar product, a Hamiltonian whose terms carry their own factors) has to
        be walked. The answer depends on the structure alone, so it never changes for one observable
        object, which a decomposition cached per object relies on.

        :param observable: The observable.
        :return: ``True`` if the observable needs no live rebuild.
        :rtype: bool
        """
        if isinstance(observable, LinearCombination):
            return all(cls._is_plain_pauli_word(operator) for operator in observable.ops)
        return cls._is_plain_pauli_word(observable)

    @classmethod
    def live_pauli_sentence(cls, observable: Operator, from_matrix: bool = False) -> Dict[PauliWord, Any]:
        """Expand an observable into ``{Pauli word: coefficient}`` by walking its expression tree.

        Every coefficient is read live from the node that carries it. A torch coefficient is kept as a
        torch tensor, so that gradients with respect to it flow through, and raised to double precision;
        a numpy or pennylane.numpy number becomes a python number, whose integers cannot overflow; a
        one-element array becomes a scalar. Arithmetic between the interfaces is then always well defined: torch
        cannot multiply a trainable tensor by a numpy array, and drops the imaginary part of a numpy
        single-precision complex scalar. PennyLane's
        own summaries are avoided on purpose: ``pauli_rep`` is cached when an operator is built, and
        ``Sum.terms()`` and ``Prod.terms()`` read that cache, so both go stale after an in-place
        coefficient update and after ``H + H``, whose ``PauliSentence.__add__`` adds into the shared
        coefficient tensors in place. ``Sum.terms()`` can even accumulate into the caller's own
        coefficient tensor when it falls back to simplification. This function performs no in-place
        operation on any coefficient, and every coefficient it returns is a new object.

        The set of words and their order depend only on the structure of the tree, never on the values
        of the coefficients, so a decomposition can be cached per observable and refreshed with the
        live coefficients. A word whose coefficient cancels to zero is kept, and a power must have a
        plain number as its exponent.

        The walk is iterative and linear in the size of the tree: sums, Hamiltonians and scalar
        products carry a scale down to their operands instead of building an expansion at every level,
        so a ``qml.sum(H, term)`` loop over a long Hamiltonian, nested past the interpreter's recursion
        limit, is expanded in one pass. An operand shared by several nodes is expanded once.

        With ``from_matrix``, a part that cannot be read this way is expanded from its matrix instead:
        a projector, a Hermitian matrix, a Hadamard, a fractional power. Its words are those with a
        nonzero coefficient, so they depend on the values in the matrix, and the cost grows as ``4 ** k``
        with its number of wires ``k``, which is limited to 6.

        :param observable: A Pauli-decomposable observable: Pauli words and identities combined with
            sums, Hamiltonians, scalar products, products, basis changes, integer powers and adjoints,
            plus any gate with a fixed Pauli representation, such as ``SWAP``.
        :param from_matrix: When ``True``, a part without a Pauli representation is expanded from its
            matrix instead of raising.
        :return: The expansion, as an insertion-ordered dict from Pauli word to coefficient.
        :rtype: Dict[PauliWord, TensorLike]
        :raises TypeError: if part of the observable has no Pauli representation, or is a power whose
            exponent is not a real integer given as a plain number, or a negative power of anything but
            a single Pauli word. With ``from_matrix``, only if such a part has no matrix, has a batch of
            them, or acts on more than 6 wires.
        """
        return cls._expand(observable, keep_non_pauli=False, from_matrix=from_matrix)

    @classmethod
    def live_pauli_terms(
        cls,
        observable: Operator,
        keep_non_pauli: bool = False,
        keep_trainable: Optional[Callable[[Operator], bool]] = None,
        keep_whole: Optional[Callable[[Operator], bool]] = None,
    ) -> Tuple[Any, List[Operator]]:
        """``(coefficients, operators)`` of an observable, read live, with one plain Pauli word per term.

        The drop-in replacement for ``observable.terms()`` where a stale or mutating read matters; see
        :meth:`live_pauli_sentence` for why ``terms()`` is not used in general. An observable for which
        :meth:`has_live_terms` holds is returned through its own ``terms()``, terms not merged, since
        that read is already live and is much cheaper.

        Otherwise the coefficients are returned by :meth:`stacked_coefficients`, as one array of a
        single interface in double precision. An identity term acts on the wires of
        ``observable``, so that a strategy gathering probabilities over its wires still finds them.

        With ``keep_non_pauli``, an observable without a Pauli representation is reduced as
        ``Sum.terms()`` reduces it when it falls back to simplification, so that the terms are those
        PennyLane would have given, read live: each part kept whole is simplified (``P @ I`` to ``P``,
        ``H @ H`` to the identity) and taken apart into its summands, terms acting as the same operator
        are merged, and terms whose coefficient is at or under PennyLane's cutoff are dropped. Which
        terms are dropped then depends on the coefficients, as it does for ``Sum.terms()``. Dropping a
        term whose coefficient is a trainable torch tensor leaves that coefficient without a gradient,
        so a weight initialised at zero never trains. ``keep_trainable`` tells which of those terms to
        keep: the caller knows which operators it can measure, and a dropped one costs nothing.

        ``keep_whole`` tells which of the reduced parts the caller measures as they are, a projector for
        example. Any other one, such as ``Z(1) @ Projector``, a Hadamard or the adjoint of a projector,
        is expanded into Pauli words from its matrix, see ``from_matrix`` in :meth:`live_pauli_sentence`,
        and stays whole only if it has no matrix to expand it from.

        :param observable: A Pauli-decomposable observable.
        :param keep_non_pauli: When ``True``, a part of the observable without a Pauli representation
            is kept as a term of its own, reduced as described above, instead of raising.
        :param keep_trainable: Called with the operator of a term that would be dropped although its
            coefficient is trainable; the term is kept when it returns ``True``. None are kept when not given.
        :param keep_whole: Called with the operator of a part without a Pauli representation; the part
            is expanded from its matrix when it returns ``False``. All are kept whole when not given.
        :return: Index-aligned coefficients and operators.
        :rtype: Tuple[TensorLike, List[Operator]]
        :raises TypeError: if part of the observable has no Pauli representation and ``keep_non_pauli``
            is ``False``, or for any other reason listed by :meth:`live_pauli_sentence`.
        """
        if cls.has_live_terms(observable):
            if isinstance(observable, LinearCombination):
                return observable.terms()
            return [1.0], [observable]
        with qml.QueuingManager.stop_recording():
            sentence = cls._expand(observable, keep_non_pauli=keep_non_pauli)
            terms = [
                (value, key.operator if isinstance(key, _WholeTerm) else cls._word_operator(key, observable.wires))
                for key, value in sentence.items()
            ]
            if keep_non_pauli and not observable.pauli_rep:
                terms = cls._simplified_terms(terms, observable.wires, keep_trainable, keep_whole)
        if not terms:
            return [], []
        return cls.stacked_coefficients([value for value, _ in terms]), [operator for _, operator in terms]

    @classmethod
    def stacked_coefficients(cls, values: Sequence[Any]) -> Any:
        """Stack Hamiltonian coefficients into one array of a single interface, in double precision.

        A list mixing python scalars with tensors, or shapes ``()`` and ``(1,)``, is not accepted by
        PennyLane's ``Hamiltonian``, and a python scalar is rounded to single precision when PennyLane
        multiplies it into a torch result. The result is real when every imaginary part is at round-off
        level relative to the largest coefficient: a Hermitian observable built through ``i`` phases
        leaves such residues, and a complex expectation would refuse ``backward``.

        :param values: Python, numpy, pennylane.numpy or torch scalars, or one-element arrays.
        :return: The stacked coefficients, a new object.
        :rtype: TensorLike
        """
        coefficients = [cls.read_coefficient(value) for value in values]
        interface = qml.math.get_interface(*coefficients)
        if interface == "torch":
            is_complex = any(
                value.is_complex() if isinstance(value, torch.Tensor) else isinstance(value, complex)
                for value in coefficients
            )
            dtype = torch.complex128 if is_complex else torch.float64
            device = next(value.device for value in coefficients if isinstance(value, torch.Tensor))
            stacked = torch.stack(
                torch.broadcast_tensors(*[torch.as_tensor(value, dtype=dtype, device=device) for value in coefficients])
            )
            if stacked.is_complex():
                residue = torch.finfo(torch.float64).eps * _ROUND_OFF_FACTOR * torch.max(torch.abs(stacked))
                if bool(torch.all(torch.abs(stacked.imag) <= residue)):
                    stacked = stacked.real
            return stacked
        shape = np.broadcast_shapes(*[qml.math.shape(value) for value in coefficients])
        ones = np.ones(shape)
        stacked = qml.math.stack([value * ones for value in coefficients], like=interface)
        if np.iscomplexobj(qml.math.unwrap(stacked)):
            magnitudes = qml.math.unwrap(qml.math.abs(stacked))
            residue = np.finfo(np.float64).eps * _ROUND_OFF_FACTOR * np.max(magnitudes)
            if np.all(np.abs(qml.math.unwrap(qml.math.imag(stacked))) <= residue):
                stacked = qml.math.real(stacked)
        return stacked

    @classmethod
    def _simplified_terms(
        cls,
        terms: List[Tuple[Any, Operator]],
        wires: Sequence,
        keep_trainable: Optional[Callable[[Operator], bool]] = None,
        keep_whole: Optional[Callable[[Operator], bool]] = None,
    ) -> List[Tuple[Any, Operator]]:
        """Terms reduced as ``Sum.terms()`` reduces them when it falls back to simplification.

        :param terms: ``(coefficient, operator)`` terms of a live expansion: Pauli words, and parts kept
            whole.
        :param wires: Wires of the observable, which an identity word acts on.
        :param keep_trainable: Tells whether to keep a term of negligible but trainable coefficient,
            given its operator. None are kept when not given.
        :param keep_whole: Tells whether a part without a Pauli representation stays whole, given its
            operator. Otherwise it is expanded from its matrix, when it has one. All stay whole when not given.
        :return: The terms with each part kept whole simplified and taken apart by :meth:`_simplified_parts`,
            terms acting as the same operator merged in order of first appearance, and the terms whose
            coefficient is negligible dropped.
        :rtype: List[Tuple[TensorLike, Operator]]
        """
        merged: Dict[int, List] = {}
        for coefficient, operator in terms:
            parts = [(1.0, operator)] if cls._is_plain_pauli_word(operator) else cls._simplified_parts(operator, wires)
            if keep_whole is not None:
                parts = [
                    expanded
                    for factor, part in parts
                    for expanded in cls._expanded_from_matrix(factor, part, wires, keep_whole)
                ]
            for factor, part in parts:
                value = coefficient * factor
                if part.hash in merged:
                    merged[part.hash][0] = merged[part.hash][0] + value
                else:
                    merged[part.hash] = [value, part]
        return [
            (value, part)
            for value, part in merged.values()
            if not cls._is_negligible(value)
            or (
                keep_trainable is not None
                and isinstance(value, torch.Tensor)
                and value.requires_grad
                and keep_trainable(part)
            )
        ]

    @classmethod
    def _expanded_from_matrix(
        cls, factor: Any, part: Operator, wires: Sequence, keep_whole: Callable[[Operator], bool]
    ) -> List[Tuple[Any, Operator]]:
        """``(coefficient, operator)`` Pauli words of a part the caller does not measure whole, from its matrix.

        :param factor: The coefficient of the part.
        :param part: A plain Pauli word, or a part without a Pauli representation.
        :param wires: Wires of the observable, which an identity word acts on.
        :param keep_whole: Tells whether a part without a Pauli representation stays whole.
        :return: The part itself when it is a plain Pauli word, when ``keep_whole`` holds for it, or when
            it has no matrix to expand it from; its Pauli words otherwise.
        :rtype: List[Tuple[TensorLike, Operator]]
        """
        if cls._is_plain_pauli_word(part) or keep_whole(part):
            return [(factor, part)]
        try:
            sentence = cls._expand(part, keep_non_pauli=False, from_matrix=True)
        except TypeError:
            return [(factor, part)]
        return [(factor * value, cls._word_operator(word, wires)) for word, value in sentence.items()]

    @classmethod
    def _simplified_parts(cls, operator: Operator, wires: Sequence) -> List[Tuple[Any, Operator]]:
        """``(coefficient, operator)`` parts of a term kept whole, simplified as ``Sum.terms()`` simplifies it.

        A summand with a Pauli representation, such as ``SX``, ``Adjoint(S)`` or ``Y0 @ Y0``, is replaced
        by its Pauli words, built as the words of the rest of the expansion, so that the two merge: the
        identity acts on the observable's wires, not on those ``simplify`` gave it. Kept as it is, a gate
        would be measured on its own: a strategy refuses it, or takes the real part of a non-Hermitian
        term whose imaginary part cancels against the words of the same gate read elsewhere in the tree.

        Simplifying adds repeated terms into a copy of their coefficient in place, which torch refuses for
        a trainable coefficient, copied as a leaf, and torch and numpy refuse for a complex value added
        into a real one. ``Prod.terms()`` is no way around it: it writes into a copy that shares storage
        with coefficients other products still read, which gives wrong values. The term is then
        multiplied out by :meth:`_distributed` instead, and only products of its leaves, which hold no
        coefficient to add into, are simplified. A term with a torch parameter always takes that path:
        ``simplify`` copies each coefficient as a new leaf even when nothing repeats, which cuts the
        gradient without raising, and its copies of a tensor shared by repeated operands, as in
        ``(x + x) ** 2``, share storage, so adding into one changes the others and the value.

        :param operator: The term kept whole.
        :param wires: Wires of the observable, which an identity word acts on.
        :return: Its parts, in order.
        :rtype: List[Tuple[TensorLike, Operator]]
        :raises RuntimeError: if simplifying fails, and simplifying a product of the term's leaves fails too.
        :raises TypeError: likewise.
        """
        summands = None
        if not cls._has_torch_parameter(operator):
            try:
                summands = cls._summands(cls._unshared(operator).simplify())
            except (RuntimeError, TypeError, qml.operation.TermsUndefinedError):
                # PennyLane asks a lone projector or Hadamard left in a Hamiltonian for its terms.
                summands = None
        if summands is None:
            summands = [
                (value * factor, summand)
                for value, factors in cls._distributed(cls._unshared(operator))
                for factor, summand in cls._summands(qml.prod(*factors).simplify())
            ]
        parts = []
        for factor, summand in summands:
            if summand.pauli_rep is None:
                parts.append((factor, summand))
            else:
                parts.extend(
                    (factor * cls.read_coefficient(value), cls._word_operator(word, wires))
                    for word, value in summand.pauli_rep.items()
                )
        return parts

    @classmethod
    def _distributed(cls, operator: Operator) -> List[Tuple[Any, List[Operator]]]:
        """``(coefficient, factors)`` products of leaves that sum to an operator, multiplied out without ``simplify``.

        Sums, Hamiltonians, scalar products, products and basis changes are multiplied out. An adjoint is
        moved onto the factors of each product, in reverse order, with the coefficient conjugated. A power
        to a positive integer is a product of copies of its base. Any other node is a leaf. Each
        coefficient is a new object, so the caller's are neither written into nor cut from the gradient.

        A term whose coefficient is a constant zero is dropped before it is multiplied, as ``simplify``
        drops it: a Hamiltonian padded with zero-weighted terms would otherwise multiply out into every
        product of them. A trainable zero is kept for its gradient.

        :param operator: The operator.
        :return: Its products, each with at least one factor, in order.
        :rtype: List[Tuple[TensorLike, List[Operator]]]
        """
        if isinstance(operator, LinearCombination):
            weighted = [
                (cls.read_coefficient(coefficient), term) for coefficient, term in zip(operator.coeffs, operator.ops)
            ]
            return [
                (coefficient * value, factors)
                for coefficient, term in weighted
                if not cls._is_constant_zero(coefficient)
                for value, factors in cls._distributed(term)
            ]
        if isinstance(operator, Sum):
            return [product for operand in operator.operands for product in cls._distributed(operand)]
        if isinstance(operator, SProd):
            scalar = cls.read_coefficient(operator.scalar)
            if cls._is_constant_zero(scalar):
                return []
            return [(scalar * value, factors) for value, factors in cls._distributed(operator.base)]
        if isinstance(operator, Adjoint):
            return [
                (cls._conjugate(value), [qml.adjoint(factor) for factor in reversed(factors)])
                for value, factors in cls._distributed(operator.base)
            ]
        if isinstance(operator, (Prod, ChangeOpBasis)):
            operands = [cls._distributed(operand) for operand in operator.operands]
        elif (
            isinstance(operator, Pow)
            and isinstance(operator.z, numbers.Real)
            and float(operator.z).is_integer()
            and float(operator.z) > 0
        ):
            operands = [cls._distributed(operator.base)] * int(float(operator.z))
        else:
            return [(1.0, [operator])]
        products: List[Tuple[Any, List[Operator]]] = [(1.0, [])]
        for operand in operands:
            products = [
                (value * other_value, factors + other_factors)
                for value, factors in products
                for other_value, other_factors in operand
            ]
        return products

    @classmethod
    def _summands(cls, operator: Operator) -> List[Tuple[Any, Operator]]:
        """``(coefficient, operator)`` summands of a simplified operator, sums and scalar products taken apart.

        PennyLane's ``simplify`` is not idempotent: a product of Hamiltonians can come back as a product
        of one-term Hamiltonians, such as ``(2 Z) @ (2 Z)``, which a strategy would read as a Pauli word
        with coefficient one. Such a product is expanded here into the products of its factors' summands,
        and each of those is simplified on its own. Simplifying the whole operator a second time would
        instead accumulate in place into the torch coefficients that the first pass copied, which raises.
        A product of products is expanded the same way: ``(X2 @ X3) @ Y2 @ Y3``, whose phase ``-1`` a
        strategy would drop, and ``(H0 @ Z1) @ (Z1 @ H0)``, which a second pass reduces to the identity.
        A product of leaves other than a plain Pauli word is simplified again, which holds no coefficient
        to accumulate into: ``CZ @ Y0 @ Y1 @ Y0 @ Y1 @ CZ`` settles to ``CZ @ CZ``, then to the identity.
        A product that simplifies back to itself or to a product it came from, such as
        ``Hermitian @ Hermitian @ X``, is a summand as it is.

        :param operator: The operator, as returned by its ``simplify``.
        :return: Its summands, in order, with coefficients read by :meth:`read_coefficient`.
        :rtype: List[Tuple[TensorLike, Operator]]
        """
        summands = []
        # Each pending node carries the hashes of the products simplified on its way down.
        pending: List[Tuple[Any, Operator, frozenset]] = [(1.0, operator, frozenset())]
        while pending:
            factor, node, expanded = pending.pop()
            if isinstance(node, SProd):
                pending.append((factor * cls.read_coefficient(node.scalar), node.base, expanded))
            elif isinstance(node, Sum):
                pending.extend((factor, operand, expanded) for operand in reversed(node.operands))
            elif isinstance(node, Prod) and node.hash not in expanded and not cls._is_plain_pauli_word(node):
                combinations = list(itertools.product(*[cls._summands(operand) for operand in node.operands]))
                for combination in reversed(combinations):
                    scale = factor
                    for value, _ in combination:
                        scale = scale * value
                    pending.append(
                        (scale, qml.prod(*[part for _, part in combination]).simplify(), expanded | {node.hash})
                    )
            else:
                summands.append((factor, node))
        return summands

    @classmethod
    def _power_exponent(cls, operator: Pow) -> int:
        """Integer exponent of a power node.

        A tensor exponent is refused because it can change in place, and with it the set of words,
        which would leave a decomposition cached for the observable out of step with its coefficients.

        :param operator: The power node.
        :return: Its exponent.
        :rtype: int
        :raises TypeError: if the exponent is not a real integer given as a plain number.
        """
        if not isinstance(operator.z, numbers.Number):
            raise TypeError(f"expected a power with a plain number as exponent, got {cls._describe(operator)}.")
        exponent = complex(operator.z)  # type: ignore[call-overload]
        if exponent.imag != 0.0 or not float(exponent.real).is_integer():
            raise TypeError(f"expected integer powers of Pauli observables, got {cls._describe(operator)}.")
        return int(exponent.real)

    @classmethod
    def _operands(cls, operator: Operator) -> List[Operator]:
        """Operands a node's expansion is built from, in the order they multiply or add.

        A zero power has none: it is the identity whatever its base, which is not even read.

        :param operator: A node of the expression tree.
        :return: Its operands.
        :rtype: List[Operator]
        """
        if isinstance(operator, LinearCombination):
            return list(operator.ops)
        if isinstance(operator, (Sum, Prod, ChangeOpBasis)):
            return list(operator.operands)
        if isinstance(operator, (SProd, Adjoint)):
            return [operator.base]
        if isinstance(operator, Pow):
            return [] if cls._power_exponent(operator) == 0 else [operator.base]
        return []

    @classmethod
    def _operands_or_whole(cls, operator: Operator, keep_non_pauli: bool) -> List[Operator]:
        """Operands of a node, or none when a node that cannot be expanded is to be kept whole.

        :param operator: The node.
        :param keep_non_pauli: Whether a node that cannot be expanded is kept whole.
        :return: Its operands.
        :rtype: List[Operator]
        :raises TypeError: if the node is an invalid power and ``keep_non_pauli`` is ``False``.
        """
        try:
            return cls._operands(operator)
        except TypeError:
            if not keep_non_pauli:
                raise
            return []

    @classmethod
    def _sentence_product(cls, left: Dict[PauliWord, Any], right: Dict[PauliWord, Any]) -> Dict[PauliWord, Any]:
        """Product of two Pauli sums, merged by word.

        :param left: Left factor.
        :param right: Right factor.
        :return: The product.
        :rtype: Dict[PauliWord, TensorLike]
        """
        product: Dict[PauliWord, Any] = {}
        for left_word, left_value in left.items():
            for right_word, right_value in right.items():
                word, phase = cls.pauli_word_product(left_word, right_word)
                cls._accumulate(product, word, cls._scaled(left_value * right_value, phase))
        return product

    @classmethod
    def _leaf_sentence(cls, operator: Operator) -> Dict[PauliWord, Any]:
        """Expansion of a leaf: a Pauli, the identity, or a gate with a fixed Pauli representation.

        :param operator: The leaf.
        :return: The expansion.
        :rtype: Dict[PauliWord, TensorLike]
        :raises TypeError: if the leaf has no Pauli representation.
        """
        if isinstance(operator, Identity):
            return {PauliWord({}): 1.0}
        if type(operator) in _PAULI_LETTERS:
            return {PauliWord({operator.wires[0]: _PAULI_LETTERS[type(operator)]}): 1.0}
        if isinstance(operator, (CompositeOp, SymbolicOp)) or operator.pauli_rep is None:
            raise TypeError(
                f"expected a sum of Pauli words, got {cls._describe(operator)}, which has no Pauli representation "
                f"that can be read live."
            )
        return {word: cls.read_coefficient(value) for word, value in operator.pauli_rep.items()}

    @classmethod
    def _matrix_sentence(cls, operator: Operator) -> Dict[PauliWord, Any]:
        """Expansion of an operator from its matrix, keeping the words with a nonzero coefficient.

        A trainable matrix keeps all of its ``4 ** k`` words, with coefficients ``tr(P M) / 2 ** k``: a
        coefficient that is zero still has a gradient with respect to the entries of the matrix.

        :param operator: An operator with a matrix on a few wires, such as a projector or a Hadamard.
        :return: The expansion, differentiable with respect to a trainable matrix.
        :rtype: Dict[PauliWord, TensorLike]
        :raises TypeError: if the operator has no matrix, has a batch of them, or acts on no wire or on
            more than ``_MAX_MATRIX_WIRES`` wires.
        """
        n_wires = len(operator.wires)
        if not operator.has_matrix or operator.batch_size is not None or not 0 < n_wires <= _MAX_MATRIX_WIRES:
            raise TypeError(
                f"expected a sum of Pauli words, got {cls._describe(operator)}, which has no Pauli representation "
                f"and no single matrix on at most {_MAX_MATRIX_WIRES} wires to expand it from."
            )
        matrix = operator.matrix()
        if not qml.math.requires_grad(matrix):
            sentence = qml.pauli_decompose(matrix, wire_order=operator.wires, pauli=True, check_hermitian=False)
            return {word: cls.read_coefficient(value) for word, value in sentence.items()}
        matrix = qml.math.cast(matrix, "complex128")
        expansion = {}
        for letters in itertools.product("IXYZ", repeat=n_wires):
            word = PauliWord({wire: letter for wire, letter in zip(operator.wires, letters) if letter != "I"})
            # tr(P M) is the sum of the entries of P^T times those of M.
            transposed = qml.math.convert_like(word.to_mat(wire_order=operator.wires).T, matrix)
            expansion[word] = cls.read_coefficient(qml.math.sum(transposed * matrix) / 2**n_wires)
        return expansion

    @classmethod
    def _multiplicative_sentence(
        cls, operator: Operator, operand_sentences: List[Dict[PauliWord, Any]]
    ) -> Dict[PauliWord, Any]:
        """Expansion of a product, basis change, adjoint, power or leaf, from its operands' expansions.

        :param operator: The node.
        :param operand_sentences: Expansions of :meth:`_operands` of the node, in the same order.
        :return: The expansion.
        :rtype: Dict[PauliWord, TensorLike]
        :raises TypeError: if the node has no Pauli representation, or is a negative power of anything
            but a single Pauli word.
        """
        if isinstance(operator, (Prod, ChangeOpBasis)):
            sentence = {PauliWord({}): 1.0}
            for operand in operand_sentences:
                sentence = cls._sentence_product(sentence, operand)
            return sentence
        if isinstance(operator, Adjoint):
            # Pauli words are Hermitian, so only the coefficients are conjugated.
            return {word: cls._conjugate(value) for word, value in operand_sentences[0].items()}
        if isinstance(operator, Pow):
            exponent = cls._power_exponent(operator)
            if exponent == 0:
                return {PauliWord({}): 1.0}
            base = operand_sentences[0]
            if exponent < 0:
                if len(base) != 1:
                    raise TypeError(
                        f"can only invert a single Pauli word, got {cls._describe(operator)}, "
                        f"whose base has {len(base)} terms."
                    )
                ((word, value),) = base.items()
                # A Pauli word is its own inverse.
                base = {word: 1 / value}
            sentence = {PauliWord({}): 1.0}
            for _ in range(abs(exponent)):
                sentence = cls._sentence_product(sentence, base)
            return sentence
        return cls._leaf_sentence(operator)

    @classmethod
    def _expand(cls, observable: Operator, keep_non_pauli: bool, from_matrix: bool = False) -> Dict[Hashable, Any]:
        """Expansion of an observable, with the parts that have no Pauli representation kept whole or refused.

        The tree is cut into regions. A region starts at the observable, at a node shared by several
        parents, or at an operand of a product, basis change, adjoint or power, and runs down through
        sums, Hamiltonians and scalar products. Each region is expanded once, in an order where every
        region it depends on is already done, by carrying the product of the scales met on the way down
        to each node where it stops.

        :param observable: The observable.
        :param keep_non_pauli: Whether to keep a part without a Pauli representation whole.
        :param from_matrix: Whether to expand such a part from its matrix instead, see :meth:`_matrix_sentence`.
        :return: The expansion, keyed by Pauli word, or by :class:`_WholeTerm` for a part kept whole.
        :rtype: Dict[Hashable, TensorLike]
        :raises TypeError: as listed by :meth:`live_pauli_sentence`, unless ``keep_non_pauli`` covers it.
        """
        lenient = keep_non_pauli or from_matrix
        operands_of: Dict[int, List[Operator]] = {id(observable): cls._operands_or_whole(observable, lenient)}
        parent_counts: Dict[int, int] = {id(observable): 0}
        nodes: List[Operator] = [observable]
        stack = [observable]
        while stack:
            node = stack.pop()
            for operand in operands_of[id(node)]:
                if id(operand) in parent_counts:
                    parent_counts[id(operand)] += 1
                    continue
                parent_counts[id(operand)] = 1
                operands_of[id(operand)] = cls._operands_or_whole(operand, lenient)
                nodes.append(operand)
                stack.append(operand)

        region_starts = {id(observable)} | {node_id for node_id, count in parent_counts.items() if count > 1}
        for node in nodes:
            if isinstance(node, _MULTIPLICATIVE):
                region_starts.update(id(operand) for operand in operands_of[id(node)])

        ordered: List[Operator] = []
        started: set = set()
        order_stack: List[Tuple[Operator, bool]] = [(observable, False)]
        while order_stack:
            start, dependencies_done = order_stack.pop()
            if dependencies_done:
                ordered.append(start)
                continue
            if id(start) in started:
                continue
            started.add(id(start))
            order_stack.append((start, True))
            order_stack.extend(
                (dependency, False)
                for dependency in cls._region_dependencies(start, region_starts, operands_of)
                if id(dependency) not in started
            )

        expansions: Dict[int, Dict[Hashable, Any]] = {}
        for start in ordered:
            expansions[id(start)] = cls._region_expansion(
                start, region_starts, operands_of, expansions, keep_non_pauli, from_matrix
            )
        return expansions[id(observable)]

    @classmethod
    def _region_expansion(
        cls,
        start: Operator,
        region_starts: set,
        operands_of: Dict[int, List[Operator]],
        expansions: Dict[int, Dict[Hashable, Any]],
        keep_non_pauli: bool,
        from_matrix: bool = False,
    ) -> Dict[Hashable, Any]:
        """Expansion of the region beginning at ``start``, from the expansions of the regions it reads.

        :param start: First node of the region.
        :param region_starts: Ids of every region's first node.
        :param operands_of: Operands of every node.
        :param expansions: Expansions of the regions already done.
        :param keep_non_pauli: Whether a node that cannot be expanded is kept whole.
        :param from_matrix: Whether a node that cannot be expanded is expanded from its matrix.
        :return: The expansion.
        :rtype: Dict[Hashable, TensorLike]
        """
        expansion: Dict[Hashable, Any] = {}
        pending: List[Tuple[Operator, Any]] = [(start, 1)]
        while pending:
            node, scale = pending.pop()
            if node is not start and id(node) in region_starts:
                terms = expansions[id(node)]
            elif isinstance(node, LinearCombination):
                weighted = list(zip(node.coeffs, operands_of[id(node)]))
                pending.extend(
                    (operand, scale * cls.read_coefficient(coefficient)) for coefficient, operand in reversed(weighted)
                )
                continue
            elif isinstance(node, Sum):
                pending.extend((operand, scale) for operand in reversed(operands_of[id(node)]))
                continue
            elif isinstance(node, SProd):
                pending.append((operands_of[id(node)][0], scale * cls.read_coefficient(node.scalar)))
                continue
            else:
                terms = cls._node_expansion(node, operands_of, expansions, keep_non_pauli, from_matrix)
            for key, value in terms.items():
                cls._accumulate(expansion, key, scale * value)
        return expansion

    @classmethod
    def _node_expansion(
        cls,
        operator: Operator,
        operands_of: Dict[int, List[Operator]],
        expansions: Dict[int, Dict[Hashable, Any]],
        keep_non_pauli: bool,
        from_matrix: bool = False,
    ) -> Dict[Hashable, Any]:
        """Expansion of a product, basis change, adjoint, power or leaf, or the node kept whole.

        :param operator: The node.
        :param operands_of: Operands of every node.
        :param expansions: Expansions of the regions already done, which include its operands.
        :param keep_non_pauli: Whether a node that cannot be expanded is kept whole.
        :param from_matrix: Whether a node that cannot be expanded is expanded from its matrix, which
            takes precedence over keeping it whole.
        :return: The expansion.
        :rtype: Dict[Hashable, TensorLike]
        :raises TypeError: if the node cannot be expanded and ``keep_non_pauli`` is ``False``, or if
            ``from_matrix`` is ``True`` and it has no matrix to expand it from.
        """
        operand_expansions = [expansions[id(operand)] for operand in operands_of[id(operator)]]
        whole: Dict[Hashable, Any] = {_WholeTerm(operator): 1.0}
        if any(isinstance(key, _WholeTerm) for operand in operand_expansions for key in operand):
            # An operand kept whole cannot be multiplied through, so neither can this node.
            return whole
        try:
            return cls._multiplicative_sentence(operator, operand_expansions)
        except TypeError:
            if from_matrix:
                return cls._matrix_sentence(operator)
            if not keep_non_pauli:
                raise
            return whole


pauli_word_product = PauliDecomposition.pauli_word_product
has_live_terms = PauliDecomposition.has_live_terms
live_pauli_sentence = PauliDecomposition.live_pauli_sentence
live_pauli_terms = PauliDecomposition.live_pauli_terms
stacked_coefficients = PauliDecomposition.stacked_coefficients
read_coefficient = PauliDecomposition.read_coefficient
