import itertools
from typing import Any, List, Sequence, Tuple

import numpy as np
import pennylane as qml
from pennylane.exceptions import DeviceError

from matchcake.operations import CompRxRx, CompRyRy, CompRzRz, fSWAP

from ...configs import ATOL_MATRIX_COMPARISON, RTOL_MATRIX_COMPARISON


class DenseRegisterOracle:
    r"""
    Dense reference for a circuit whose register changes: wires are inserted, traced out and reset.

    The state is a dense state vector on every qubit that ever existed, and ``register`` lists the
    qubits that are still wires, in the order of the register. A gate is applied as a dense matrix on
    the qubits of its wires. A wire is traced out by never touching its qubit again, and a wire is
    inserted by adding a fresh qubit in :math:`|0\rangle` to the state. With fSWAP routing, the fSWAP
    gates that move a wire to the end of the register, or a fresh wire back from it, are applied
    as dense gates, so the reference is the qubit circuit with these gates written out.

    :param amplitudes: Amplitudes of the initial product state, shape ``(n, 2)``.
    :type amplitudes: np.ndarray
    """

    PAULIS = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }

    @staticmethod
    def random_amplitudes(n_wires: int, is_displaced: bool, seed: int) -> np.ndarray:
        """Draw the single-qubit states of a product state.

        :param n_wires: Number of qubits.
        :type n_wires: int
        :param is_displaced: Whether the qubits are superposed. Otherwise they are basis states.
        :type is_displaced: bool
        :param seed: Seed of the generator.
        :type seed: int
        :return: Amplitudes of shape ``(n_wires, 2)``.
        :rtype: np.ndarray
        """
        rng = np.random.default_rng(seed)
        if not is_displaced:
            return np.eye(2, dtype=complex)[rng.integers(0, 2, size=n_wires)]
        amplitudes = rng.normal(size=(n_wires, 2)) + 1j * rng.normal(size=(n_wires, 2))
        return amplitudes / np.linalg.norm(amplitudes, axis=-1, keepdims=True)

    @staticmethod
    def random_gates(pairs: Sequence[Sequence[int]], seed: int, depth: int = 2) -> List[Any]:
        """Build random matchgates on pairs of neighbouring wires.

        :param pairs: Pairs of wires on which gates are applied, in order, at every layer.
        :type pairs: Sequence[Sequence[int]]
        :param seed: Seed of the random angles.
        :type seed: int
        :param depth: Number of layers.
        :type depth: int
        :return: The list of operations.
        :rtype: List[Any]
        """
        rng = np.random.default_rng(seed)
        operations: List[Any] = []
        for _ in range(depth):
            for pair in pairs:
                operations.append(CompRxRx(rng.normal(size=2), wires=list(pair)))
                operations.append(CompRyRy(rng.normal(size=2), wires=list(pair)))
                operations.append(CompRzRz(rng.normal(size=2), wires=list(pair)))
        return operations

    @staticmethod
    def neighbours(n_wires: int, barriers: Sequence[int] = ()) -> List[List[int]]:
        """Pairs of neighbouring wires that are on the same side of every barrier.

        :param n_wires: Number of wires.
        :type n_wires: int
        :param barriers: Positions of the barriers.
        :type barriers: Sequence[int]
        :return: The list of pairs ``[i, i + 1]``.
        :rtype: List[List[int]]
        """
        return [[wire, wire + 1] for wire in range(n_wires - 1) if wire + 1 not in barriers]

    @staticmethod
    def observable_of(letters: str) -> Any:
        """PennyLane observable of a Pauli word given with one letter per wire.

        :param letters: The letters of the word, not all of them ``I``.
        :type letters: str
        :return: The observable.
        :rtype: Any
        """
        factors = [getattr(qml, letter)(wire) for wire, letter in enumerate(letters) if letter != "I"]
        return factors[0] if len(factors) == 1 else qml.prod(*factors)

    @staticmethod
    def words(n_wires: int) -> List[str]:
        """Every Pauli word on a register, except the identity.

        :param n_wires: Number of wires.
        :type n_wires: int
        :return: The words, with one letter per wire.
        :rtype: List[str]
        """
        return ["".join(letters) for letters in itertools.product("IXYZ", repeat=n_wires)][1:]

    def __init__(self, amplitudes: np.ndarray):
        state = np.ones(1, dtype=complex)
        for qubit_amplitudes in amplitudes:
            state = np.kron(state, qubit_amplitudes)
        self.state = state
        self.register = list(range(len(amplitudes)))

    def apply(self, operations: Sequence[Any]) -> None:
        """Apply two-wire gates, whose wires are positions of the register.

        :param operations: The gates.
        :type operations: Sequence[Any]
        :return: None
        """
        n_qubits = int(np.log2(self.state.shape[0]))
        tensor = self.state.reshape([2] * n_qubits)
        for operation in operations:
            first_qubit, second_qubit = (self.register[wire] for wire in operation.wires)
            gate = np.asarray(qml.math.toarray(operation.matrix())).reshape(2, 2, 2, 2)
            tensor = np.tensordot(gate, tensor, axes=([2, 3], [first_qubit, second_qubit]))
            tensor = np.moveaxis(tensor, [0, 1], [first_qubit, second_qubit])
        self.state = tensor.reshape(-1)

    def insert_zero(self, position: int) -> None:
        r"""Insert a fresh qubit in :math:`|0\rangle` at a position of the register.

        :param position: Position of the new wire.
        :type position: int
        :return: None
        """
        n_qubits = int(np.log2(self.state.shape[0]))
        self.state = np.kron(self.state, np.array([1.0, 0.0], dtype=complex))
        self.register.insert(position, n_qubits)

    def trace_out(self, position: int, fswap_routing: bool) -> None:
        """Trace out the wire at a position of the register.

        :param position: Position of the wire.
        :type position: int
        :param fswap_routing: Whether the wire is first moved to the end of the register with fSWAP gates.
        :type fswap_routing: bool
        :return: None
        """
        if fswap_routing:
            self.apply([fSWAP(wires=[wire, wire + 1]) for wire in range(position, len(self.register) - 1)])
            position = len(self.register) - 1
        del self.register[position]

    def reset(self, position: int, fswap_routing: bool) -> None:
        r"""Discard the wire at a position of the register and put a fresh :math:`|0\rangle` there.

        :param position: Position of the wire.
        :type position: int
        :param fswap_routing: Whether the wire is moved to the end of the register with fSWAP gates, and
            the fresh wire moved back from it.
        :type fswap_routing: bool
        :return: None
        """
        self.trace_out(position, fswap_routing)
        if not fswap_routing:
            self.insert_zero(position)
            return
        self.insert_zero(len(self.register))
        self.apply([fSWAP(wires=[wire, wire + 1]) for wire in reversed(range(position, len(self.register) - 1))])

    def prepare(self, positions: Sequence[int], amplitudes: np.ndarray, to_front: bool) -> None:
        r"""Prepare single-qubit states on wires of the register with fSWAP routing.

        See :meth:`prepare_vector`, with the product state of the given single-qubit states.

        :param positions: Positions of the prepared wires, in increasing order.
        :type positions: Sequence[int]
        :param amplitudes: Amplitudes of the prepared qubits, shape ``(len(positions), 2)``.
        :type amplitudes: np.ndarray
        :param to_front: Whether the fresh qubits are prepared at the front of the register.
        :type to_front: bool
        :return: None
        """
        block_vector = np.ones(1, dtype=complex)
        for qubit_amplitudes in amplitudes:
            block_vector = np.kron(block_vector, qubit_amplitudes)
        self.prepare_vector(positions, block_vector, to_front)

    def prepare_vector(
        self, positions: Sequence[int], block_vector: np.ndarray, to_front: bool, n_ancillas: int = 0
    ) -> None:
        r"""Prepare a state on wires of the register with fSWAP routing.

        The wires are moved to the end of the register with fSWAP gates and discarded. Fresh qubits are
        put in the given state at the end of the register, or at its front when ``to_front`` is set,
        and moved back to the positions with fSWAP gates. A mixed state is given by a purification: its
        last ``n_ancillas`` qubits are kept in the state vector but are never wires of the register.

        :param positions: Positions of the prepared wires, in increasing order.
        :type positions: Sequence[int]
        :param block_vector: State vector of the prepared qubits followed by the ancillas, of size
            ``2 ** (len(positions) + n_ancillas)``.
        :type block_vector: np.ndarray
        :param to_front: Whether the fresh qubits are prepared at the front of the register.
        :type to_front: bool
        :param n_ancillas: Number of ancilla qubits that purify the prepared state.
        :type n_ancillas: int
        :return: None
        """
        for position in reversed(positions):
            self.trace_out(position, fswap_routing=True)
        n_prepared = len(positions)
        n_qubits = int(np.log2(self.state.shape[0]))
        self.state = np.kron(self.state, block_vector)
        first_position = 0 if to_front else len(self.register)
        self.register[first_position:first_position] = list(range(n_qubits, n_qubits + n_prepared))
        if to_front:
            for index in reversed(range(n_prepared)):
                self.apply([fSWAP(wires=[wire, wire + 1]) for wire in range(index, positions[index])])
            return
        for index in range(n_prepared):
            start = first_position + index
            self.apply([fSWAP(wires=[wire, wire + 1]) for wire in reversed(range(positions[index], start))])

    def expval(self, letters: str) -> float:
        """Expectation value of a Pauli word on the register.

        :param letters: One letter per wire of the register.
        :type letters: str
        :return: The expectation value.
        :rtype: float
        """
        n_qubits = int(np.log2(self.state.shape[0]))
        tensor = self.state.reshape([2] * n_qubits)
        for letter, qubit in zip(letters, self.register):
            tensor = np.moveaxis(np.tensordot(self.PAULIS[letter], tensor, axes=([1], [qubit])), 0, qubit)
        return float(np.vdot(self.state, tensor.reshape(-1)).real)

    def probabilities(self) -> np.ndarray:
        """Probabilities of the computational-basis states of the register.

        :return: The probabilities, shape ``(2 ** n_wires,)``, with the first wire as the most significant bit.
        :rtype: np.ndarray
        """
        n_qubits = int(np.log2(self.state.shape[0]))
        tensor = (np.abs(self.state) ** 2).reshape([2] * n_qubits)
        removed_qubits = [qubit for qubit in range(n_qubits) if qubit not in self.register]
        tensor = np.moveaxis(tensor, self.register + removed_qubits, range(n_qubits))
        return tensor.reshape(2 ** len(self.register), -1).sum(axis=-1)

    def compare(self, device: Any) -> Tuple[int, int]:
        """Compare every Pauli word of the register with a device, which may refuse some of them.

        :param device: A ``nif.qubit`` device with the same register.
        :type device: Any
        :return: The number of words with the same expectation value and the number of refused words.
        :rtype: Tuple[int, int]
        """
        assert len(device.wires) == len(self.register)
        n_exact, n_refused = 0, 0
        for word in self.words(len(self.register)):
            try:
                value = float(device.exact_expval(self.observable_of(word)))
            except DeviceError:
                n_refused += 1
                continue
            np.testing.assert_allclose(
                value, self.expval(word), atol=ATOL_MATRIX_COMPARISON, rtol=RTOL_MATRIX_COMPARISON, err_msg=word
            )
            n_exact += 1
        return n_exact, n_refused
