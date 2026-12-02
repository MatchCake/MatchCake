import numpy as np
import pennylane as qml

from matchcake.observables import BatchHamiltonian


class TestBatchHamiltonian:
    def test_eigvals(self):
        ops = [qml.PauliZ(0), qml.PauliZ(1)]
        coeffs = [1.0, 1.0]
        h = BatchHamiltonian(coeffs, ops)
        eigvals = h.eigvals()
        assert eigvals.shape[0] == 2

    def test_reduce(self):
        ops = [qml.PauliZ(0), qml.PauliZ(1)]
        coeffs = np.array([0.5, 0.5])
        h = BatchHamiltonian(coeffs, ops)
        expectation_values = np.array([1.0, -1.0])
        result = h.reduce(expectation_values)
        np.testing.assert_allclose(result, 0.0, atol=1e-8)

    def test_name(self):
        ops = [qml.PauliZ(0)]
        h = BatchHamiltonian([1.0], ops)
        assert h.name == "BatchHamiltonian"

    def test_bind_new_parameters_keeps_the_class(self):
        hamiltonian = BatchHamiltonian([0.5, 0.25], [qml.PauliZ(0), qml.Hermitian(np.eye(2), wires=1)])
        new_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])

        bound = qml.ops.functions.bind_new_parameters(hamiltonian, [2.0, 3.0, new_matrix])

        assert type(bound) is BatchHamiltonian
        assert bound.wires == hamiltonian.wires
        np.testing.assert_array_equal(bound.coeffs, [2.0, 3.0])
        np.testing.assert_array_equal(bound.ops[1].data[0], new_matrix)
        assert bound.ops[0] is hamiltonian.ops[0]
        np.testing.assert_array_equal(hamiltonian.coeffs, [0.5, 0.25])

    def test_map_wires_keeps_the_class_and_one_group_of_wires_per_term(self):
        hamiltonian = BatchHamiltonian([0.3, 0.7], [qml.Z("a"), qml.Z("b") @ qml.Z("c")])
        mapped = hamiltonian.map_wires({"a": 0, "b": 1, "c": 2})
        assert isinstance(mapped, BatchHamiltonian)
        assert [operator.wires.tolist() for operator in mapped.ops] == [[0], [1, 2]]
        assert list(mapped.coeffs) == [0.3, 0.7]
        assert [operator.wires.tolist() for operator in hamiltonian.ops] == [["a"], ["b", "c"]]
