from typing import Sequence

import pennylane as qml
from pennylane.ops.functions import bind_new_parameters
from pennylane.typing import TensorLike
from pennylane.wires import Wires

from matchcake.utils import get_eigvals_on_z_basis


class BatchHamiltonian(qml.Hamiltonian):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._wires = Wires([op.wires for op in self.ops], _override=True)

    @property
    def name(self):
        return self.__class__.__name__

    def map_wires(self, wire_map: dict) -> "BatchHamiltonian":
        """Return this batch Hamiltonian on other wires, keeping its class.

        The rule of PennyLane for a linear combination returns a plain one, whose expectation value
        is one number and not one per term.

        :param wire_map: The new wire of each wire to replace.
        :type wire_map: dict
        :return: The batch Hamiltonian with its terms on the new wires.
        :rtype: BatchHamiltonian
        """
        return type(self)(self.coeffs, [operator.map_wires(wire_map) for operator in self.ops])

    def eigvals(self):
        return qml.math.stack([op.eigvals() for op in self.ops])

    def eigvals_on_z_basis(self):
        return qml.math.stack([get_eigvals_on_z_basis(op) for op in self.ops])

    def reduce(self, expectation_values):
        """
        Use the expectation values and the coefficients of the Hamiltonian to compute the energy.
        """
        return qml.math.einsum("...i,...i->...", self.coeffs, expectation_values)


@bind_new_parameters.register(BatchHamiltonian)
def _bind_new_parameters_batch_hamiltonian(op: BatchHamiltonian, params: Sequence[TensorLike]) -> BatchHamiltonian:
    """Rebuild a batch Hamiltonian with new parameters, keeping its class.

    The rule of PennyLane for a linear combination returns a plain one, whose expectation value is
    one number and not one per term.

    :param op: The batch Hamiltonian.
    :type op: BatchHamiltonian
    :param params: The new coefficients, each followed by the new parameters of its operator.
    :type params: Sequence[TensorLike]
    :return: The batch Hamiltonian with the new parameters.
    :rtype: BatchHamiltonian
    """
    new_coeffs, new_ops = [], []
    index = 0
    for term in op.ops:
        new_coeffs.append(params[index])
        index += 1
        n_term_params = len(term.data)
        new_ops.append(bind_new_parameters(term, params[index : index + n_term_params]) if n_term_params else term)
        index += n_term_params
    return type(op)(new_coeffs, new_ops)
