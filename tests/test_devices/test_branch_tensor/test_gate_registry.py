import numpy as np
import pennylane as qml
import pytest
import torch

from matchcake.devices.branch_tensor.gate_registry import CZ_ROUTES, PAULI_WORD_BY_OP_NAME, GateRegistry
from matchcake.devices.branch_tensor.gaussian_sum import GaussianSum
from matchcake.devices.branch_tensor.monomial_term import MonomialTerm
from matchcake.devices.branch_tensor.projector_term import ProjectorTerm

from ...configs import ATOL_MATRIX_COMPARISON, GRADCHECK_ATOL, GRADCHECK_EPS
from .majorana_operator_oracle import MajoranaOperatorOracle

N_WIRES = 4
WIRES = list(range(N_WIRES))
DISTANCES = (1, 2, 3)
ANGLE = 0.6113

# One operation per row and per orientation of the wires, as a function of the wire distance.
ROW_OPERATIONS = {
    "IsingXX": lambda distance: qml.IsingXX(ANGLE, wires=[0, distance]),
    "IsingYY": lambda distance: qml.IsingYY(ANGLE, wires=[0, distance]),
    "IsingZZ": lambda distance: qml.IsingZZ(ANGLE, wires=[0, distance]),
    "IsingXX reversed": lambda distance: qml.IsingXX(ANGLE, wires=[distance, 0]),
    "PauliRot XY": lambda distance: qml.PauliRot(ANGLE, "XY", wires=[0, distance]),
    "PauliRot YX": lambda distance: qml.PauliRot(ANGLE, "YX", wires=[0, distance]),
    "PauliRot XY reversed": lambda distance: qml.PauliRot(ANGLE, "XY", wires=[distance, 0]),
    "PauliRot ZZ": lambda distance: qml.PauliRot(ANGLE, "ZZ", wires=[3 - distance, 3]),
    "PauliRot Z": lambda distance: qml.PauliRot(ANGLE, "Z", wires=[distance]),
    "PauliRot II": lambda distance: qml.PauliRot(ANGLE, "II", wires=[0, distance]),
    "PauliRot XZY": lambda distance: qml.PauliRot(ANGLE, "XZY", wires=[0, (distance + 1) // 2, min(distance + 1, 3)]),
    "RZ": lambda distance: qml.RZ(ANGLE, wires=distance),
    "CZ": lambda distance: qml.CZ(wires=[0, distance]),
    "CZ reversed": lambda distance: qml.CZ(wires=[3, 3 - distance]),
    "SWAP": lambda distance: qml.SWAP(wires=[0, distance]),
    "SWAP reversed": lambda distance: qml.SWAP(wires=[3, 3 - distance]),
}

# Parametrized rows, as a function of the angle and of the wire distance.
PARAMETRIZED_ROWS = {
    "IsingXX": lambda angle, distance: qml.IsingXX(angle, wires=[0, distance]),
    "IsingYY": lambda angle, distance: qml.IsingYY(angle, wires=[0, distance]),
    "IsingZZ": lambda angle, distance: qml.IsingZZ(angle, wires=[0, distance]),
    "PauliRot": lambda angle, distance: qml.PauliRot(angle, "XY", wires=[0, distance]),
    "RZ": lambda angle, distance: qml.RZ(angle, wires=distance),
}


class TestGateRegistry:
    @staticmethod
    def lookup(operation, cz_route: str = "projector", wires=None) -> GaussianSum:
        """Look an operation up and fail when the registry has no row for it."""
        gaussian_sum = GateRegistry(cz_route=cz_route).lookup(operation, WIRES if wires is None else wires)
        assert gaussian_sum is not None, operation.name
        return gaussian_sum

    @staticmethod
    def assert_reproduces(gaussian_sum: GaussianSum, dense: np.ndarray, batch_index=None) -> None:
        r"""Compare a row with the dense matrix of its gate, matchgate factor included.

        With ``U`` the dense gate and ``T`` the dense sum of the terms, the matchgate factor must be
        the transition matrix of ``G = U T^{-1}``: ``G`` must be unitary and satisfy
        ``G c_mu G^dagger = sum_nu Q_{mu nu} c_nu``.
        """
        oracle = MajoranaOperatorOracle(N_WIRES)
        term_sum = oracle.gaussian_sum_matrix(gaussian_sum, batch_index)
        factor = gaussian_sum.matchgate_factor
        if factor is None:
            np.testing.assert_allclose(term_sum, dense, atol=ATOL_MATRIX_COMPARISON)
            return
        if factor.ndim == 3:
            factor = factor[batch_index]
        matchgate = dense @ np.linalg.inv(term_sum)
        np.testing.assert_allclose(matchgate @ matchgate.conj().T, np.eye(2**N_WIRES), atol=ATOL_MATRIX_COMPARISON)
        rotated = oracle.transition_matrix_action(factor)
        for mode in range(2 * N_WIRES):
            np.testing.assert_allclose(
                matchgate @ oracle.majoranas[mode] @ matchgate.conj().T, rotated[mode], atol=ATOL_MATRIX_COMPARISON
            )

    @pytest.mark.parametrize("cz_route", CZ_ROUTES)
    @pytest.mark.parametrize("distance", DISTANCES)
    @pytest.mark.parametrize("row", ROW_OPERATIONS)
    def test_every_row_reproduces_the_dense_matrix_of_its_gate(self, row: str, distance: int, cz_route: str) -> None:
        operation = ROW_OPERATIONS[row](distance)
        gaussian_sum = self.lookup(operation, cz_route)
        assert gaussian_sum.is_parity_even
        self.assert_reproduces(gaussian_sum, np.asarray(qml.matrix(operation, wire_order=WIRES)))

    @pytest.mark.parametrize("distance", DISTANCES)
    def test_the_peeled_form_of_cz_is_equal_to_the_gate_with_its_global_phase(self, distance: int) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        operation = qml.CZ(wires=[0, distance])
        gaussian_sum = self.lookup(operation, "peeled")
        matchgate = oracle.planar_rotation_gate(0, 1, -np.pi / 2) @ oracle.planar_rotation_gate(
            2 * distance, 2 * distance + 1, -np.pi / 2
        )
        np.testing.assert_allclose(
            matchgate @ oracle.gaussian_sum_matrix(gaussian_sum),
            np.asarray(qml.matrix(operation, wire_order=WIRES)),
            atol=ATOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("cz_route", CZ_ROUTES)
    def test_the_adjacent_swap_is_the_fermionic_swap_times_cz(self, cz_route: str) -> None:
        swap_sum = self.lookup(qml.SWAP(wires=[1, 2]), cz_route)
        cz_sum = self.lookup(qml.CZ(wires=[1, 2]), cz_route)
        assert repr(swap_sum.terms) == repr(cz_sum.terms)
        assert swap_sum.name == "SWAP(1,2)[fSWAP.CZ]"
        for swap_coefficient, cz_coefficient in zip(swap_sum.coefficients, cz_sum.coefficients):
            torch.testing.assert_close(swap_coefficient, cz_coefficient)
        fermionic_swap = np.asarray(qml.matrix(qml.SWAP(wires=[1, 2]) @ qml.CZ(wires=[1, 2]), wire_order=WIRES))
        oracle = MajoranaOperatorOracle(N_WIRES)
        cz_matchgate = np.eye(2**N_WIRES)
        if cz_route == "peeled":
            cz_matchgate = oracle.planar_rotation_gate(2, 3, -np.pi / 2) @ oracle.planar_rotation_gate(4, 5, -np.pi / 2)
        matchgate = fermionic_swap @ cz_matchgate
        rotated = oracle.transition_matrix_action(swap_sum.matchgate_factor)
        for mode in range(2 * N_WIRES):
            np.testing.assert_allclose(
                matchgate @ oracle.majoranas[mode] @ matchgate.conj().T, rotated[mode], atol=ATOL_MATRIX_COMPARISON
            )

    def test_the_rows_are_the_supported_operation_names(self) -> None:
        assert GateRegistry.supported_op_names() == frozenset(
            {"CZ", "SWAP", "PauliRot", "IsingXX", "IsingYY", "IsingZZ", "RZ"}
        )
        assert set(PAULI_WORD_BY_OP_NAME) < GateRegistry.supported_op_names()

    @pytest.mark.parametrize("operation", [qml.RX(ANGLE, wires=0), qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1])])
    def test_lookup_declines_an_operation_without_row(self, operation) -> None:
        assert GateRegistry().lookup(operation, WIRES) is None

    def test_lookup_refuses_a_wire_that_is_not_a_device_wire(self) -> None:
        with pytest.raises(ValueError, match="not in the device wires"):
            GateRegistry().lookup(qml.CZ(wires=[0, 9]), WIRES)

    @pytest.mark.parametrize(
        "operation", [qml.CZ(wires=[0, 1]), qml.PauliRot(ANGLE, "Z", wires=[1]), qml.IsingZZ(ANGLE, wires=[0, 1])]
    )
    def test_lookup_refuses_repeated_device_wires(self, operation) -> None:
        with pytest.raises(ValueError, match="must be distinct"):
            GateRegistry().lookup(operation, [0, 1, 1])

    def test_lookup_follows_the_order_of_the_device_wires(self) -> None:
        labels = ["c", "a", "d", "b"]
        gaussian_sum = self.lookup(qml.CZ(wires=["d", "c"]), wires=labels)
        assert gaussian_sum.name == "CZ(0,2)[projector]"
        operation = qml.IsingXX(ANGLE, wires=["b", "c"])
        self.assert_reproduces(
            self.lookup(operation, wires=labels), np.asarray(qml.matrix(operation, wire_order=labels))
        )

    @pytest.mark.parametrize("word", ["XI", "ZY", "XZ"])
    def test_a_rotation_of_a_parity_odd_word_is_refused(self, word: str) -> None:
        with pytest.raises(NotImplementedError, match="PauliRot"):
            GateRegistry().lookup(qml.PauliRot(ANGLE, word, wires=[0, 1]), WIRES)

    @pytest.mark.parametrize(
        "operation",
        [
            qml.IsingXX(ANGLE, wires=[0, 1]),
            qml.IsingYY(ANGLE, wires=[2, 3]),
            qml.PauliRot(ANGLE, "XY", wires=[1, 2]),
            qml.PauliRot(ANGLE, "Z", wires=[2]),
            qml.RZ(ANGLE, wires=3),
            qml.PauliRot(ANGLE, "XZZY", wires=[0, 1, 2, 3]),
        ],
    )
    def test_a_rotation_of_a_bilinear_costs_no_branching(self, operation) -> None:
        gaussian_sum = self.lookup(operation)
        assert gaussian_sum.rank == 1
        assert gaussian_sum.is_free
        assert gaussian_sum.matchgate_factor is not None
        assert complex(gaussian_sum.coefficients[0]) == 1.0

    @pytest.mark.parametrize("qubit", range(N_WIRES))
    def test_the_rz_row_is_equal_to_the_gate_and_rotates_the_plane_of_its_qubit_only(self, qubit: int) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        gaussian_sum = self.lookup(qml.RZ(ANGLE, wires=qubit))
        assert gaussian_sum.name == f"RZ[{'I' * qubit}Z{'I' * (N_WIRES - qubit - 1)}, gaussian]"
        torch.testing.assert_close(
            gaussian_sum.matchgate_factor,
            GateRegistry.planar_rotation_sptm([(2 * qubit, 2 * qubit + 1, -ANGLE)], 2 * N_WIRES),
        )
        np.testing.assert_allclose(
            oracle.planar_rotation_gate(2 * qubit, 2 * qubit + 1, -ANGLE),
            np.asarray(qml.matrix(qml.RZ(ANGLE, wires=qubit), wire_order=WIRES)),
            atol=ATOL_MATRIX_COMPARISON,
        )

    def test_a_row_of_rank_one_is_equal_to_its_gate_up_to_a_sign_beyond_a_full_turn(self) -> None:
        inside = self.lookup(qml.IsingXX(ANGLE, wires=[0, 1]))
        outside = self.lookup(qml.IsingXX(ANGLE + 2 * np.pi, wires=[0, 1]))
        torch.testing.assert_close(outside.matchgate_factor, inside.matchgate_factor)
        np.testing.assert_allclose(
            np.asarray(qml.matrix(qml.IsingXX(ANGLE + 2 * np.pi, wires=[0, 1]), wire_order=WIRES)),
            -np.asarray(qml.matrix(qml.IsingXX(ANGLE, wires=[0, 1]), wire_order=WIRES)),
            atol=ATOL_MATRIX_COMPARISON,
        )

    @pytest.mark.parametrize("angle", [0.0, np.pi, 2 * np.pi, -0.4])
    @pytest.mark.parametrize("distance", (1, 2))
    @pytest.mark.parametrize("row", PARAMETRIZED_ROWS)
    def test_the_rows_are_differentiable_at_the_angles_where_a_coefficient_vanishes(
        self, row: str, distance: int, angle: float
    ) -> None:
        def outputs(theta: torch.Tensor) -> torch.Tensor:
            gaussian_sum = self.lookup(PARAMETRIZED_ROWS[row](theta, distance))
            parts = [torch.view_as_real(torch.stack(gaussian_sum.coefficients)).reshape(-1)]
            if gaussian_sum.matchgate_factor is not None:
                parts.append(gaussian_sum.matchgate_factor.reshape(-1))
            return torch.cat(parts)

        theta = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(outputs, (theta,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    def test_the_ranks_of_the_rows_that_branch(self) -> None:
        for distance in DISTANCES:
            assert self.lookup(qml.IsingZZ(ANGLE, wires=[0, distance])).rank == 2
            assert self.lookup(qml.CZ(wires=[0, distance])).rank == 2
        for distance in (2, 3):
            assert self.lookup(qml.IsingXX(ANGLE, wires=[0, distance])).rank == 2
            assert self.lookup(qml.SWAP(wires=[0, distance])).rank == 4
        assert self.lookup(qml.SWAP(wires=[0, 1])).rank == 2

    def test_the_two_forms_of_cz_have_the_documented_terms(self) -> None:
        projector = self.lookup(qml.CZ(wires=[2, 0]), "projector")
        assert isinstance(projector.terms[1], ProjectorTerm)
        assert (projector.terms[1].first_qubit, projector.terms[1].second_qubit) == (0, 2)
        assert projector.matchgate_factor is None
        peeled = self.lookup(qml.CZ(wires=[2, 0]), "peeled")
        assert isinstance(peeled.terms[1], MonomialTerm)
        assert peeled.terms[1].monomial_support == (0, 1, 4, 5)
        assert peeled.matchgate_factor is not None
        assert peeled.name == "CZ(0,2)[peeled]"

    def test_an_unknown_cz_route_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Unknown CZ route"):
            GateRegistry(cz_route="naive")
        with pytest.raises(ValueError, match="Unknown CZ route"):
            GateRegistry.cz_entry(0, 1, N_WIRES, "naive")

    @pytest.mark.parametrize("distance", (1, 2))
    @pytest.mark.parametrize("row", PARAMETRIZED_ROWS)
    def test_a_batched_angle_gives_one_row_per_batch_element(self, row: str, distance: int) -> None:
        angles = torch.tensor([0.3, -1.1, 2.4], dtype=torch.float64)
        gaussian_sum = self.lookup(PARAMETRIZED_ROWS[row](angles, distance))
        assert gaussian_sum.batch_shape == (3,)
        for batch_index, angle in enumerate(angles):
            dense = np.asarray(qml.matrix(PARAMETRIZED_ROWS[row](float(angle), distance), wire_order=WIRES))
            self.assert_reproduces(gaussian_sum, dense, batch_index)
            self.assert_reproduces(gaussian_sum.select_batch(batch_index), dense)

    @pytest.mark.parametrize("cz_route", CZ_ROUTES)
    @pytest.mark.parametrize("distance", DISTANCES)
    @pytest.mark.parametrize("row", PARAMETRIZED_ROWS)
    def test_the_coefficients_and_the_matchgate_factor_are_differentiable(
        self, row: str, distance: int, cz_route: str
    ) -> None:
        def outputs(angle: torch.Tensor) -> torch.Tensor:
            gaussian_sum = self.lookup(PARAMETRIZED_ROWS[row](angle, distance), cz_route)
            parts = [torch.view_as_real(torch.stack(gaussian_sum.coefficients)).reshape(-1)]
            if gaussian_sum.matchgate_factor is not None:
                parts.append(gaussian_sum.matchgate_factor.reshape(-1))
            return torch.cat(parts)

        angle = torch.tensor(ANGLE, dtype=torch.float64, requires_grad=True)
        assert outputs(angle).requires_grad
        assert torch.autograd.gradcheck(outputs, (angle,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    def test_a_batched_angle_is_differentiable(self) -> None:
        def outputs(angles: torch.Tensor) -> torch.Tensor:
            branching = self.lookup(qml.IsingZZ(angles, wires=[0, 2]))
            gaussian = self.lookup(qml.IsingXX(angles, wires=[0, 1]))
            return torch.cat(
                [
                    torch.view_as_real(torch.stack(branching.coefficients)).reshape(-1),
                    gaussian.matchgate_factor.reshape(-1),
                ]
            )

        angles = torch.tensor([0.3, -1.1], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(outputs, (angles,), eps=GRADCHECK_EPS, atol=GRADCHECK_ATOL)

    @pytest.mark.parametrize(
        "angle, real_dtype, expected_dtype",
        [
            (0.3, torch.float64, torch.float64),
            (np.float32(0.3), torch.float64, torch.float64),
            (0.3, torch.float32, torch.float32),
            (torch.tensor(0.3, dtype=torch.float32), torch.float64, torch.float64),
            (torch.tensor(0.3, dtype=torch.float64), torch.float32, torch.float64),
            (torch.tensor(1), torch.float64, torch.float64),
        ],
    )
    def test_an_angle_is_raised_to_the_working_precision_and_never_lowered(
        self, angle, real_dtype, expected_dtype
    ) -> None:
        assert GateRegistry.as_angle_tensor(angle, real_dtype).dtype == expected_dtype

    @pytest.mark.parametrize(
        "real_dtype, complex_dtype", [(torch.float32, torch.complex64), (torch.float64, torch.complex128)]
    )
    def test_the_rows_are_built_at_the_working_precision(self, real_dtype, complex_dtype) -> None:
        registry = GateRegistry(real_dtype=real_dtype)
        for cz_route in CZ_ROUTES:
            registry.cz_route = cz_route
            for operation in (
                qml.CZ(wires=[0, 2]),
                qml.SWAP(wires=[0, 1]),
                qml.SWAP(wires=[0, 3]),
                qml.IsingZZ(ANGLE, wires=[0, 1]),
                qml.IsingXX(ANGLE, wires=[0, 1]),
            ):
                gaussian_sum = registry.lookup(operation, WIRES)
                assert gaussian_sum is not None
                assert all(coefficient.dtype == complex_dtype for coefficient in gaussian_sum.coefficients)
                if gaussian_sum.matchgate_factor is not None:
                    assert gaussian_sum.matchgate_factor.dtype == real_dtype

    def test_compose_matchgate_factors_applies_the_inner_matchgate_first(self) -> None:
        inner = GateRegistry.planar_rotation_sptm([(0, 1, 0.3)], 4)
        outer = GateRegistry.planar_rotation_sptm([(1, 2, -0.8)], 4)
        torch.testing.assert_close(GateRegistry.compose_matchgate_factors(inner, outer), inner @ outer)
        assert GateRegistry.compose_matchgate_factors(inner, outer.to(torch.float32)).dtype == torch.float64
        assert GateRegistry.compose_matchgate_factors(inner.to(torch.float32), outer).dtype == torch.float64
        assert GateRegistry.compose_matchgate_factors(None, outer) is outer
        oracle = MajoranaOperatorOracle(2)
        product = oracle.planar_rotation_gate(1, 2, -0.8) @ oracle.planar_rotation_gate(0, 1, 0.3)
        rotated = oracle.transition_matrix_action(GateRegistry.compose_matchgate_factors(inner, outer))
        for mode in range(4):
            np.testing.assert_allclose(
                product @ oracle.majoranas[mode] @ product.conj().T, rotated[mode], atol=ATOL_MATRIX_COMPARISON
            )

    def test_planar_rotation_sptm_is_the_transition_matrix_of_the_rotation_gate(self) -> None:
        oracle = MajoranaOperatorOracle(N_WIRES)
        sptm = GateRegistry.planar_rotation_sptm([(0, 5, 0.4), (2, 3, -1.3)], 2 * N_WIRES)
        torch.testing.assert_close(sptm @ sptm.T, torch.eye(2 * N_WIRES, dtype=torch.float64))
        gate = oracle.planar_rotation_gate(0, 5, 0.4) @ oracle.planar_rotation_gate(2, 3, -1.3)
        rotated = oracle.transition_matrix_action(sptm)
        for mode in range(2 * N_WIRES):
            np.testing.assert_allclose(
                gate @ oracle.majoranas[mode] @ gate.conj().T, rotated[mode], atol=ATOL_MATRIX_COMPARISON
            )

    def test_planar_rotation_sptm_without_rotation_is_the_identity(self) -> None:
        torch.testing.assert_close(
            GateRegistry.planar_rotation_sptm([], 4, torch.float32), torch.eye(4, dtype=torch.float32)
        )

    def test_planar_rotation_sptm_refuses_planes_that_overlap_or_leave_the_frame(self) -> None:
        with pytest.raises(ValueError, match="disjoint"):
            GateRegistry.planar_rotation_sptm([(0, 1, 0.1), (1, 2, 0.2)], 4)
        with pytest.raises(ValueError, match="disjoint"):
            GateRegistry.planar_rotation_sptm([(0, 4, 0.1)], 4)

    def test_repr_shows_the_cz_route_and_the_working_precision(self) -> None:
        assert repr(GateRegistry(cz_route="peeled")) == "GateRegistry(cz_route='peeled', real_dtype=torch.float64)"
