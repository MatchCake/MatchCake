import numpy as np
import pytest
import torch

from matchcake.utils.operators import split_angle_arguments

ANGLES = np.array([0.3, 1.1])
WIRES = [0, 1]


class TestSplitAngleArguments:
    def test_one_array(self):
        params, angles, wires = split_angle_arguments((ANGLES,), WIRES, 2)

        assert params is ANGLES
        assert angles is None
        assert wires is WIRES

    def test_one_array_followed_by_the_wires(self):
        params, angles, wires = split_angle_arguments((ANGLES, WIRES), None, 2)

        assert params is ANGLES
        assert angles is None
        assert wires is WIRES

    def test_one_array_without_wires(self):
        params, angles, wires = split_angle_arguments((ANGLES,), None, 2)

        assert params is ANGLES
        assert angles is None
        assert wires is None

    def test_a_list_of_angles_is_stacked(self):
        theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

        params, angles, wires = split_angle_arguments(([theta, 1.1],), WIRES, 2)

        assert isinstance(params, torch.Tensor)
        assert params.dtype == torch.float64
        assert params.requires_grad
        np.testing.assert_array_equal(params.detach().numpy(), ANGLES)
        assert angles is None

    def test_angles_one_by_one_with_the_wires_by_keyword(self):
        params, angles, wires = split_angle_arguments((0.3, 1.1), WIRES, 2)

        assert params is None
        assert angles == (0.3, 1.1)
        assert wires is WIRES

    def test_angles_one_by_one_followed_by_the_wires(self):
        params, angles, wires = split_angle_arguments((0.3, 1.1, WIRES), None, 2)

        assert params is None
        assert angles == (0.3, 1.1)
        assert wires is WIRES

    def test_three_angles(self):
        params, angles, wires = split_angle_arguments((0.3, 1.1, 0.2), WIRES, 3)

        assert params is None
        assert angles == (0.3, 1.1, 0.2)
        assert wires is WIRES

    @pytest.mark.parametrize(
        "arguments, wires",
        [((), WIRES), ((), None), ((0.3, 1.1, 0.2), WIRES), ((0.3, 1.1, 0.2, 0.5), None), ((0.3, 1.1, WIRES), WIRES)],
    )
    def test_other_numbers_of_arguments_are_refused(self, arguments, wires):
        with pytest.raises(ValueError, match="Expected one array of 2 angles or 2 angles"):
            split_angle_arguments(arguments, wires, 2)

    def test_lists_given_one_by_one_are_stacked(self):
        params, angles, wires = split_angle_arguments(([0.1, 0.2, 0.3], 1.1), WIRES, 2)

        assert params is None
        assert isinstance(angles[0], np.ndarray)
        np.testing.assert_array_equal(angles[0], [0.1, 0.2, 0.3])
        assert angles[1] == 1.1
