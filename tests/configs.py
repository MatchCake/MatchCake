N_RANDOM_TESTS_PER_CASE = 1
TEST_SEED = 42

ATOL_MATRIX_COMPARISON = 1e-5
RTOL_MATRIX_COMPARISON = 1e-5

ATOL_SCALAR_COMPARISON = 1e-6
RTOL_SCALAR_COMPARISON = 1e-6

ATOL_APPROX_COMPARISON = 2e-2
RTOL_APPROX_COMPARISON = 5e-2

ATOL_SHAPE_COMPARISON = 0
RTOL_SHAPE_COMPARISON = 0

GRADCHECK_EPS = 1e-6
GRADCHECK_ATOL = 1e-5
# LAPACK calls are reproducible only up to their last bits, which the reentrancy check of
# gradcheck reads as nondeterminism unless it is given some slack.
GRADCHECK_NONDET_TOL = 1e-12


def set_seed(seed: int = TEST_SEED):
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.random.manual_seed(TEST_SEED)
    return seed
