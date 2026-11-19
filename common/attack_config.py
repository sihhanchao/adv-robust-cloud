"""Shared experiment constants. A, B and C import from here so every script uses the same values.
Change a value only after the whole team agrees."""
import torch

NUM_CLASSES = 10

# Fixed test subset: the first n entries of one seeded permutation of the 10,000 CIFAR-10 test images.
# Any script that uses n images takes fixed_subset_indices(n), so a smaller run is always a prefix of a larger one.
SUBSET_SEED = 0
N_IMAGES = 2000

# White-box attacks (L-inf, untargeted). eps is in units of 1/255.
EPS_LIST = [2, 4, 8]
PGD_STEPS = 10
PGD_ALPHA_RATIO = 0.25        # step size = eps / 4  (= 2.5 * eps / steps)
PGD_RANDOM_START = True
ATTACK_SEED = 1234

# Randomized smoothing
SIGMA = 0.25
N_LIST = [1, 10, 100]         # number of noise samples served by the API
EOT_SAMPLES = 8               # noise draws per EOT-PGD step

# L2 certification (stretch goal), Cohen et al. 2019
CERT_N_IMAGES = 500
CERT_N0 = 100
CERT_N = 10_000
CERT_ALPHA = 0.001

# Square black-box attack through the API
SQUARE_N_IMAGES = 100
SQUARE_EPS = 8
SQUARE_MAX_QUERIES = 1000
SQUARE_P_INIT = 0.8


def fixed_subset_indices(n=N_IMAGES, seed=SUBSET_SEED, total=10_000):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(total, generator=g)[:N_IMAGES][:n]
