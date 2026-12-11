import numpy as np

from copy import deepcopy


def check_valid_count(new_count: int) -> bool:
    return new_count > 0 and isinstance(new_count, int)


def copy_rng(rng: np.random.Generator) -> np.random.Generator:
    new_rng: np.random.Generator = np.random.default_rng()
    new_rng.bit_generator.state = deepcopy(rng.bit_generator.state)
    return new_rng