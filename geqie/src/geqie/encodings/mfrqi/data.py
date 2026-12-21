import numpy as np

from qiskit.quantum_info import Statevector


def data(*coords: int, R: int, image: np.ndarray, **_) -> Statevector:
    n_dims = len(coords)
    m = np.ravel_multi_index(coords, (2**R,) * n_dims)
    data_vector = np.zeros(2**(n_dims * R))
    data_vector[m] = 1

    return Statevector(data_vector)
