import numpy as np

from qiskit.quantum_info import Statevector


def data(u: int, v: int, R: int, image: np.ndarray, **_) -> Statevector:
    m = np.ravel_multi_index((u, v), (2**R, 2**R))
    data_vector = np.zeros(2**(2 * R))
    data_vector[m] = 1

    return Statevector(data_vector)
