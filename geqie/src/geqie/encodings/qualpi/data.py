import numpy as np
from qiskit.quantum_info import Statevector

def data(rho: int, theta: int, R: int, image: np.ndarray, **_) -> Statevector:
    m = np.ravel_multi_index((rho, theta), (2**R, 2**R))
    data_vector = np.zeros(2**(2 * R))
    data_vector[m] = 1

    return Statevector(data_vector)