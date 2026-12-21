import numpy as np

COLOR_QUBITS = 3
LABEL_QUBITS = 3


def retrieve(results: dict[str, int], **_) -> np.ndarray:
    """
    Decodes an image from quantum state measurement results.

    Each bit of each channel is decided by a count-weighted majority vote over all outcomes measured for its position and bit-plane label, so noise cannot add the same bit weight more than once.

    Parameters:
    results (dict): A dictionary where keys are binary strings representing quantum states,
                         and values are their respective occurrence counts.

    Returns:
    np.ndarray: A NumPy array representing the decoded image.
    """
    state_length = len(next(iter(results)))
    number_of_position_qubits = state_length - COLOR_QUBITS - LABEL_QUBITS
    x_qubits = number_of_position_qubits // 2

    image_shape = (2**x_qubits, 2**x_qubits)
    n_labels = 2**LABEL_QUBITS

    ones = np.zeros((*image_shape, n_labels, COLOR_QUBITS))
    total = np.zeros((*image_shape, n_labels))

    for state, n in results.items():
        x = int(state[0:x_qubits], base=2)
        y = int(state[x_qubits:number_of_position_qubits], base=2)
        label = int(state[number_of_position_qubits:number_of_position_qubits + LABEL_QUBITS], base=2)
        rgb = state[number_of_position_qubits + LABEL_QUBITS:]

        total[x, y, label] += n
        for channel, bit in enumerate(rgb):
            if bit == "1":
                ones[x, y, label, channel] += n

    bits = ones > total[..., None] / 2
    # Label 0 holds the most significant bit (see map.LABEL_OPERATORS).
    bit_weights = 2 ** (n_labels - 1 - np.arange(n_labels))
    reconstructed_image = np.einsum("xylc,l->xyc", bits.astype(np.int64), bit_weights)

    return reconstructed_image.astype(np.uint8)
