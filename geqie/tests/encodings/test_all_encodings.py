import json
from functools import lru_cache
from types import ModuleType

import numpy as np
import pytest
from click.testing import CliRunner
from qiskit.quantum_info import Statevector, state_fidelity

import geqie
from geqie.cli import cli
from geqie.encodings import frqci, frqi, ifrqi, mcqi, mfrqi, ncqi, neqr, qrci, qualpi

# FRQCI packs 24 bits into one rotation angle, so exact round trips need far more counts than any real shot budget.
EXACT_COUNTS_SCALE = 2**50
PROBABILITY_CUTOFF = 1e-12
SEED = 1234

# name: (module, encoding_params, number of channels, max pixel value)
ENCODINGS: dict[str, tuple[ModuleType, dict, int | None, int]] = {
    "frqi": (frqi, {}, None, 255),
    "ifrqi": (ifrqi, {}, None, 255),
    "neqr": (neqr, {"bitrate": 4}, None, 15),
    "qualpi": (qualpi, {}, None, 255),
    "frqci": (frqci, {}, 3, 255),
    "mcqi": (mcqi, {}, 3, 255),
    "ncqi": (ncqi, {}, 3, 255),
    "qrci": (qrci, {}, 3, 255),
}
# qualpi and ncqi use 8 and 10 value qubits, so larger images make the dense unitary slow.
SMALL_ONLY = {"qualpi", "ncqi"}
SHAPES = [(2, 2), (2, 4), (4, 2), (3, 4)]
CASES = [(name, shape) for name in ENCODINGS for shape in SHAPES if name not in SMALL_ONLY or shape == (2, 2)]
MFRQI_SHAPES = [(2, 2, 2), (2, 4, 2)]


def _random_image(name: str, shape: tuple[int, ...]) -> np.ndarray:
    _, _, channels, max_value = ENCODINGS[name]
    rng = np.random.default_rng(SEED)
    full_shape = shape if channels is None else (*shape, channels)
    image = rng.integers(0, max_value + 1, size=full_shape, dtype=np.uint8)
    # A zero-valued pixel makes the QR phases of FRQI-like encodings observable.
    image[0, 0] = 0
    return image


@lru_cache
def _encoded_state(name: str, shape: tuple[int, ...]) -> tuple[np.ndarray, Statevector, int]:
    module, params, _, _ = ENCODINGS[name]
    image = _random_image(name, shape)
    circuit = geqie.encode(module.init_function, module.data_function, module.map_function, image, perform_measurement=False, encoding_params=params)
    R = int(np.ceil(np.log2(max(shape))))
    return image, Statevector(circuit), R


def _reference_state(module: ModuleType, image: np.ndarray, spatial_shape: tuple[int, ...], R: int, n_qubits: int, params: dict) -> Statevector:
    """Eq. 1 of the GEQIE paper evaluated directly: sum over image pixels of |position> (x) M(pixel)|init>, without the QR step."""
    n_dims = len(spatial_shape)
    n_map_qubits = n_qubits - n_dims * R
    map_init = np.asarray(module.init_function(n_map_qubits, **params).data)
    state = np.zeros(2**n_qubits, dtype=complex)
    for coords in np.ndindex(*spatial_shape):
        position = np.zeros(2 ** (n_dims * R))
        position[np.ravel_multi_index(coords, (2**R,) * n_dims)] = 1
        map_operator = np.asarray(module.map_function(*coords, R=R, image=image, **params).data)
        state += np.kron(position, map_operator @ map_init)
    return Statevector(state / np.linalg.norm(state))


def _exact_counts(state: Statevector) -> dict[str, int]:
    return {bits: round(p * EXACT_COUNTS_SCALE) for bits, p in state.probabilities_dict().items() if p > PROBABILITY_CUTOFF}


@pytest.mark.parametrize("name", ENCODINGS)
def test_data_function_uses_padded_grid_stride(name: str) -> None:
    module, params, _, _ = ENCODINGS[name]
    image = _random_image(name, (2, 4))
    R = 2
    for u, v in np.ndindex(2, 4):
        data_vector = np.asarray(module.data_function(u, v, R=R, image=image, **params).data)
        assert np.flatnonzero(data_vector).tolist() == [u * 2**R + v]


@pytest.mark.parametrize("name, shape", CASES)
def test_encoded_state_matches_reference(name: str, shape: tuple[int, int]) -> None:
    module, params, _, _ = ENCODINGS[name]
    image, state, R = _encoded_state(name, shape)
    reference = _reference_state(module, image, shape, R, state.num_qubits, params)
    assert state_fidelity(state, reference) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("name, shape", CASES)
def test_exact_counts_round_trip(name: str, shape: tuple[int, int]) -> None:
    module, params, _, _ = ENCODINGS[name]
    image, state, _ = _encoded_state(name, shape)
    retrieved = geqie.retrieve(module.retrieve_function, _exact_counts(state), image_shape=shape, encoding_params=params)
    assert retrieved.shape == image.shape
    np.testing.assert_allclose(retrieved.astype(float), image.astype(float), atol=1)


@pytest.mark.parametrize("shape", MFRQI_SHAPES)
def test_mfrqi_state_and_round_trip(shape: tuple[int, int, int]) -> None:
    image = np.random.default_rng(SEED).random(shape)
    image[0, 0, 0] = 0
    circuit = geqie.encode(mfrqi.init_function, mfrqi.data_function, mfrqi.map_function, image, image_dimensionality=3, perform_measurement=False)
    state = Statevector(circuit)
    R = int(np.ceil(np.log2(max(shape))))

    reference = _reference_state(mfrqi, image, shape, R, state.num_qubits, {})
    assert state_fidelity(state, reference) == pytest.approx(1.0, abs=1e-9)

    retrieved = geqie.retrieve(mfrqi.retrieve_function, _exact_counts(state), image_dimensionality=3, image_shape=shape)
    np.testing.assert_allclose(retrieved, image, atol=1e-2)


def test_qrci_retrieve_majority_vote_does_not_overflow() -> None:
    # 2x2 image: position "00", label "000" (most significant bit), channels "rgb".
    # Both outcomes set the red bit, so a per-outcome sum would add 128 twice and wrap to 0.
    counts = {"00" + "000" + "100": 60, "00" + "000" + "110": 40}
    retrieved = qrci.retrieve_function(counts)
    np.testing.assert_array_equal(retrieved[0, 0], [128, 0, 0])


def test_cli_retrieve_crops_to_image_shape() -> None:
    image = np.array([[3, 12]], dtype=np.uint8)
    circuit = geqie.encode(neqr.init_function, neqr.data_function, neqr.map_function, image, perform_measurement=False, encoding_params={"bitrate": 4})
    counts = _exact_counts(Statevector(circuit))

    result = CliRunner().invoke(cli, ["retrieve", "--encoding", "neqr", "--result", json.dumps(counts), "--image-shape", "1,2", "-e", "bitrate=4"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(geqie.retrieve(neqr.retrieve_function, counts, image_shape=(1, 2), encoding_params={"bitrate": 4}))
