import inspect
from typing import Any, Callable, Dict

import numpy as np

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit import transpile
from qiskit.circuit import QuantumCircuit
from qiskit.result import Result
from qiskit.quantum_info import Operator, Statevector

import geqie.backends.ibm_qp as ibm_qp
from geqie.logging_utils import levels
from geqie.logging_utils.logger import setup_logger
from geqie.logging_utils.tabulate import tabulate_complex


def encode(
    init_function: Callable[..., Statevector],
    # arbitrary coordinate indices + R + image
    data_function: Callable[..., Statevector],
    map_function: Callable[..., Operator],
    image: np.ndarray,
    image_dimensionality: int = 2,
    perform_measurement: bool = True,
    logging_level: int | None = None,
    encoding_params: Dict[str, str] = {},
    **_: Dict[Any, Any],
) -> QuantumCircuit:
    """
    Build a quantum circuit encoding the image using the provided encoding functions.

    Parameters
    ----------
    init_function : Callable[..., Statevector]
        Function ``(n_qubits, **encoding_params)`` returning the initial state of the circuit.
    data_function : Callable[..., Statevector]
        Function ``(*coords, R, image, **encoding_params)`` returning the data (pixel position) state for a pixel.
    map_function : Callable[..., Operator]
        Function ``(*coords, R, image, **encoding_params)`` returning the map (pixel value) operator for a pixel.
    image : np.ndarray
        Image to encode.
    image_dimensionality : int
        Number of leading image axes treated as spatial coordinates (the remaining axes are e.g. channels).
    perform_measurement : bool
        Append measurement of all qubits to the circuit.
    logging_level : int | None
        Logging level (see ``geqie.logging_utils.levels``).
    encoding_params : dict
        Extra keyword arguments passed to the encoding functions (e.g. ``{"bitrate": 4}``).

    Returns
    -------
    QuantumCircuit
        Circuit preparing the initial state followed by the encoding unitary.
    """
    logger = setup_logger(logging_level, reset=True)
    shape = image.shape[:image_dimensionality]

    R = int(np.ceil(np.log2(max(shape))))
    G = None
    G_blocks = None
    occupied_positions = set()

    for coords in np.ndindex(*shape):
        data_vector = data_function(*coords, R=R, image=image, **encoding_params)
        map_operator = map_function(*coords, R=R, image=image, **encoding_params)

        if logger.isEnabledFor(levels.STATE):
            product = data_vector.to_operator() ^ map_operator
            logger.state(f"{coords=}")
            logger.state(f"{data_vector=}")
            logger.state(f"{map_operator=}")
            logger.state(f"{product=}")
            logger.state("===========")
            del product

        amplitudes = np.asarray(data_vector.data, dtype=complex)
        map_matrix = np.asarray(map_operator.data, dtype=complex)
        data_dim, map_dim = amplitudes.shape[0], map_matrix.shape[0]

        if G is None:
            G = np.zeros((data_dim * map_dim, data_dim * map_dim), dtype=complex)
            G_blocks = G.reshape(data_dim, map_dim, data_dim, map_dim)

        conjugated = amplitudes.conj()
        broadcast_map = map_matrix[:, None, :]
        nonzero_rows = np.flatnonzero(amplitudes)
        occupied_positions.update(nonzero_rows.tolist())
        for row in nonzero_rows:
            G_blocks[row] += (amplitudes[row] * conjugated)[None, :, None] * broadcast_map

    U = _orthonormalize(G)
    if logger.isEnabledFor(levels.MATH):
        logger.math(f"G=\n{tabulate_complex(G)}")
        logger.math(f"U=\n{tabulate_complex(U)}")
    del G, G_blocks

    U_op = Operator(U)
    n_qubits = U_op.num_qubits
    init_state = _restrict_to_positions(init_function(n_qubits, **encoding_params), occupied_positions, data_dim)
    if logger.isEnabledFor(levels.STATE):
        logger.state(f"{init_state=}")

    circuit = QuantumCircuit(n_qubits)
    circuit.prepare_state(init_state, range(n_qubits), normalize=True)
    circuit.append(U_op, range(n_qubits))
    if perform_measurement:
        circuit.measure_all()

    if logger.isEnabledFor(levels.INFO):
        logger.info("\n" + str(circuit.draw()))

    return circuit


def _orthonormalize(G: np.ndarray) -> np.ndarray:
    """
    Return the unitary ``Q`` from the QR decomposition of ``G`` with the phases of ``diag(R)`` moved into ``Q``.

    LAPACK does not fix the phases of ``diag(R)``, so the raw ``Q`` can differ from ``G`` by column phases. Moving them into ``Q`` makes ``U = G`` whenever ``G`` is unitary and ``U[:, j] = G[:, j] / ||G[:, j]||`` for mutually orthogonal columns. Columns with a zero diagonal entry (e.g. padded positions) keep their phase, so ``U`` stays unitary.
    """
    Q, triangular = np.linalg.qr(G)
    diagonal = np.diag(triangular)
    magnitudes = np.abs(diagonal)
    phases = np.divide(diagonal, magnitudes, out=np.ones_like(diagonal), where=magnitudes > 0)
    return Q * phases


def _restrict_to_positions(init_state: Statevector, occupied_positions: set[int], data_dim: int) -> Statevector:
    """Zero the initial-state amplitudes of positions not covered by the image (padding of non-power-of-two shapes) and renormalize."""
    if len(occupied_positions) == data_dim:
        return init_state

    amplitudes = np.asarray(init_state.data, dtype=complex).reshape(data_dim, -1).copy()
    padding_mask = np.ones(data_dim, dtype=bool)
    padding_mask[list(occupied_positions)] = False
    amplitudes[padding_mask] = 0
    return Statevector(amplitudes.ravel() / np.linalg.norm(amplitudes))


def simulate(
    circuit: QuantumCircuit, 
    n_shots: int, 
    return_qiskit_result: bool = False,
    return_padded_counts: bool = False,
    device: str = "CPU",
    method: str = "automatic",
    noise_model: NoiseModel | None = None,
    logging_level: int | None = None,
    **_: Dict[Any, Any],
) -> Result | Dict[str, int]:
    """
    Simulate the circuit locally with Qiskit Aer.

    Parameters
    ----------
    circuit : QuantumCircuit
        Circuit returned by [`encode`][geqie.main.encode].
    n_shots : int
        Number of simulation shots.
    return_qiskit_result : bool
        Return the raw Qiskit ``Result`` instead of counts.
    return_padded_counts : bool
        Include zero-count states in the returned counts.
    device : str
        Aer simulator device (``"CPU"`` or ``"GPU"``).
    method : str
        Aer simulation method (e.g. ``"automatic"``, ``"statevector"``).
    noise_model : NoiseModel | None
        Optional Qiskit Aer noise model.
    logging_level : int | None
        Logging level (see ``geqie.logging_utils.levels``).

    Returns
    -------
    dict[str, int] | Result
        Measurement counts keyed by bitstring, or the raw Qiskit ``Result``.
    """
    logger = setup_logger(logging_level, reset=True)

    simulator = AerSimulator(device=device, method=method)
    transpiled_circuit = transpile(circuit, simulator, optimization_level=0)
    
    logger.debug("Simulating circuit...")
    result = simulator.run(transpiled_circuit, shots=n_shots, memory=True, noise_model=noise_model).result()
    logger.debug("Simulation completed.")
    if return_qiskit_result:
        return result

    counts = result.get_counts(transpiled_circuit)

    if return_padded_counts:
        logger.debug("Padding counts...")
        counts_padded = {f"{n:0{circuit.num_qubits}b}": 0 for n in range(2**circuit.num_qubits)}
        return {**counts_padded, **counts}
    else:
        return counts


def execute(
    circuit: QuantumCircuit, 
    n_shots: int,
    circuit_param_values: Dict[str, Any] = {},
    return_qiskit_result: bool = False,
    return_padded_counts: bool = False,
    dry_run: bool = False,
    api_token: str = "",
    instance_crn: str = "",
    credentials_name: str = "",
    backend: str = "",
    channel: str = "ibm_quantum_platform",
    ibm_qp_runtime_args: Dict[str, Any] = {},
    transpiler_args: Dict[str, Any] = {},
    logging_level: int | None = None,
    **_: Dict[Any, Any],
) -> Result | Dict[str, int] | None:
    """
    Execute the circuit on hardware via IBM Quantum Platform (Qiskit Runtime ``SamplerV2``).

    Parameters
    ----------
    circuit : QuantumCircuit
        Circuit returned by [`encode`][geqie.main.encode].
    n_shots : int
        Number of shots.
    circuit_param_values : dict
        Values for parametrized circuits.
    return_qiskit_result : bool
        Return the raw Qiskit Runtime result instead of counts.
    return_padded_counts : bool
        Include zero-count states in the returned counts.
    dry_run : bool
        Set up the backend and transpile, but don't submit the job (returns ``None``).
    api_token : str
        IBM Quantum API token (used with ``instance_crn``).
    instance_crn : str
        IBM Quantum instance CRN.
    credentials_name : str
        Name of saved ``QiskitRuntimeService`` credentials (alternative to ``api_token``). If neither is given, the default saved account is used.
    backend : str
        Backend name; if empty, the least busy backend with enough qubits is selected.
    channel : str
        Qiskit Runtime channel.
    ibm_qp_runtime_args : dict
        Extra keyword arguments for ``QiskitRuntimeService``.
    transpiler_args : dict
        Extra keyword arguments for ``qiskit.transpile``.
    logging_level : int | None
        Logging level (see ``geqie.logging_utils.levels``).

    Returns
    -------
    dict[str, int] | PrimitiveResult | None
        Measurement counts keyed by bitstring, the raw Qiskit Runtime result, or ``None`` on a dry run.
    """
    logger = setup_logger(logging_level, reset=True)

    logger.info("Setting up IBM Quantum backend...")
    ibm_qp_backend = ibm_qp.get_ibm_quantum_backend(
        api_token=api_token,
        instance_crn=instance_crn,
        credentials_name=credentials_name,
        backend=backend,
        channel=channel,
        iqp_runtime_args=ibm_qp_runtime_args,
        min_num_qubits=circuit.num_qubits,
    )

    logger.info("Circuit transpilation...")
    transpiled_circuit = transpile(
        circuit=circuit,
        backend=ibm_qp_backend,
        translation_method="translator",
        **transpiler_args,
    )
    logger.info("Circuit transpilation. Done.")
    logger.trace(transpiled_circuit.draw())

    sampler = ibm_qp.get_sampler(ibm_qp_backend)

    if dry_run:
        logger.info("Dry run mode. Exiting before job submission.")
        return None

    try:
        logger.info(f"Submitting job to backend '{ibm_qp_backend.name}'...")
        job = sampler.run([(transpiled_circuit, circuit_param_values)], shots=n_shots)
        logger.debug(f"{job.job_id()=}")

        result = job.result()
        logger.info("Job completed.")
        logger.debug(f"{job.metrics()=}")
    except Exception as e:
        logger.error(f"An error occurred during job execution: {e}")
        job.cancel()
        raise e

    if return_qiskit_result:
        return result

    pub_result = result[0]
    counts = pub_result.data.meas.get_counts()

    if return_padded_counts:
        counts_padded = {f"{n:0{circuit.num_qubits}b}": 0 for n in range(2**circuit.num_qubits)}
        return {**counts_padded, **counts}
    else:
        return counts


def retrieve(
    retrieve_function: Callable[..., np.ndarray],
    results: Dict[str, int],
    image_dimensionality: int = 2,
    image_shape: tuple[int, ...] | None = None,
    encoding_params: Dict[str, Any] = {},
    **_: Dict[Any, Any],
) -> np.ndarray:
    """
    Reconstruct the image from measurement counts using the encoding's retrieve function.

    Parameters
    ----------
    retrieve_function : Callable[..., np.ndarray]
        Encoding's ``retrieve_function`` (e.g. ``frqi.retrieve_function``).
    results : dict[str, int]
        Measurement counts returned by [`simulate`][geqie.main.simulate] or [`execute`][geqie.main.execute].
    image_dimensionality : int
        Number of spatial image dimensions (used by encodings that support it, e.g. ``mfrqi``).
    image_shape : tuple[int, ...] | None
        Spatial shape of the original image. Encodings pad images to a ``2**R`` grid along every spatial axis; if given, the reconstructed image is cropped back to this shape.
    encoding_params : dict
        Extra keyword arguments passed to the retrieve function (e.g. ``{"bitrate": 4}``).

    Returns
    -------
    np.ndarray
        Reconstructed image.
    """
    retrieved_image = retrieve_function(results, image_dimensionality=image_dimensionality, **encoding_params)
    if image_shape is None:
        return retrieved_image
    return retrieved_image[tuple(slice(0, size) for size in image_shape)]
