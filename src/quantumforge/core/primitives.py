"""Unified Estimator wrapper. Algorithms call run_estimator(); backend dispatch happens inside."""
from dataclasses import dataclass
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_ibm_runtime import EstimatorV2 as RuntimeEstimator
from quantumforge.core.backend import Backend, StatevectorBackend, RuntimeBackend


@dataclass
class EstimatorResult:
    """Normalized result returned by run_estimator, regardless of backend."""
    expectation_values: list[float]
    backend_name: str
    job_id: str | None  # None for local statevector; real ID for hardware


def run_estimator(
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    backend: Backend,
    precision: float = 0.02,
    optimization_level: int = 3,
) -> EstimatorResult:
    """Run a list of observables against a circuit on the given backend."""

    # ---------- 1. Transpile circuit ----------
    pm = backend.pass_manager(optimization_level)
    isa_circuit = pm.run(circuit)

    # ---------- 2. Transpile observables (layout-aware) ----------
    if getattr(isa_circuit, "layout", None) is not None:
        isa_observables = [obs.apply_layout(isa_circuit.layout) for obs in observables]
    else:
        isa_observables = observables

    # ---------- 3. Pick the right Estimator and run ----------
    pubs = [(isa_circuit, obs) for obs in isa_observables]

    if isinstance(backend, StatevectorBackend):
        estimator = StatevectorEstimator()
        job = estimator.run(pubs)
        job_id = None
    elif isinstance(backend, RuntimeBackend):
        estimator = RuntimeEstimator(mode=backend.qiskit_backend)
        job = estimator.run(pubs, precision=precision)
        job_id = job.job_id()
    else:
        raise TypeError(f"Unsupported backend type: {type(backend).__name__}")

    # ---------- 4. Extract result ----------
    result = job.result()
    evs = [float(result[i].data.evs) for i in range(len(observables))]

    # ---------- 5. Return normalized result ----------
    return EstimatorResult(
        expectation_values=evs,
        backend_name=backend.info.name,
        job_id=job_id,
    )