# General
import numpy as np

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# Qiskit Runtime imports
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit.primitives import StatevectorEstimator

service = QiskitRuntimeService()
backend = service.backend("ibm_marrakesh")
print(f"Using backend: {backend.name}")


bell=QuantumCircuit(2)
bell.h(0)
bell.cx(0,1)
inv_sqrt2 = 1 / np.sqrt(2)

obs_AB   = SparsePauliOp.from_list([("ZZ",  inv_sqrt2), ("XZ",  inv_sqrt2)])
obs_ABp  = SparsePauliOp.from_list([("ZZ",  inv_sqrt2), ("XZ", -inv_sqrt2)])
obs_ApB  = SparsePauliOp.from_list([("ZX",  inv_sqrt2), ("XX",  inv_sqrt2)])
obs_ApBp = SparsePauliOp.from_list([("ZX",  inv_sqrt2), ("XX", -inv_sqrt2)])
observables = [obs_AB, obs_ABp, obs_ApB, obs_ApBp]


pm=generate_preset_pass_manager(backend=backend,optimization_level=3)
isa_bell=pm.run(bell)


isa_observables=[obs.apply_layout(isa_bell.layout) for obs in observables]

pubs=[(isa_bell,obs) for obs in isa_observables]

estimator=Estimator(mode=backend)

job=estimator.run(pubs,precision=0.02)
print(f"Job ID: {job.job_id()}")

result=job.result()


e_AB   = float(result[0].data.evs)
e_ABp  = float(result[1].data.evs)
e_ApB  = float(result[2].data.evs)
e_ApBp = float(result[3].data.evs)

S = e_AB + e_ABp + e_ApB -e_ApBp

print(f"E(A,B)   = {e_AB:+.4f}")
print(f"E(A,B')  = {e_ABp:+.4f}")
print(f"E(A',B)  = {e_ApB:+.4f}")
print(f"E(A',B') = {e_ApBp:+.4f}")
print(f"S = {S:.4f}")
print(f"Classical bound: 2.0   |   Tsirelson bound: 2.828")
print(f"Quantum advantage demonstrated: {S > 2.0}")


