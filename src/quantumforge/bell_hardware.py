from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

# 1. Connect
service = QiskitRuntimeService()
backend = service.backend("ibm_marrakesh")
print(f"Using backend: {backend.name}")

# 2. Build the Bell circuit
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

# 3. Transpile to the backend's native gate set (ISA circuit)
pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
isa_qc = pm.run(qc)
print(f"Original depth: {qc.depth()}, ISA depth: {isa_qc.depth()}")

# 4. Submit
sampler = SamplerV2(mode=backend)
job = sampler.run([(isa_qc,)], shots=1024)
print(f"Job ID: {job.job_id()}")
print("Waiting for result (this can take a few minutes)...")

# 5. Retrieve
result = job.result()
counts = result[0].data.meas.get_counts()
print(f"Counts: {counts}")

# 6. Quick analysis
total = sum(counts.values())
correlated = counts.get("00", 0) + counts.get("11", 0)
print(f"Correlated outcomes: {correlated}/{total} = {100*correlated/total:.1f}%")
