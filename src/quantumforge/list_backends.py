from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService()
for backend in service.backends():
    print(f"{backend.name:30s} qubits={backend.num_qubits:4d} queue={backend.status().pending_jobs}")