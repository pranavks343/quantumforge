from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

def test_bell_only_correlated_outcomes():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()

    counts = StatevectorSampler().run([(qc,)], shots=4096).result()[0].data.meas.get_counts()
    assert set(counts.keys()) <= {"00", "11"}   