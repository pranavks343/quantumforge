# Bell State on ibm_marrakesh

**Backend:** ibm_marrakesh (156-qubit Heron r2)  
**Date:** 2026-05-08  
**Job ID:** d7uql84inasc738t8bo0  
**Shots:** 1024  
**Original depth:** 3  
**ISA depth after transpilation:** 7

## Result
- `00`: 495
- `11`: 516
- `01`: 8
- `10`: 5
- **Correlated outcomes:** 1011/1024 = **98.7%**

## Takeaway
Raw fidelity 98.7% on first hardware run with no mitigation. Errors come from gate noise, decoherence, and readout error. Phase 4 will show how to recover most of these via ZNE, PEC, and M3.

## CHSH Inequality

### Setup
- Bell state: |Φ+⟩ = (|00⟩ + |11⟩)/√2
- Alice's observables: A = Z, A' = X
- Bob's observables: B = (Z+X)/√2, B' = (Z−X)/√2
- CHSH formula: S = ⟨AB⟩ + ⟨AB'⟩ + ⟨A'B⟩ − ⟨A'B'⟩
- Classical bound: |S| ≤ 2
- Tsirelson (quantum) bound: |S| ≤ 2√2 ≈ 2.8284

### Simulator Result (StatevectorEstimator)
| Term | Value |
|---|---|
| E(A,B)   | +0.7071 |
| E(A,B')  | +0.7071 |
| E(A',B)  | +0.7071 |
| E(A',B') | -0.7071 |
| **S**    | **2.8284** |

Saturates Tsirelson bound exactly (machine precision). Confirms correctness of observable construction and circuit.

### Hardware Result (ibm_marrakesh, Heron r2, 156 qubits)
- Job ID: `d7vcpofmrars73d827b0`
- Date: 2026-05-09
- Precision target: 0.02
- Optimization level: 3

| Term | Value |
|---|---|
| E(A,B)   | +0.6846 |
| E(A,B')  | +0.6723 |
| E(A',B)  | +0.7034 |
| E(A',B') | -0.6993 |
| **S**    | **2.7596** |

### Analysis
- **S > 2:** Classical local-realism bound violated by 38%. Quantum non-locality demonstrated.
- **S / 2√2 = 0.976:** Achieved 97.6% of the Tsirelson bound on real hardware.
- **Gap from ideal (0.069):** Attributed to two-qubit gate error (~0.3–0.5% per ECR), readout error (~1–2% per qubit), and decoherence during the measurement basis rotation.
- Per-correlation fidelity averages ~97.2% across the four terms.

### Reproducibility
- Code: `src/quantumforge/chsh.py` (simulator), `src/quantumforge/chsh_hardware.py` (hardware)
- Qiskit version: <run `pip show qiskit | grep Version` and paste here>
- qiskit-ibm-runtime version: <run `pip show qiskit-ibm-runtime | grep Version` and paste here>