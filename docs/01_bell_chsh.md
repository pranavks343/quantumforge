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
