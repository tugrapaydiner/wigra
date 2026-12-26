# WIGRA

Write-Interference-Guided Rank Allocation for gated delta recurrent memory.
Each head estimates the loss of absorbing its next write. Heads compete for a
fixed number of factor columns using those estimates.

[Derivation and causal bounds](THEORY.md) · [NumPy reference](wigra/reference.py)

The local spectral oracle measures the cost of a rank decision on the same
incoming state. Its bound does not imply a recall or throughput advantage.
