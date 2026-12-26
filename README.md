# WIGRA

Write-Interference-Guided Rank Allocation for gated delta recurrent memory.
Each head estimates the loss of absorbing its next write. Heads compete for a
fixed number of factor columns using those estimates.

[Derivation and causal bounds](THEORY.md) · [NumPy reference](wigra/reference.py)

The local spectral oracle measures the cost of a rank decision on the same
incoming state. Its bound does not imply a recall or throughput advantage.

## CPU inference

Use Python 3.10+, GCC 13+ with `_Float16` support and system LP64 LAPACK.
On Linux, build locally with `CC=gcc CXX=g++ WIGRA_NATIVE=1 python -m pip install .`.
Omit `WIGRA_NATIVE` for portable CPU flags.

```python
import numpy as np
from wigra import memory

rng = np.random.default_rng(7)
k = rng.standard_normal((256, 8, 64), dtype=np.float32)
k /= np.linalg.norm(k, axis=-1, keepdims=True)
v = rng.standard_normal((256, 8, 96), dtype=np.float32)
q = np.roll(k, 1, axis=0)
q[0] = 0
gate = np.ones((256, 8), np.float32)
state = memory(8, 64, 96, budget=32 * 1024, bits=16)
y, ranks, forecast = state.run(q, k, v, gate, gate, trace=True)
print(state.state_bytes, state.workspace_bytes, state.config_bytes)
```

The budget covers persistent stream state. Workspace and static configuration
are reported separately. A call advances one stream by a chunk. Use `reset()`
between unrelated streams. The default result omits traces. `state.affine(q,
k, v, decay, left, right)` accepts per-key-channel transitions. Gates for
`run` have shape `[time, heads]`. All other inputs have shape
`[time, heads, feature]`. Use contiguous FP32 arrays to avoid input copies.

The `fixed` policy disables rank transfers, `spectral` applies fixed-quota
spectral truncation, `write_energy` replaces the admission score with write
energy and `no_rotation` permits only coordinate removals. The FP64 oracle
in `wigra.reference` allocates globally by singular values.
