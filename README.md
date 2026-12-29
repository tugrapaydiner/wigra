# WIGRA

**Write-Interference-Guided Rank Allocation** gives recurrent memory heads a
shared pool of low-rank factors. At each write, WIGRA estimates how much
information each head would lose by dropping a factor. Heads with higher
estimated loss can keep more of the pool.

## Quick start

Install from the repository root with `python -m pip install .`. The CPU
extension requires Python 3.10+ and a C++20 compiler with `_Float16` support.

```python
import numpy as np
from wigra import memory

# Two heads share three rank slots and two 4-byte counters.
state = memory(heads=2, key_dim=2, value_dim=2, budget=56)
keys = np.array([[[1, 0], [1, 0]], [[1, 0], [0, 1]]], dtype=np.float32)
gates = np.ones((2, 2), dtype=np.float32)
reads, ranks, loss = state.run(keys, keys, keys, gates, gates, trace=True)
print(ranks.tolist())  # [[1, 1], [1, 2]]
```

`run(q, k, v, alpha, beta)` takes vectors shaped `(time, heads, width)` and
gates shaped `(time, heads)`. Each read includes the current write before
compression. State persists between calls. Use `reset()` for a new sequence.

The byte budget covers stored factors and rank counters. Temporary buffers
and configuration are reported separately by `workspace_bytes` and
`config_bytes`. WIGRA is experimental. A lower estimated loss does not
guarantee better recall or faster inference.
