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
state = memory(8, 64, 96, budget=32 * 1024, bits=16, max_products=180_000)
y, ranks, forecast = state.run(q, k, v, gate, gate, trace=True)
print(state.state_bytes, state.workspace_bytes, state.config_bytes)
```

The byte budget covers persistent stream state. The optional
`max_products` cap covers scalar multiplications and divisions per
layer and token using the [analytical envelope](wigra/budget.py). Workspace and static configuration
are reported separately. A call advances one stream by a chunk. Use `reset()`
between unrelated streams. The default result omits traces. `state.affine(q,
k, v, decay, left, right)` accepts per-key-channel transitions. Gates for
`run` have shape `[time, heads]`. All other inputs have shape
`[time, heads, feature]`. Use contiguous FP32 arrays to avoid input copies.

The `fixed` policy disables rank transfers, `spectral` applies fixed-quota
spectral truncation, `write_energy` replaces the admission score with write
energy and `no_rotation` permits only coordinate removals. The FP64 oracle
in `wigra.reference` allocates globally by singular values.

## Recurrent checkpoint

[RWKV-7 G1n 1.5B](https://huggingface.co/RWKV/RWKV7-G1n-1.5B-20261212)
has a matrix recurrence in every layer. The CPU implementation uses its
published equations and checkpoint projections. All 24 layers advance from
empty state. The affine transition below uses the key-by-value convention.

$$
S_t=(\mathrm{diag}(d_t)+l_t r_t^\top) S_{t-1}+k_t v_t^\top.
$$

The [training pass](bench/calibrate.py) estimates the diagonal of the
discounted read sensitivity on eight WikiText-2 training articles. It weights
read variance by squared gate, GroupNorm gain and output projection norm.
A [second pass](bench/quota.py) uses six other training articles to fit a
strong static competitor, minimizing interpolated per-head read errors under
the same rank constraint by dynamic programming. Both passes see dense
training trajectories only.

A fixed value subspace protects high-energy read directions. In the
complement, the conditional policy uses the [forecast](bench/forecast.py)
of future read sensitivity to price each rank transfer. Its seven features
use the current projections, gate and untruncated read. The NumPy
[replication](bench/replica.py) uses a separate Householder implementation,
batched eigensolvers, FP64 accumulation and a heap of feasible removals.
It shares checkpoint projections and calibration data with the native code.
Low-bit rounding can cause different trajectories.

The checkpoint implementation reuses temporary storage across compatible
layers run in sequence. Each layer retains its own weights and packed state.
For the stack use `model.workspace_bytes` to count each shared buffer once.

[Counterfactual replay](bench/replay.py) compares the impact of different
decisions at the same incoming state. Future read vectors are available
only to the offline scorer. It charges the quantization of each candidate
and solves an exact hindsight allocation over the same actions.

The optional quota prior multiplies both marginal costs for head $h$ by
$(r_h^*+0.5)/(r_h+0.5)$, where $r_h^*$ is its fitted quota and $r_h$ its
incoming rank. This permits transfers while discouraging large deviations
from the fitted profile.

## NVIDIA Nemotron 3.5 Bolt E2B

The [Bolt adapter](wigra/bolt.py) runs the BF16 text tower with the stock
Transformers weights. This model uses sliding attention and shared global
KV. Here WIGRA prices writes to a completed prefix at the prefill boundary.
The local windows and the continuation remain exact. Report global prefix,
total retained state and peak process memory separately. Prefill is dense.

The [direction allocator](wigra/directions.py) trades the number of active
basis directions against coefficient precision. Each source receives a
protected share in `guarded`, then competes for the remaining bits. The
`quota` variant fixes the total bits per matrix and reallocates within it.
The `directguard` path evaluates attention with packed factors and a
transformed probability vector. It can give different logits from
reconstruction followed by BF16 scaled dot-product attention.

The comparisons include adaptations of [KIVI](https://arxiv.org/abs/2402.02750),
[TurboQuant-MSE](https://arxiv.org/abs/2504.19874),
[SnapKV](https://arxiv.org/abs/2404.14469),
[StreamingLLM](https://arxiv.org/abs/2309.17453),
[RDKV](https://arxiv.org/abs/2605.08317) and
[KV-COBRA](https://arxiv.org/abs/2609.24298).
All run in the same checkpoint and prompt harness. The code uses its own
CPU packing and kernels. The [derivation](THEORY.md) specifies the
forecasts, approximations and accounting conventions.

## Reproduction

Use a fresh environment from the repository root. Set `DATA` to a directory
outside the checkout. The asset loader checks pinned revisions and SHA-256
digests. Checkpoint and dataset terms apply at their respective sources.

```sh
export CC=gcc CXX=g++ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r bench/requirements.txt
WIGRA_NATIVE=1 python -m pip install -e . --no-build-isolation
python -m bench.assets "$DATA" rwkv wiki
python -m bench.calibrate "$DATA" "$DATA/calibration.npz"
python -m bench.quota "$DATA" "$DATA/calibration.npz" "$DATA/quotas.npz"
python -m bench.forecast "$DATA" "$DATA/forecast.npz"
python -m bench.quota "$DATA" "$DATA/calibration.npz" "$DATA/quotas-16-compact.npz" \
  --compact --core 16
python -m bench.recurrent "$DATA" "$DATA/scores.csv" --split validation \
  --length 512 --budget 2304 --compact \
  --methods dense fixed tuned anchored weighted16 branch16 adaptive16 causal16
```

For the global cache comparison, fit the transforms and downstream costs
on the training split. Use a new destination for each evaluation.

```sh
python -m bench.assets "$DATA" bolt wiki squad
python -m bench.transform "$DATA" "$DATA/transform.pt" --threads 2
python -m bench.response "$DATA" "$DATA/response.pt" --threads 2
python -m bench.transform "$DATA" "$DATA/cobra.pt" --svd --threads 2
python -m bench.bolt_eval "$DATA" "$DATA/bolt.csv" --split validation \
  --tasks wiki --length 1024 --tail 64 --bits 3.125 --threads 2 \
  --methods guarded directguard guardrate guardstatic quota cobra rdkv kivi32
```

Compare results by article and method. Numerical results can depend on CPU
vector instructions and library versions.
