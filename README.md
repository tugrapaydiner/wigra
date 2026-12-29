# WIGRA

Write-Interference-Guided Rank Allocation for gated delta recurrent memory.
Each head estimates the loss of absorbing its next write. Heads compete for a
fixed number of factor columns using those estimates.

[Derivation and causal bounds](THEORY.md) · [NumPy reference](wigra/reference.py)
· [Verify results](#verify-the-results) · [Looped decoding](#depth-experiment)
· [Reproduce the experiments](#reproduction)
· [C4 recurrence study](#prospective-rank-allocation-on-c4)
· [C4 cache study](#c4-test-of-the-bolt-global-cache)

The local spectral oracle measures the cost of a rank decision on the same
incoming state. Its bound does not imply a recall or throughput advantage.

## Results

**The joint superiority hypothesis was refuted.** Explicit sign lookup
beat WIGRA on the primary streams. In RWKV-7 the leading control used
the same transfers without live sensitivity prediction. The simultaneous
upper limit ruled out the proposed 0.5% perplexity reduction.

The [primary plan](bench/protocol.json) fixes five endpoints and 70
paired contrasts. Each row uses the best observed eligible control.
The interval bounds the advantage over the strongest control, allowing
its identity to vary. Higher effects favor WIGRA.

| Primary endpoint | WIGRA | Leading control | Effect [95% family interval] | Decision | Time ratio |
| --- | ---: | ---: | ---: | --- | ---: |
| [Stream recall](results/stream_primary.csv) | 65.87% | `hamming1` 99.79% | −33.91 [−37.24, −27.17] | Refuted | 11.147× |
| [RWKV perplexity](results/rwkv_primary.csv) | 9.4310 | `adaptive16` 9.4368 | +0.061 [−0.279, 0.401] | Refuted | 1.020× |
| [RWKV code recall](results/rwkv_ledger.csv) | 76.35% | `branch24` 80.52% | −4.17 [−19.27, 12.19] | Unresolved | 0.994× |
| [Bolt KL](results/bolt_primary.csv) | 0.005695 | `guardrate` 0.005783 | −0.202 [−23.398, 0.258] | Unresolved | 0.996× |
| [Bolt record recall](results/bolt_recall.csv) | 60.31% | `kivi32` 66.88% | −6.56 [−27.52, 17.19] | Unresolved | 1.069× |

Recall effects are percentage points with a one-point target.
Perplexity effects are relative percent reductions with a 0.5% target.
KL scores are in nats per token. KL effects are in millinats after
deducting the 5% target, so a positive lower limit would clear it.
Coverage for unbounded losses is approximate. The time ratio divides
the median cost per response token by that of the named control.
Three rows met the 1.05× service limit. None cleared both targets.
The stream took 388.33 µs per token against 34.84 µs for Hamming lookup.
On Bolt, guarded allocation took 880.97 ms per token against 824.11 ms for KIVI-32.

**What transfer achieves.** On [1,536 fresh paired seeds](results/load_replication.csv),
four-bit WIGRA gained +3.29 [2.70, 3.84] percentage points
over fixed rank under uneven load and −0.15 [−0.72, 0.42] under
balanced load. The interaction was +3.44 [2.28, 4.57]. The
uneven gain over a moving write-energy policy was −0.22 [−0.79, 0.35].
These 99% simultaneous intervals support moving capacity selectively
and rule out a one-point gain from the admission score in that setting.
The choice of read rule also matters. In a separate [stress test](results/robustness.csv)
at radius 0.2, Hamming accuracy went from 99.79% under random perturbations to 1.54% surviving a targeted perturbation.
Survival under one attack is an upper bound on worst-case accuracy.

In [4,096-token record lookup](results/bolt_long.csv), `guarded`
answered 108 of 108 single writes and 28 of 108 replacements correctly
among 26 letters. Dense attention scored 108 and 26. Full-vocabulary
argmax takes the first token ID in a tie. Choice scoring takes the first
letter alphabetically. Replaying the three rows where the full count
exceeded the restricted count confirmed exact ties in all three.

### What the forecast changed

The live model predicted [log sensitivity](results/forecast.csv) more
accurately on 60 of 60 WikiText articles. It changed 3,639 of
4,860 [replayed choices](results/replay.csv) relative to static pricing.
With the incoming state fixed, it lowered future read loss on
36 articles. The average benefit on that loss remains uncertain.

| Reduction in loss (%) | Pooled | Equal weight per article |
| --- | ---: | ---: |
| Squared error in log sensitivity | +18.82 [17.85, 19.72] | +18.61 [17.73, 19.50] |
| Future read loss | +2.76 [−3.73, 9.37] | +1.19 [−1.94, 4.58] |

Layer 19 accounts for 98.27% of the reference read loss.
The [exploratory intervals](#forecast-accuracy-and-action-quality)
group writes by article and use a 95% family level across ten estimates.

When each head price can move by 5% independently, 1,069 of
4,860 packed choices [remain optimal](results/stability.csv) for every
permitted change. Summing the worst excess cost of keeping each choice
gives 0.492% of the summed nominal optimum.
Many choices can change at small cost. This sensitivity calculation gives
no bound on actual forecast errors.

In a [WikiText follow-up](results/pivot_ledger.csv), increasing the
search to eight rotations and refitting the quotas raised RWKV-7
code recall from 733 to 804 of 960. The pointwise 95% interval for
the increase was [−1.92, 15.61] percentage points. Fixed ranks with the same
search recovered 806 codes. These scores leave the role of live
pricing unresolved.

### Follow-ups on held-out books

Each follow-up uses the same 100 PG-19 books, scored after fixing its
own plan. The RWKV-7 variant permits eight rotations per write. The
Bolt variant refines integer codes using token sensitivity.

| Follow-up | WIGRA | Leading control | Effect [99% family interval] | Decision | Time ratio |
| --- | ---: | ---: | ---: | --- | ---: |
| [RWKV perplexity](results/pivot_pg.csv) | 14.8984 | `adaptive16x8` 14.9059 | +0.051 [−0.144, 0.245] | Refuted | 1.011× |
| [Bolt KL](results/shape_pg.csv) | 0.008009 | `shapequota` 0.007497 | −0.887 [−3.452, 0.810] | Unresolved | 0.994× |

The same Bolt family also tests a decrease in next-token loss from
switching from `guarded` to `kivi64`. The estimate in millinats per
token is +28.032 [−26.049, 81.868] against a zero margin. The separate families do not
have a pooled confidence guarantee.

The [allocation analysis](#which-intervention-accounts-for-the-gain)
measures how much the live forecast added after moving capacity was
already allowed. Reductions are in millinats per token. The intervals
belong to a separate 99% family of ten book comparisons.

| Loss | Full change | Forecast alone |
| --- | ---: | ---: |
| [RWKV-7 NLL](results/rwkv_pg.csv) | +5.051 [1.614, 8.487] | +1.014 [−1.336, 3.364] |
| [Bolt KL](results/bolt_pg.csv) | +0.601 [−2.270, 3.283] | −0.596 [−2.437, 1.000] |

The full change starts from `weighted16` or `fixedquota` and ends at
`causal16` or `guarded`. The last step alone starts from `adaptive16`
or `guardrate`. Effects depend on the order of the changes.

On RWKV-7, permitting transfers from fitted fixed widths reduced
perplexity by 0.387% [0.097, 0.677].
Adding the live forecast gave a further estimated 0.101%
[−0.134, 0.336]. For both
models the direct comparison between the earlier changes together
and the forecast remains unresolved.

In the [NumPy replay](results/pivot_replica.csv) of 12 books, the
eight-rotation policy lost 34.42 millinats per token against its fixed-rank
control. The [native implementation](results/pivot_pg.csv) lost
0.77 on those books. The sizes of these effects did not replicate.
[Matching projection order](#does-the-order-of-the-projection-matter)
reduced the discrepancy. Its live advantage was 0.046 millinats.
On 32 books the [Bolt implementations](results/bolt_replica.csv)
matched all rank and bit totals. Their KL scores still differed.
The [component replay](#separating-one-step-errors-from-accumulated-errors)
isolates how numerical differences propagate in RWKV-7.

### Replication on scientific papers

On [397 QASPER papers](results/paper_bolt.csv), the live forecast
competes with a policy that can also move capacity, `adaptive16` for
RWKV or `guardrate` for Bolt. Each result is a paired mean and an
approximate 99% family interval in millinats per token.

| Forecast effect | Native | NumPy | Native minus NumPy, unadjusted |
| --- | ---: | ---: | ---: |
| RWKV-7 | −1.144 [−2.309, 0.021] | −5.845 [−23.971, 7.969] | +4.700 [−9.305, 23.032] |
| Bolt | −0.454 [−0.810, −0.151] | −0.438 [−0.712, −0.182] | −0.017 [−0.282, 0.236] |

RWKV reports the reduction in next-token loss, with a target of
5.013 millinats. Bolt deducts its
5% divergence target before reporting the difference. Interactions use
the unadjusted reductions. The seventh contrast in this family measures
the loss reduction from using KIVI-64 in place of guarded allocation on
Bolt. It was −34.024 [−57.639, −10.408] millinats. Guarded allocation had
lower next-token loss than KIVI-64. The intervals rule out the target
for the live forecast on Bolt and on native RWKV. The NumPy RWKV
comparison remains unresolved.

On a [derived reading task](results/paper_qa.csv), always answering Yes
gets 42/58. With cited paragraphs present, dense Bolt
scored 36/58 and guarded allocation scored
38/58. Replacing the evidence with equal-length
text from the same paper gave 27/58 and
26/58. For guarded allocation, the estimated
benefits of the cited text were +20.7 [−5.5, 48.4]
percentage points in accuracy and +2.633 [0.740, 4.527]
nats in binary loss reduction. These intervals use a separate 99% family
of ten comparisons. See the [selection rules](#transfer-to-scientific-papers)
for the limitations of this intervention.

### CPU inference and storage

| Model and policy | State MiB | Shared MiB | Peak GiB | Requests | Step ms | Service ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RWKV-7 `dense` | 12.375 | 0.000 | 3.116 | — | 187.92 | 438.28 |
| RWKV-7 `causal16` | 2.062 | 2.139 | 3.074 | 1 | 187.27 | 457.16 |
| Bolt `dense` | 12.410 | 0.000 | 5.075 | — | 317.43 | 823.14 |
| Bolt `guarded` | 7.582 | 12.017 | 5.127 | 3 | 376.48 | 880.97 |

Both models retained less state per request. For Bolt the cost of
the shared tables outweighed those savings for one or two requests.
Bolt’s peak process memory also rose relative to dense decoding.

State includes RWKV token shifts or Bolt local windows and the
reserved continuation. Shared counts additional numerical tables.
Requests is the first number of equal-sized states for which storage
savings cover the shared cost. Peak is process RSS in a fresh run.
Step is median single-token time. Service amortizes prefill and
encoding over 24 sequential tokens. The isolated CPU trials use four threads,
512 prompt tokens for RWKV-7 and 1,024 for Bolt. They establish no
GPU or batching result.

Five quality and diagnostic runs resumed after interruption on the
same CPU model. The 94 overlapping rows matched on every field apart
from run times. All latency and peak memory trials started afresh.

The [main archive](results) contains 122,358 observations in 68 tables,
a [recomputed summary](results/summary.json) and [input revisions,
measurement sources and digests](results/manifest.json). The independent
implementations share inputs and CPU architecture. External replication
remains open.

## Verify the results

To recompute the reported statistics from all **86 tables**, use a fresh
checkout and Python 3.12. This check requires no model weights or compiler.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 pyarrow==27.0.0
OPENBLAS_NUM_THREADS=1 python -m bench.archive results --complete
```

The [checker](bench/archive.py) covers the 68 main tables plus
[recurrent drift](results/numerics), [projection order](results/projection),
[CPU builds](results/portable), [looped depth](results/depth),
[depth selection](results/routing),
[order sensitivity](results/interleaving),
[predicted gains](results/benefit), [paired reads](results/paired) and
[cache implementation sensitivity](results/precision).
It rejects unlisted data tables and
inconsistent digests for shared fits. Use `--history` in a full Git clone
to check the recorded revisions. Omit `--complete` to check only the main
comparison. [Rerunning inference](#reproduction) requires the original inputs.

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
discounted read sensitivity on eight passages from seven WikiText-2
training articles. It weights read variance by squared gate, GroupNorm
gain and output projection norm.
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

### Equilibrated recurrent states

[Key equilibration](wigra_affine.py) changes the coordinates in which
the core and residual factors are rounded. The inverse change on reads
and the transported loss metric preserve the unrounded recurrence and
rank prices. A [rounding bound](THEORY.md#equilibrating-the-key-coordinates)
gives a fourth-root scaling rule. The published primary comparisons use
the original coordinates.

After fitting the RWKV calibration and compact eight-rotation quotas
below, collect the row energies on the same eight training passages.

```sh
export DATA
python -m bench.equilibrate "$DATA" "$DATA/energy.npz"
```

The following factory uses those quotas as a soft prior, with a ceiling
of 2,304 state bytes and 65,536 products per head pooled over a layer.
Pass it to `RWKV7` or to `model.set_memory`. For a fixed-rank control,
set `fixed=True` and `anchor=0`.

```python
import os
from pathlib import Path

import numpy as np
from bench.recurrent import calibration
from wigra_affine import EquilibratedMemory, key_scale

data = Path(os.environ["DATA"])
stats, quotas = calibration(data, ["adaptive16x8"], compact=True)
with np.load(data / "energy.npz") as table:
    scale = key_scale(table["power"])

def equilibrated(i):
    return EquilibratedMemory(
        stats["heads"][i], 16, scale[i], stats["full"][i],
        budget=32 * 2304, max_products=32 * 65536, floor=5, cap=48,
        pivots=8, quotas=quotas["2304_16x8"][i], anchor=1,
    )
```

### Centered recurrent states

RWKV-7 normalizes each head after reading its state. A change that adds
the same number to every channel disappears at this step. The
[centered memory](wigra_affine.py) removes that direction before packing,
leaving 63 value coordinates per head. The value bonus still uses the
original input. The [derivation and cost table](THEORY.md#removing-an-unobservable-value-direction)
give the exact equivalence before rounding, a conditional spectral
bound and the limits of this argument for other read rules.

After fitting `calibration.npz` and `energy.npz`, run

```sh
python -m bench.center "$DATA" "$DATA/center.npz" --core 16
```

The [fit](bench/center.py) uses WikiText-2 training articles only.
It estimates the read cost of changing each head's rank and fits a
fixed quota under the same cap. Use a separate output file for each
choice of `--core` (4, 8, 12, 16, 20 or 24). For example, compare two reads
from empty state with the 16-direction fit.

```python
import os
from pathlib import Path

import numpy as np
from bench.assets import RWKV
from bench.center import factory
from wigra.rwkv import RWKV7

data = Path(os.environ["DATA"])
with np.load(data / "center.npz") as source:
    stats = dict(source)

model = RWKV7(data / RWKV, factory(stats))
ids = [0] + model.tokenizer.encode("The map of the old harbor")
read = model.hidden(ids)
print(model.memory[0].state_bytes, model.memory[0].products)
model.set_memory(factory(stats, policy="fixed"))
control = model.hidden(ids)
```

The default `calibrated` policy updates the rank allocation after
each write, using the fit to rescale predicted costs. `raw` keeps
the quota prior and removes the rescaling. `isotropic` keeps both
but substitutes a uniform read metric in the original key coordinates.
`fixed` holds the fitted quota limits constant and `equal` divides
the same pool as evenly as possible. Use `policy="rebase"` for a
one-write FastRebase adaptation with the same fixed quotas and centered
coordinates. It replaces plane rotations with a weighted ridge solve.
The [product check](THEORY.md#charging-the-one-write-graph-solve)
includes the Gram matrix, Cholesky factorization, solves and packing
at each head's rank limit. It rejects a profile that exceeds the cap.

To compare a new write with a vulnerable resident direction, use
the [two-direction solver](wigra_ritz.h) with the same fitted prices,
quotas, packed state and coordinate transforms.

```python
for policy in ("calibrated", "fixed", "graph", "energy"):
    model.set_memory(factory(stats, policy, ritz=True))
    output = model.hidden(ids)
    cell = model.memory[0]
    print(policy, cell.state_bytes, cell.config_bytes, cell.products)
```

Here `fixed` retains the two-direction search and holds ranks to the
fitted limits. `graph` holds those limits and removes the resident
candidate. `energy` retains transfers and replaces the admission price
with the write energy. The [causal bounds](THEORY.md#two-candidate-directions-for-the-next-write)
apply to the current unrounded cut. The implementation checks an
arithmetic ceiling over all feasible allocations, including cold heads.
These variants are separate from the primary comparisons above.

The solver [stores pending cuts](THEORY.md#a-bounded-second-removal-price)
in the old packed rows after decoding each head. For 32 heads, four
protected directions and 495 residual slots, the shared numerical workspace
including coordinate transforms falls from 444,624 to 412,416 bytes
on the Linux x86-64 build. The packed state remains 73,677 bytes per
layer. Use `cell.workspace_bytes` to inspect the current layout.
The C4 quality and service revisions retain the earlier layout.
To reproduce the previous workspace size use revision
`dd1c1dd2eed6480324fe28706419e194d14ef3e412cd7386a380ae82f11de959`.

To refine both removal directions, set `iterations=3` on `RitzMemory`.
The [work check](THEORY.md#refining-the-removal-subspace-within-a-work-limit)
sums the charges at the incoming ranks before each layer update.
If three iterations would exceed the layer budget, the solver uses
one iteration for every head. The original default is one iteration.

```python
from bench.center import BUDGET, PRODUCTS, layout, relative
from wigra_affine import RitzMemory

core = int(stats["core"])
_, _, floor = layout(core)
price = np.sqrt(relative(stats["slope"]) / relative(stats["price"]))

def refined(i):
    return RitzMemory(
        stats["basis"][i], core, stats["key"][i],
        stats["metric"][i], stats["value"][i],
        budget=BUDGET, max_products=PRODUCTS,
        quotas=stats["quotas"][i], floor=floor, weights=price[i],
        iterations=3,
    )

model.set_memory(refined)
output = model.hidden(ids)
```

The [ReBasis](https://arxiv.org/abs/2612.27979) control uses the same
constructor with `fixed=True`, `graph=True`, `anchor=0` and no weights.
Replace the metric with `np.ones((32, 64))`. This applies three inverse
iterations to the write coordinate alone. The implementation adapts the
removal rule to the value side of a packed RWKV state and compresses
the prompt from the first token.

For an alternative that can remove two weak resident directions,
pass `pivoted=True` to `RitzMemory`. It chooses a diagonal pivot on
the inverse Gram matrix, then another after subtracting the first
column's contribution. If the allocator chooses one removal, the
write direction still competes with the weakest direction of the
pair. This option works with either iteration count and with fixed or
movable rank limits. It is incompatible with `graph=True`.

The [second price bound](THEORY.md#a-bounded-second-removal-price)
does not assume the write has any overlap with the two weakest
directions. The bound concerns the current regularized projection.
The default solver and the predeclared C4 comparisons keep their
original choice of directions.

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

### Trellis coding at the prefill boundary

The [circular codec](wigra_trellis) encodes each active direction with
one to six bits per token and a shared row scale. Its [path bound](THEORY.md#circular-codes-for-feature-directions)
separates optimization of a code at a given scale from the forecast
used to allocate rank. The results above use the earlier codecs.

Run this example after fitting the Bolt transforms and responses below.
The first call to `gains` estimates a reusable curve on synthetic Gaussian
data. It is independent of the prompt. Both encoders reject packets that
exceed either the global byte cap or the encoding product allowance.

```python
import os
from pathlib import Path

import torch
from bench.assets import BOLT
from bench.tasks import wiki
from wigra.bolt import Cursor, Prefix, load, prefill
from wigra_trellis.attention import gains, project
from wigra_trellis.seal import seal

root = Path(os.environ["DATA"])
model, tokenizer = load(root / BOLT)
example = next(wiki(root, tokenizer, "train", 1024, 1, 64))
dense, queries = prefill(model, example.prefix, observe=8)
frame = torch.load(root / "transform.pt", weights_only=True)
for key, response in torch.load(root / "response.pt", weights_only=True).items():
    frame[key]["weight"] = response

gains(1024)
limits = dict(budget=1_228_800, max_products=16 * 1024 * 512**2)
packed = project(dense.global_kv.pairs, queries, frame, **limits)
control = seal(dense.global_kv.pairs, **limits)
prompt = Prefix(dense.length, dense.local, packed)
hidden = Cursor(prompt, 64).hidden(model, example.suffixes[0])
print(packed.nbytes, packed.work, control.nbytes, control.work)
```

For the same code family, set `policy="static"` for widths fitted before
the prompt, `"energy"` for current unweighted costs, `"prior"` for the
calibrated cost of this write or `"causal"` to update the price from
observed queries. The default protects 90% of the total plane capacity
in equal shares across fields. `direct=True` on the compressed `Prefix`
moves two transforms to the consumer side. It decodes coefficients on
each call. The [SealKV](https://arxiv.org/abs/2612.02036) CPU control
uses the same search across channels, with four exact sinks and block
means. It uses ordinary reconstruction.

The product cap excludes training, the reusable gain curve, dense prefill
and the consumer. `work` also reports path additions, a comparison bound
and the product allowance for reconstructing all fields once. These
counts do not equal elapsed time. The retained payload excludes shared
transforms, temporary arrays and Python objects. In a serving application
release the dense global prefix and probes after encoding.

For an offline [optimality interval](THEORY.md#certifying-the-allocation-at-fitted-scales)
on this prefix, keep the same inputs and run

```python
from wigra_trellis.attention import audit

best, deployed = audit(dense.global_kv.pairs, queries, frame, **limits)
print(best.lower, best.upper, deployed)
```

The first two numbers enclose the least weighted squared error of any
admissible circular code at the encoder's per-width scales. The last
pair encloses the error of the online plan. The search uses no suffix.
Its cost is separate from inference. The intervals concern transformed
coefficients and do not bound recall or logits.

### Balance rank and token precision

The [balanced encoder](wigra_trellis/balance.py) scales tokens before
trellis coding. This lets a direction spend more precision on some
positions without assigning a separate width to every coefficient.
The scale array takes space away from the code itself. The allocator
updates both the scales and the active rank under the reduced cap.

After fitting `transform.pt` and `response.pt`, estimate the [directional
KL metric](THEORY.md#calibrating-a-directional-kl-forecast) on the
training split. The fit differentiates through continuations with all
model weights frozen. It needs no labeled answers.

```sh
python -m bench.curvature "$DATA" "$DATA/curvature.pt"
```

Continue the trellis example above to compare two encoders with the
same calibration, byte budget and product limit.

```python
from wigra_trellis.balance import balance

fit = torch.load(root / "curvature.pt", weights_only=True)
plain = project(dense.global_kv.pairs, queries, fit, **limits)
balanced = balance(dense.global_kv.pairs, queries, fit, **limits)
for cache in (plain, balanced):
    print(cache.nbytes, cache.ranks(), cache.work.products)
```

The default `causal` policy uses both direction and position estimates.
`pooled` preserves the directional prices and averages away differences
between positions. `prior` removes the probe dependence. `constant` pays
for the same FP16 scales and sets them to one. The [gain update and
lower bound](THEORY.md#trading-precision-between-tokens-and-directions)
refer to the estimated distortion. Accuracy and service latency need
separate measurements.

### What if the next read is unknown?

The [finite oracle](bench/price_oracle.py) keeps the same feasible plans
for every possible request. It computes the minimum worst-case regret
when the allocator must choose one plan or can randomize before the
request is revealed. It also measures how well a single price for each
field can represent losses that depend jointly on keys and values.

In this example, each read favors a different key label. A fixed plan
loses one unit in the worst case. Randomizing halves the worst expected
loss when the reader cannot see the draw. The arrays have axes
`(source, field, label)` for plane counts and
`(read, source, key label, value label)` for losses.

```python
import numpy as np
from bench.price_oracle import Library

plans = Library(np.ones((1, 2, 2), dtype=int), capacity=2)
losses = np.array([[[[0., 0.], [1., 1.]]], [[[1., 1.], [0., 0.]]]])
mix, randomized = plans.randomized(losses)
prices, separate = plans.solve(losses)
print(plans.pure(losses), randomized.lower, randomized.upper)
print(plans.joint(losses), separate.lower, separate.upper)
plans.verify_mixture(losses, mix)
plans.verify(losses, prices)
```

The [bounds and proof](THEORY.md#a-hidden-read-and-the-limits-of-separate-prices)
distinguish the cost of hiding a request from the cost of pricing two
interacting fields separately. The price bounds allow arbitrary common
surcharges on the feasible plans. The solver uses SciPy. The independent
certificate checks use NumPy and integer arithmetic. These are offline
comparisons with access to the finite loss table.

### How much can one shared value change the reads?

Bolt reuses the same value across multiple attention readers. Allowing
each reader to choose a different adversarial value can double the
worst total squared read error. The [shared-value bound](THEORY.md#future-values-shared-across-attention-readers)
accounts for that constraint. With at most as many appended tokens
as value coordinates, the first upper bound is within a factor of
$4/3$ of the worst case. A refinement returns an explicit gap and
a feasible set of value directions.

Continue the balanced encoder example. Replay the last eight
post-rotation queries and keys as a hypothetical suffix. Give each
new value a norm limit equal to the largest observed prefix norm.
These choices use only the prefix. They describe a stress scenario,
with no claim about future key positions or model outputs.

```python
import numpy as np
from bench.shared_suffix import bound, causal_rows

prefix = dense.global_kv.read(4).double().numpy()
decoded = balanced.read(4).double().numpy()
q = queries[4].double().numpy()
keys = prefix[0, -len(q):]
radius = np.linalg.norm(prefix[1], axis=1).max()
a, b = causal_rows(q, prefix, decoded, keys, radius)
risk = bound(a, b, sweeps=48)
print(risk.lower, risk.upper, risk.grouped, risk.separate)
print(np.square(a + b @ risk.witness).sum())
```

The final line reproduces the lower endpoint. For each source, form
a menu of pairs `(integer_charge, risk)` and call
[`allocate(menus, capacity)`](bench/shared_suffix.py) to minimize
the upper endpoint under a common charge limit. This offline procedure
requires generating the alternatives. It does not change the C4 protocol.

### Quantizing rotary key pairs

The [pair codec](wigra_pairs.py) adapts
[DEFECT](https://arxiv.org/abs/2612.22714) to Bolt's three shared
global sources. It quantizes normalized keys **before** rotary position
embedding. Each pair uses a shared two-dimensional codebook with a
width selected from 1, 2, 4 or 8 bits. The width depends on training
query energy and key distortion. At read time the decoder applies the
checkpoint's position transform at each original token index. It
restores the protected BF16 tokens directly.

Fit the [codebooks](bench/pairs.py) on the WikiText-2 training split.

```sh
python -m bench.pairs "$DATA" "$DATA/pairs.pt"
```

With the Bolt model and prompt from the trellis example, run

```python
from wigra_pairs import PairPlan, capture

books = torch.load(root / "pairs.pt", weights_only=True)
dense, _, keys = capture(model, example.prefix)
n = dense.length
plan = PairPlan(
    books, n, budget=1200 * n, max_products=16 * n * 512**2,
    key_bits=2.05, group=64, sinks=32, recent=40,
)
memory = plan.encode(model, dense.global_kv.pairs, keys)
prompt = Prefix(n, dense.local, memory)
print(memory.nbytes, plan.config_bytes, plan.products, plan.read_products)
```

The [allocation and byte accounting](THEORY.md#pair-codebooks-before-rotary-embedding)
cover the shared sources once each, including INT2 values, FP8 group
metadata and both uncompressed ends. Position ranges and key rates are
adapted to the global prefix budget. The CPU implementation reconstructs
the key and value arrays for attention. Comparisons here do not measure
the paper's paged GPU implementation.

### Looped decoding on a shared prefix

The [depth schedules](wigra/loop.py) follow the prelude, repeated core
and coda in [Grootendorst’s visual guide](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers).
They reuse frozen Bolt layers, including their original positional and
per-layer inputs. Dense prefill uses the complete checkpoint. During
continuation, only layers 0–14 write to the cursor. A token can revisit
the core without appending any KV rows.

* At 35 decoder calls, `fold` runs layers 0–19 once, 20–24 twice and
  30–34 once. `anchor` mixes the repeated core's output with its input
  using a [fitted channel gate](bench/anchor.py). Each uses 30 distinct
  layers. `stock` keeps all 35.
* At 40 calls, `repeat` runs the same core twice and keeps layers 25–34.
  `block` interpolates halfway after each core visit. `cycle` does so
  after each layer in each visit, following the substep idea of
  [Chen et al.](https://arxiv.org/abs/2605.23872v1).
* The paired orders `fold_pair`, `anchor_pair` and `pair` apply each
  layer twice in immediate succession. They match the calls and mixing
  costs of `fold`, `anchor` and `cycle`, respectively.

The [matched experiment](#depth-experiment) rejected both joint quality
targets. On natural text, repeated layers increased perplexity even
when they reused the same compressed prefix.

Use `wigra.loop.prime(model, cursor, ids)` for known continuation tokens
whose logits are unused. It stops after the last KV writer. Call
`wigra.loop.hidden(model, cursor, next_ids, "cycle")` for scored tokens.
Both operations advance the same bounded cursor. The [error analysis](THEORY.md#reusing-a-compressed-prefix-across-depth)
explains why two reads of one cache need not have independent errors.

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
python -m bench.calibrate "$DATA" "$DATA/calibration.npz" --threads 2
python -m bench.quota "$DATA" "$DATA/calibration.npz" "$DATA/quotas.npz" --threads 2
python -m bench.forecast "$DATA" "$DATA/forecast.npz" --threads 2
python -m bench.quota "$DATA" "$DATA/calibration.npz" "$DATA/quotas-16-compact.npz" \
  --compact --core 16 --threads 2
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

### C4 continuations and corrections

The [population builder](bench/population.py) fixes two new evaluation
samples from [English C4](https://huggingface.co/datasets/allenai/c4).
Run it after fetching both tokenizers with the asset commands above.
It downloads one validation shard and checks its digest, the selected
token arrays and the complete model inputs, queries and labels.

```sh
python -m bench.population "$DATA" "$DATA/population.npz"
python -m bench.population "$DATA" "$DATA/population.npz" --verify-only
```

The sampler visits documents in a fixed hash order. It takes at most
one per site group, defined by the last two DNS labels. This can group
unrelated sites under a shared suffix. A second hash assigns each group
to a task. A document is excluded if at least one fifth of its distinct
13-word sequences occur in the union of previously accepted windows,
using the first 2,048 normalized words. The design targets long documents
and cannot establish what either checkpoint saw during pretraining.

* **Continuations** use 192 documents. RWKV-7 predicts 512 tokens from
  a start token. Bolt reads a 1,024-token prompt and predicts 64 tokens
  after the first suffix input. This omits the target predicted by the
  last uncompressed prefill logit.
* **Corrections** use 128 other documents. Each [schedule](bench/corrections.py)
  writes 16 final values, eight of which replace earlier, different values.
  One replacement and one unchanged key are queried per quartile of final
  write order. Final labels are drawn independently with replacement. Each
  document contributes four probes of each type, with no repeated key.
  Bolt branches eight ways from one 2,048-token prefix. RWKV-7 starts
  from 512 tokens and receives the correct earlier answers in sequence.
  No record lies in the first 64 tokens or the last 512 (Bolt) or 96
  (RWKV-7) tokens of a prefix.

Comparisons pair methods within the same checkpoint and document.
The two tokenizers and read schedules differ. Treat each document as
one observation, including all its questions. These samples are separate
from the experiments reported above.

### Prospective rank allocation on C4

This is a new test of the centered recurrence. Its outcome cannot
change the decisions for the earlier experiments. We fixed the
following analysis before scoring either C4 sample.

Use the verified C4 population and the RWKV fits under [Reproduction](#reproduction).
Run the following from the repository root. Each CSV must have a new
destination. Export `OUT` as a directory outside the checkout.

```sh
python -m bench.equilibrate "$DATA" "$DATA/energy.npz"
python -m bench.stepquant "$DATA" "$DATA/stepquant.npz"
python -m bench.quota "$DATA" "$DATA/calibration.npz" \
  "$DATA/quotas-16-compactx8.npz" --compact --core 16 --pivots 8 --threads 2
python -m bench.center "$DATA" "$DATA/center4.npz" --core 4
for task in text records; do
  python -m bench.rwkv_retention "$DATA" "$DATA/center4.npz" "$task" \
    "$OUT/rwkv-$task.csv"
  python -m bench.rwkv_retention "$DATA" "$DATA/center4.npz" "$task" \
    "$OUT/replica-$task.csv" --replica
done
```

To recompute the quality comparison, pass all disjoint native score
files to the [validator](bench/retention_rows.py). It checks the
ordered population identifiers, the per-document probe schedule,
agreement with dense predictions, completeness and resource limits.

```python
import json
import os
from pathlib import Path

from bench.retention_rows import read
from bench.retention_stats import analyze
from bench.rwkv_retention import PLAN

root = Path(os.environ["OUT"])
inputs = [root / f"rwkv-{task}.csv" for task in ("text", "records")]
print(json.dumps(analyze(PLAN, read(PLAN, inputs)), indent=2, allow_nan=False))
```

The [runner](bench/rwkv_retention.py) takes optional half-open
`--start` and `--stop` ranges of document indices. Fit once and
use the same arrays in all ranges. Quality runs use one CPU thread,
whole input sequences and groups of up to 64 scored positions for
the output projection. The same frozen checkpoint scores every method
from empty memory. The [scorer](bench/retention.py) computes log
probabilities in double precision over the complete vocabulary.
The dense FP32 recurrent state supplies the reference distribution.
It is outside the state cap and ineligible to win the comparison.

**Rank choice.** We compared four, eight and twelve protected
directions with the two-direction solver, using mean divergence on
eight WikiText-2 training windows of 384 tokens starting at article
offset 110. We selected four. Every centered method uses that same
basis, training calibration and packed format. Each of 24 layers
has 32 heads and a pool of 495 residual columns. Each head reserves
at least seven slots. A packed layer costs 73,677 bytes, including
the counts. All tested competitors must fit 73,728 bytes and
2,097,152 scalar products or divisions per layer and token. This
is a common upper limit. Report the analytical bound, the shared tables,
common token shifts and temporary workspace separately. The product
ceiling covers memory operations and excludes the common language model
projections.
See the [work bound](THEORY.md#two-candidate-directions-for-the-next-write).

The candidate `calibrated` estimates the cost of removing one or two directions
in the current trial subspace. It can admit a write by taking a slot
from another head. We require a relative reduction in mean KL for
each of the following comparisons.

| Required reduction | Controls | What the comparison tests |
| --- | --- | --- |
| 5% | `pace`, `step4` | Periodic groupwise INT4 and the mixed-width STEPQuant adaptation |
| 5% | `branch16x8`, `adaptive16x8`, `causal16x8` | Earlier eight-rotation policies with fitted, adaptive and forecast-adjusted ranks |
| 5% | `planes` | The same centered fit with ten plane rotations per write |
| 2% | `equal`, `fixed` | The same two-direction solver with even or fitted rank limits |
| 2% | `graph` | The ridge control with fitted limits and just the write direction |
| 0% | `energy`, `isotropic` | Replacing admission prices with write energy or removing direction-dependent read sensitivity |

The comparison with `fixed` isolates the contribution of moving rank. It can
still rotate the resident basis. `energy` can move rank and uses
the same two rotations as `calibrated` on identical incoming factors.
`graph` is a one-write FastRebase adaptation. All method names refer
to implementations in this repository, including the budget-specific
adaptations of prior methods.

#### Decision rules for continuations and corrections

The [paired analysis](bench/retention_stats.py) treats one site group
as one observation. It uses all 192 text documents for the first two
endpoints and all 128 record documents for the other four. Each
document has equal weight within an endpoint.

* **KL.** For a required reduction `r`, the mean of
  `(1 − r) KL(control) − KL(candidate)` must exceed zero. KL is
  measured from the dense distribution to the tested distribution.
  Using the difference avoids dividing by small per-document losses.
* **Perplexity.** The mean reduction in negative log likelihood must
  exceed `−log(1.005)`, allowing at most a 0.5% increase in perplexity.
* **Corrected and overall recall.** Full-vocabulary top-one accuracy
  must improve by more than one percentage point on the four changed
  keys and separately on all eight probes.
* **Unchanged recall.** On the other four keys the gain must exceed
  minus one percentage point.
* **Stale answers.** The rate of outputting the old letter on a changed
  key must increase by less than one percentage point relative to the
  control with the highest corrected recall. A model that seldom answers
  with a letter can have an artificially low stale rate. All controls
  enter the simultaneous intervals before this selection.

For each endpoint other than stale answers, the candidate faces every
eligible control. Ties in choosing a comparator use ascending method
name. The [interval construction](THEORY.md#paired-tests-of-memory-retention)
uses 66 two-sided comparisons for RWKV-7, including all stale contrasts.
A quality target clears only when its simultaneous lower limit for
surplus above the threshold is positive. An upper limit below zero
excludes that target. Everything else is unresolved. Results for dense
memory, accuracy restricted to 26 letters, agreement with dense logits,
second-half KL and losses on record probes are descriptive.

**Uncertainty in recall.** The main rule uses approximate intervals.
Even an exact bootstrap distribution can miss rare gains or losses.
A [counterexample and power bound](THEORY.md#how-much-can-128-paired-documents-establish)
show why this matters at 128 documents. Read each recall decision
alongside its bounded-mean sensitivity interval. Only the latter has a
finite-sample coverage guarantee under the stated assumptions. Both
are reported under the original rules for each model.

We require all six quality targets for a joint quality claim on a
checkpoint. One excluded target rules out that joint target. An
unresolved endpoint cannot establish success. Report the full family
even if one endpoint already rules out success. A significant KL gain
alone supports a fidelity claim only, conditional on the stated
sampling assumptions.

#### Replication and timing

The first 16 indices of each task also run through a
[NumPy recurrence](bench/ritz_replica.py) with independent factor
updates, explicit inverses, QR factorizations, a heap and fresh INT8
packing. Both implementations share the checkpoint, tokenizer,
calibration data and scoring function. Report the native and NumPy
effects on these same documents against `fixed`, including disagreements
in their directions. A joint improvement also requires positive
observed surpluses for KL, corrected recall and overall recall against
that control on the replication sample in both implementations. This
is a reproducibility check on a subset, without independent population
evidence or external replication.

On the replication text sample, the [cut audit](bench/ritz_audit.py)
also writes `*.cuts.csv`. It freezes the inputs of each inspected
layer after its forward pass. The [conditional comparison](THEORY.md#checking-a-cut-against-later-reads)
separates the attainable spectral objective from actual error on the
next eight normalized reads. All 768 snapshots are diagnostics.
Neither later inputs nor their losses are visible to the allocator.

The latency requirement is a median paired service-time ratio of
at most 1.05 against the control with lowest mean text KL for text,
and against each distinct winner for corrected and overall recall for
records. Use the first eight documents per task, index eight for a
discarded warm-up, one request at a time and four CPU threads without
concurrent benchmark jobs. Include dense memory for context. For each
task, permute the sorted method names on even zero-based indices and
reverse that order on the next index. Use a fresh NumPy generator per task with seed
sequence `[6751927, 1, t]`, with `t=0` for text and `t=1` for records.
Start each stream empty. Prefill 496 tokens for text or 512 for records
and measure 16 subsequent single-token calls with full output projection.
Include reset, prefill and all 16 calls in service time. Exclude loading,
tokenization and fitting. Report single-token times and peak resident
memory separately. This engineering threshold is a check on the
measured host. Eight pairs provide limited precision for a latency
claim. A joint success requires quality, replication and latency as well
as both resource caps.

#### Separating rank transfers from the removal search

This supplementary experiment uses the last 32 continuations and last
32 correction documents of the same ordered C4 samples. We chose the
sample size from measured runtime. The [design](bench/inverse_design.py)
was set while the main comparison was running, before inspecting its
quality scores or running these additional methods on C4. The analysis
has its own error budget and cannot change a primary decision. Documents
overlap the original study and give no new replication sample.

Use the same four-direction fit, one thread, full sequences and original
resource limits. Reuse the primary scores for the fitted control and the
candidate. The [runner](bench/inverse_retention.py) scores the other six
cells, a single-direction control and a new dense reference. Match the
dense scores exactly before comparing methods.

| Removal search | Fitted limits | Movable limits |
| --- | --- | --- |
| Original, one iteration | `fixed` | `calibrated` |
| Original, three iterations | `fixed3` | `refined` |
| Two pivots, one iteration | `pivot_fixed` | `pivot` |
| Two pivots, three iterations | `pivot_fixed3` | `pivot3` |

Three iterations means a request subject to the
[per-update cap](THEORY.md#refining-the-removal-subspace-within-a-work-limit).
Count each fallback to one iteration, including it in the assigned
three-iteration cell. The separate `inverse` control adapts [ReBasis](https://arxiv.org/abs/2612.27979)
with fixed fitted limits, an identity metric and three iterations from
the write coordinate. It uses the same packed representation. All
methods start empty. The companion work table records the histogram of
incoming ranks by iteration count, the incoming ranks at a peak charge,
the number of transfers and occupancy above fitted quotas. A transfer
pairs a head that loses a column with one that gains a column in the
same layer update. The histogram reconstructs a conservative product
charge. It excludes offline instrumentation. No latency target applies
to this diagnostic.

```sh
for task in text records; do
  python -m bench.inverse_retention "$DATA" "$DATA/center4.npz" "$task" \
    "$OUT/inverse-$task.csv"
done
```

Use half-open ranges of `[160, 192)` and `[96, 128)` for text
and records respectively. Optional `--start` and `--stop` split either
range into disjoint jobs.

For each of the same six endpoints, report all 12 paired comparisons.

* Compare each movable cell with its fitted counterpart at a 2% KL
  margin and with `inverse` at a 5% KL margin.
* Compare each single change of search with the original search at
  movable limits. Also compare both changes together with each single
  change. These four KL margins are zero.

Use the preceding quality thresholds for all other endpoints, evaluating
stale answers in every pair. Estimate the seven main and interaction
contrasts for the three binary factors as well. Sign each cell +1 for
a factor present and −1 for a factor absent. For an interaction take
the product of the relevant signs. Subtract the average over the four
negative cells from the average over the four positive cells. Reverse
the direction for KL, negative log likelihood and stale answers so a
positive value always favors the positive cells. Test zero for all seven
effects. The two-factor interaction equals half the difference
between the two conditional effects, averaged over the remaining factor.
The three-factor interaction equals half the change in a two-factor
interaction when the remaining factor switches on.

Use equal document weights and a separate two-sided 99% simultaneous
family of 114 intervals. Apply the same paired Student and bootstrap
envelope with one tail probability of 1/22,800. Resample text jointly
1,600,000 times with NumPy seed sequence `[6751927, 3]`. Compute the
empirical resampling distribution of recall and stale-answer contrasts
exactly on the 1/32 lattice. Also give the bounded sensitivity limits
and use them as the interval for a constant rate contrast. Apply the
same three-way decision rule to each comparison separately. The small
sample and multiple comparisons limit power, especially for recall.

Use the complete RWKV evidence directory to check the pairing,
including the repeated dense runs. Keep each `*.work.csv` beside its
score file. The [verifier](bench/inverse_report.py) reads the integer
histograms, recomputes the charge at the reported peak allocation and
checks the implied sum of product bounds. Aggregate rank histograms
cannot establish the order of individual reallocations. Replaying the
model regenerates those counts.

```sh
python -m bench.inverse_report "$OUT/rwkv" "$OUT/inverse" \
  --build "$OUT/inverse-text.csv" "$OUT/inverse-records.csv"
python -m bench.inverse_report "$OUT/rwkv" "$OUT/inverse"
```

### Do head errors cancel after projection?

We specified a separate diagnostic before inspecting the C4 scores.
Replay the calibrated NumPy recurrence on the first eight text
documents, at layers 0, 4, 9, 14, 19 and 23 and zero-based writes
127 and 383. These 96 snapshots are a subset of the cut audit.
Each replay starts with empty memory. Future inputs become available
to the diagnostic only after the layer has run.

The [projected loss](THEORY.md#accounting-for-interference-between-projected-head-outputs)
retains cross terms between all output columns. For each of six plans
measure the gap to the best projected loss. The plans are the live
decision, write energy, frozen ranks, an optimum for each of two
additive costs (diagonal and separate head projections), and a local
search over pairs of heads. Record the best feasible loss seen across
these choices and the search tree as the upper bound. For each plan,
compare the diagonal cost, the sum of its projected head costs and
the projected cost of its joint output. This separates cancellation
within and between heads.

All options use the same incoming memory, rotations, packing,
cut limits and total. Hold the next eight inputs fixed and apply no
further compression. Use the grid in [the solver](bench/coupled_solver.py)
for all loss tables. A certificate is exact for the stored objective
only when its integer endpoints coincide. Keep every open interval
after 4,096 expansions. Average within documents first and report
paired differences descriptively. This diagnostic has no pass criterion
and cannot establish an improvement in model predictions.

```sh
python -m bench.coupled_reads "$DATA" "$DATA/center4.npz" "$OUT/reads.csv"
```

The [runner](bench/coupled_reads.py) accepts half-open `--start` and
`--stop` ranges. Retain the companion `*.gram.csv` file for each range.
In the action strings, digit $h$ counts how many directions head $h$
removes. The `a` columns store diagonal prices in head order, with
three entries per head. The `b` columns retain the interactions
within each head in the same order. One tick is $2^{\text{grid}}$.
Each matrix stores its lower triangle, with zeros above the diagonal.
The first row is the reference with zero removals, followed by the
two action differences per head.

Match every snapshot to the [RWKV audit](bench/ritz_audit.py).
The [verifier](bench/coupled_report.py) checks the cuts, transfers,
energy changes and four diagonal losses against that independent
replay. The allowed difference per loss is 32 grid ticks plus
$10^{-9}$ of the reference value. This check uses two ways of
computing the same readout, propagating each alternative state forward
and propagating each query backward through the transitions.

```sh
python -m bench.coupled_report "$OUT/rwkv" "$OUT/coupled" --build "$OUT/reads.csv"
python -m bench.coupled_report "$OUT/rwkv" "$OUT/coupled"
```

In `bounds.csv`, all projected losses and bounds use units of
$2^{\text{grid}}/64$. The summary converts back to squared output
error divided by the number of reads and the head width. For each
plan, subtract the upper and lower bounds from the plan loss to get
the reported range of excess loss. The range concerns optimization
on the stored grid. To allow for rounding the Gram table, widen each
end by twice the reported `rounding` amount. These are numerical
bounds conditional on the readouts. They do not quantify sampling
uncertainty across documents.

### C4 test of the Bolt global cache

We specified this comparison before scoring Bolt on C4. It uses the same
two document samples as the recurrent study. The candidate `balanced`
uses the [balanced encoder](#balance-rank-and-token-precision) with
two gain updates, four exact sink positions and 90% of the plane budget
reserved in equal shares. Its price uses the last eight prefix positions
at all 56 global query heads, with weight 0.25 on the live estimate.
The other 0.75 comes from the training metric. A [calibration option](THEORY.md#calibrating-a-directional-kl-forecast)
combines the normalized empirical and prior matrices equally. We selected
the metric by comparing the two calibration formulas at the same gain
and rank settings. We used mean KL on eight WikiText-2 training windows with 1,024
prefix tokens and 64 predictions, article indices 64–68 and 70–72.
The fit itself uses the first 12 eligible training articles. All trellis
direction methods in this test use the same fit.

Use the Bolt transform and response fits from [Reproduction](#reproduction),
both verified tokenizers and the C4 population. Run from the repository
root, with a new output directory and a single CPU thread per quality run.

```sh
python -m bench.curvature "$DATA" "$DATA/empirical.pt" --empirical
python -m bench.pairs "$DATA" "$DATA/pairs.pt"
for task in text records; do
  python -m bench.bolt_retention "$DATA" "$task" "$OUT/bolt-$task.csv"
  python -m bench.bolt_retention "$DATA" "$task" "$OUT/replica-bolt-$task.csv" --replica
done
```

The [runner](bench/bolt_retention.py) accepts the same half-open
document ranges as the RWKV runner. It writes one score row per method
and document. Companion `*.allocation.csv` files record the active rank,
bit counts and gain summaries of all six key and value fields for each
directional trellis method. Pass only the native score files to
`read` and `analyze` as in the [RWKV example](#prospective-rank-allocation-on-c4),
using `PLAN` from `bench.bolt_retention`.

The dense BF16 prefix supplies both the source matrices and the
reference predictions. The encoder sees the prefix alone. Quality runs
may reuse the common suffix computations of the first four layers.
All four use only sliding attention. Each document checks the dense
logits against a fresh full forward pass with the stock cursor.
`--stock` disables reuse and `--verify` compares both paths for every
method. The local states and the growing suffix are exact and common
to all methods. Only the global prefix is compressed.

We require the following reductions in mean KL against 16 controls.
All earlier methods are CPU adaptations for this checkpoint.

| Required reduction | Controls | Comparison |
| --- | --- | --- |
| 5% | `kivi32`, `kivi64`, `turbo3sink` | Two group sizes for asymmetric INT2 and three-bit rotated scalars with exact leading rows |
| 5% | `guarded`, `guardrate`, `shapequota` | Earlier directional allocation with live probes, prior-only allocation and token refinement with equal matrix budgets |
| 5% | `seal`, `pairs`, `pairs3` | Three-bit SealKV and two DEFECT pair codecs with INT2 values |
| 2% | `frozen`, `locked` | Training widths without gains or with live gain adjustment |
| 0% | `prior`, `unscaled` | Unscaled trellis coding using write energy and the fitted price, without or with live probes |
| 0% | `prior_bal`, `pooled`, `constant` | Same gain storage, respectively removing live probes, averaging token prices within directions or forcing unit gains |

`locked` isolates reallocation of widths under the same storage layout.
`prior_bal` isolates the live forecast while retaining adaptation to
the current write. `constant` and `unscaled` distinguish changes in
precision from the cost of the gain array. The pair settings use key
rates 2.05 and 3 bits per scalar with value groups of 64 and 16,
respectively. The first protects 32 leading and 40 recent tokens per
1,024 tokens. The second protects four at each end per 1,024 tokens.
These configurations remain fixed across tasks.

**Budgets.** Write $n$ for prefix length and $d=512$. Each eligible
method must fit $1200n$ bytes of global prefix state, $16nd^2$
products for encoding and $7nd^2$ products for one reconstruction.
A trellis encoder also gets at most $15nd^2$ path transitions and
$15nd^2$ path comparisons. The [work bounds](THEORY.md#common-work-limits-for-the-bolt-comparison)
count all shared sources once and include the live price computations.
The bounds exclude common model work, attention on decoded arrays,
offline calibration and temporary buffers. A single block reads the
prefix once. A sequence of 16 separate calls pays for 16 reconstructions.
Dense memory is a reference outside the cap.

**Decisions.** Apply the [same six endpoints, margins and decision rules](#decision-rules-for-continuations-and-corrections)
to the Bolt candidate, using 96 simultaneous contrasts and family
error 0.025. As with RWKV, the joint target requires every quality
endpoint, replication, timing and the resource checks to pass.
Any excluded quality endpoint rules out the joint quality target.

The [NumPy implementation](bench/balance_replica.py) repeats the first
16 documents per task for `balanced`, `prior_bal` and `dense`. It uses the
same checkpoint, tokenizer, calibration, synthetic rate curve and scorer.
It recomputes the Jacobian prices, heap allocation, gain steps, Walsh
transform, circular paths and packing. It always runs the full suffix.
The replication gate uses the same three observed surpluses as for
RWKV with `prior_bal` as the control. Both implementations must pass
separately. This subset checks implementation dependence. It does
not provide independent population evidence or external replication.

On the same 32 native documents the [forecast audit](bench/forecast_audit.py)
also writes `*.forecasts.csv`. It compares the five gain-storage variants
under one common prefix metric. It then checks the actual attention
errors on the later queries of the dense run. The [offline bound](THEORY.md#testing-a-prefix-price-on-later-attention-reads)
allows an independent choice of key and value encoding at each of the
three sources. Report the candidate, the full alternatives, the selections
by forecast and realized distortion, and the hindsight minimum. These
observations diagnose the mechanism and do not enter selection, inference
or the timing gate.

Measure service time with the [paired timing design](#replication-and-timing)
and seed sequence `[6751927, 2, t]`. For both checkpoints the timed
set per task consists of the candidate, dense memory and each distinct
quality winner among the controls for that task's timing gate. For Bolt,
include fresh dense prefill, probe or key collection, compression, cursor
construction and the first 16 incremental suffix calls with full output
projection. Use one text branch or all eight record branches in parallel,
with no sharing across timed methods. Time separate requests with
1,024 or 2,048 prefix tokens, respectively. Use the same 1.05 upper
limit for the median paired ratio to each required control. Exclude
fitting, loading, tokenization and shared plan construction. Report the
common state, shared numerical tables and peak resident memory separately.

### Separating read uncertainty from field interactions

This additional diagnostic uses the first 16 documents of each Bolt
task. We specified it after the quality runs began and before examining
their scores. It cannot change the original comparison. The
[measurement](bench/hidden_reads.py) encodes all five prefix policies
before collecting any suffix queries. It freezes the dense queries,
suffix keys and suffix values. A text read comprises eight consecutive
positions, with eight disjoint windows per document. A record read
comprises one entire 32-token branch. These are eight possible read
losses against one stored prefix, with no updates to the prefix between
them. Queries at later text positions include earlier suffix information.

```sh
for task in text records; do
  python -m bench.hidden_reads "$DATA" "$task" "$OUT/reads-$task.csv"
done
```

For each source and read, take the sum of squared attention-output
errors over all consumers, before output projection. Compute differences
in FP32 and accumulate their squares in FP64. Store the squared norm
of the dense response as well. Each document has 600 rows, covering
all 25 key and value combinations, three sources and eight reads.
Summing across reads must reproduce each original error and reference
energy to relative tolerance $10^{-12}$. Check plane counts against
the allocation tables.

Choose one label per field in the order `balanced`, `locked`,
`prior_bal`, `pooled`, `constant`. Within each of the three sources,
the key precedes the value. Use the common plane cap from the forecast
audit. This charges the storage of a selected plan. Generating every
alternative and solving the games are offline operations outside the
deployment budget.

For each document report the [finite game bounds](THEORY.md#a-hidden-read-and-the-limits-of-separate-prices),
the largest single-read additive bound, and the best
[nonnegative rescaling](THEORY.md#can-one-common-scale-repair-a-forecast)
of the forecast and coefficient-distortion prices. Also report worst
and mean regret of all five intact plans and the plans minimizing the
forecast, distortion and sum of future losses. Break ties in these
three choices by lexicographic label name. The comparator for regret
selects the best feasible plan **separately for each read**.
Normalize all losses and bounds by the same document's dense energy
summed over sources and averaged over the eight reads. Average the
resulting quantities equally over documents within each task.
These conditional diagnostics yield neither population intervals
nor bounds on recall.

After assembling the [Bolt evidence](#verifying-the-c4-comparisons),
build the [read audit](bench/hidden_report.py) and check it against
the same Bolt manifest. Verification checks the feasible plans and
the primal and dual certificates without running the models.

```sh
python -m bench.hidden_report "$OUT/bolt" "$OUT/hidden" --build \
  "$OUT/reads-text.csv" "$OUT/reads-records.csv"
python -m bench.hidden_report "$OUT/bolt" "$OUT/hidden"
```

### Measuring C4 service cost

[Service time](bench/retention_service.py) uses the
[paired schedule](bench/retention_order.py) above. Run this stage on
Linux with four CPU threads, after all quality runs finish. Keep the
machine free of other compute jobs. The driver selects the required
comparators from the complete native scores. For sharded runs, pass
all native score paths for that model as separate arguments after the
timing path. Exclude the companion tables and replica scores.

```sh
for task in text records; do
  python -m bench.retention_service "$DATA" rwkv "$task" \
    "$OUT/rwkv-$task-time.csv" "$OUT/rwkv-text.csv" "$OUT/rwkv-records.csv" \
    --fit "$DATA/center4.npz"
  python -m bench.retention_service "$DATA" bolt "$task" \
    "$OUT/bolt-$task-time.csv" "$OUT/bolt-text.csv" "$OUT/bolt-records.csv"
done
```

Each method gets a separate process with its own model instance.
The driver waits for each request before starting the next. The warm-up
also checks that compressed Bolt requests release the dense global
prefix and probe tensors. Only methods that need probes collect them.
The rotary pair codecs collect normalized keys before rotation.
Warm-up, process initialization and memory sampling lie outside the clock.

The CSV gives nanoseconds per phase and incremental call. Total service
time is the sum of these intervals. The median paired ratio uses
per-document totals. The step percentiles pool 16 calls on each of
eight requests. A Bolt record step produces eight logits vectors in one
batch. The common bytes include local context and room for 16 suffix
steps per branch. For recurrence, common bytes are the token shifts.
The workspace column counts reusable numerical buffers, zero for
Bolt's dynamically allocated temporaries. Shared table sizes count
logical numerical contents. Model weights, unique weight storage,
live resident bytes and the process high-water mark are separate
measures. The last includes initialization, allocator retention and
faulted pages. Adding resident measurements across methods would
count shared pages repeatedly.

### Verifying the C4 comparisons

The [evidence builder](bench/retention_pack.py) joins disjoint scores
by document, checks companion files and refuses to overwrite a result.
Use a clean checkout with full history. Record the revision used for
the timing runs in `SERVICE` and supply the CPU family and compiler
version as `CPU` and `COMPILER`. Use short public descriptions of the
hardware and toolchain. Run the following in the output environment
used for scoring. For sharded jobs, list each subset's score files
after its corresponding flag. Keep the companion files alongside them
with their original suffixes.

```sh
python -m bench.retention_pack rwkv "$DATA" "$OUT/rwkv" \
  --native "$OUT/rwkv-text.csv" "$OUT/rwkv-records.csv" \
  --replica "$OUT/replica-text.csv" "$OUT/replica-records.csv" \
  --text-time "$OUT/rwkv-text-time.csv" --records-time "$OUT/rwkv-records-time.csv" \
  --service "$SERVICE" --cpu "$CPU" --compiler "$COMPILER"
python -m bench.retention_pack bolt "$DATA" "$OUT/bolt" \
  --native "$OUT/bolt-text.csv" "$OUT/bolt-records.csv" \
  --replica "$OUT/replica-bolt-text.csv" "$OUT/replica-bolt-records.csv" \
  --text-time "$OUT/bolt-text-time.csv" --records-time "$OUT/bolt-records-time.csv" \
  --service "$SERVICE" --cpu "$CPU" --compiler "$COMPILER"
for model in rwkv bolt; do
  python -m bench.retention_archive "$model" "$OUT/$model" --history --data "$DATA"
done
```

[Verification](bench/retention_archive.py) recomputes the complete
comparison from the score tables. This includes the simultaneous
intervals, deployment checks, replication contrasts and diagnostic
audits. It checks all field counts on Bolt and enumerates all 15,625
combinations for each audited document before applying the plane cap.
For RWKV it verifies the cut schedule, transfer counts and inequalities
between conditional objectives.

To check existing tables without rebuilding the model, use the
[numerical dependencies](#verify-the-results) and the five commands
below. Run these from a source checkout. Set `OUT` to the directory
containing all five evidence folders.

```sh
python -m bench.retention_archive rwkv "$OUT/rwkv"
python -m bench.retention_archive bolt "$OUT/bolt"
python -m bench.inverse_report "$OUT/rwkv" "$OUT/inverse"
python -m bench.coupled_report "$OUT/rwkv" "$OUT/coupled"
python -m bench.hidden_report "$OUT/bolt" "$OUT/hidden"
```

For the two main archives, `--history` checks ancestry and selected
source files at the recorded revisions. `--data` also checks the
checkpoint files, tokenizers, training and evaluation inputs and the
contents of all fitted numerical arrays. Neither option reruns the
models. Rerunning the quality and timing commands is a separate step.
File digests detect changes relative to a trusted manifest. They give
no guarantee about how a table was generated.

### Evaluation protocol

[The protocol](bench/protocol.json) specifies the primary comparisons,
practical margins, multiplicity correction, resource checks, replication
and sensitivity analyses. The sampling unit is an entire seed, article,
title or book. Scores for different queries from that unit stay together.
For recurrence and cache compression, state and compute are upper bounds.
The dense model and decomposition-based quality references can exceed them.

One implementation correction applies to the stream evaluation. On
`bursts`, seed 130132, step 61 (zero-based), the original `wigra8`
required three simultaneous admissions below the rank floor. Only two
heads could donate. The [startup rule](THEORY.md#linear-work-in-the-size-of-the-factors)
now defers the least costly excess requests. This leaves previously
feasible choices unchanged. The incomplete run was discarded and the
suite restarted at the original first seed. All 22,646 rows completed
before the interruption were byte-identical on replay. No methods,
seeds, margins or contrasts changed.

To reproduce the original study, use two threads for every fitting command
above and add the other two compact core widths. Use separate directories
for inputs and output tables.

```sh
python -m bench.assets "$DATA" pg
for core in 8 24; do
  python -m bench.quota "$DATA" "$DATA/calibration.npz" \
    "$DATA/quotas-$core-compact.npz" --compact --core "$core" --threads 2
done
python -m bench.suite "$DATA" "$OUT" --show
python -m bench.suite "$DATA" "$OUT"
```

Pass specific suite names after `"$OUT"` for a subset. Run timing and
peak memory suites on an otherwise idle machine. The timing suites use
training inputs, a warm-up round and randomized method order. End-to-end
latency includes prefill and encoding amortized over a fixed response.
Measure peak resident memory separately in a new process per method.

### Replaying primary inference

We rebuilt the extensions and fitted arrays in a fresh checkout of
`4566bcf45f4d` and a new Python environment. The eleven fits in the main manifest
matched by numerical digest. We reran all methods on the original
seeds, articles and prompts. **All 39,596 rows matched** after sorting
and removing run durations.

| Workload | Rows | SHA-256 prefix |
| --- | ---: | --- |
| Stream recall | 33,600 | `93a559c0bb1f` |
| RWKV perplexity | 1,620 | `0168087f0f4a` |
| RWKV code recall | 1,320 | `c1d68aab177f` |
| Bolt divergence | 1,856 | `da487dfc8240` |
| Bolt record recall | 1,200 | `93d95106b3e9` |

The [replay command](bench/reproduce.py) checks the protocol, pairs each
observation by key, compares every retained field and checks the full
normalized file digests against the [manifest](results/manifest.json).
After preparing the inputs above, use a new output path for `RAW`.

```sh
python -m bench.reproduce "$RAW" --run "$DATA"
```

For existing rerun files, omit `--run "$DATA"`. The comparison also
accepts normalized tables. The replay used the same checkpoints,
datasets and CPU model. It checks build and score reproducibility.
It supplies no new independent sample or timing estimate.

### Passage overlap and reading shortcuts

The original [WikiText reader](bench/corpus.py) treats two formula lines
in the test split as headings. Requiring blank rows around headings
rejoins these fragments without changing a single eligible test passage
or token at any evaluated length. The first RWKV fit includes two
nonoverlapping passages from one training article for the same reason.
The six quota articles are separate. The Bolt fit uses twelve articles.

No run of 16 consecutive tokens from these calibration passages occurs
in the evaluated WikiText-2 or PG-19 language passages with the same
tokenizer, excluding the added start token. This check says nothing
about overlap with either model's pretraining corpus.

The supplementary SQuAD task converts one question per validation title
into a four-way choice. A [lexical rule](bench/passages.py) ignores the
question and chooses uniformly among options that occur as case-insensitive
substrings of the full prefix. It finds one option for 34 titles and two
for 14, yielding 85.42% expected accuracy. This shortcut limits what the
task can show about reading comprehension. The rule has access to the
original text and is outside the cache comparison.

With the pinned data and tokenizers, reproduce the passage counts and
lexical score without running either model.

```sh
python -m bench.passages "$DATA"
```

### Interpreting memory measurements

The [process measurements](bench/footprint.py) distinguish the sum of
parameter array sizes from the bytes of distinct underlying storage.
Bolt's tied embedding and output head share one allocation. Neither
number estimates how many weight pages are resident. Peak RSS is the
process high-water mark, including temporary tensors and runtime overhead.

For a fixed checkpoint, let $S$ be the retained bytes for one request and
$A$ the shared numerical tables for its policy. With $k$ independent
requests retaining the same amount of state, the storage comparison uses
$kS+A$. The report gives the first positive integer $k$ for which this
quantity is strictly below the corresponding dense total. RWKV includes
token shifts in $S$. Bolt includes local windows and the reserved response.
Checkpoint weights cancel. This comparison excludes temporary buffers,
object overhead and allocator effects. It does not predict peak RSS or
the throughput of batched execution.

### Statistical analysis

Run the [pairing and budget checks](bench/evidence.py) and compute the
[report](bench/report.py) from the raw tables. The optional export writes
numeric tables with the same observations in canonical order. It removes
durations from quality evaluations because those jobs may run concurrently.

```sh
python -m bench.evidence "$OUT" --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/summary.json"
```

The primary analysis uses one row of paired differences per independent
unit after averaging its tasks. The [interval code](bench/inference.py)
uses the same 100,000 bootstrap draws across methods within an endpoint.
There are 70 two-sided comparisons in one family. Each tail receives
$0.05/140$. The minimum lower and minimum upper endpoints across controls
bound the advantage over the strongest control, allowing its identity to
vary. A positive contrast favors WIGRA. For KL divergence the contrast
already deducts the 5% margin. For perplexity it is the difference of mean
negative log likelihoods, compared with $-\log(0.995)$.

For recall, each paired difference $x_i$ lies in $[-1,1]$. Under a null
mean at most $\mu$, a fixed fraction $f\in[0,1]$ gives the nonnegative
product $\prod_i(1+f(x_i-\mu)/(1+\mu))$ with expectation at most one
for independent units. Average these products over the sixteen fractions
in the protocol and invert Markov's inequality for a lower limit. Apply
the same argument to $-x_i$ for the upper limit. This protects against
degenerate bootstrap intervals, including all ties. Use the outer envelope
of this interval, paired Student intervals and percentile intervals.
For the two unbounded loss endpoints only the latter two apply and coverage
is approximate. Inference assumes independent units within an endpoint.
Repeated measurements on related documents can weaken that assumption.
Intervals in the replication section are descriptive and pointwise.

Additional sensitivity checks keep the full-sample decision unchanged.
The report counts units exceeding each margin and recomputes the
minimum mean contrast after leaving out each unit in turn, allowing the
best control to change. It also reports intervals for the medians of
paired differences. For independent draws with a common median, choose
the largest one-based index $k$ such that
$\Pr[\mathrm{Binomial}(n,0.5)<k]$ is at most the assigned tail probability.
The interval from order statistic $k$ to $n+1-k$ covers that median
except when one of the two binomial tails occurs. Apply the same
within-family tail allocation as for the mean. The two analyses have
separate coverage statements.

Small samples limit the resolution of bounded recall. With all paired
differences equal to zero, a deterministic upper limit valid for every
distribution on $[-1,1]$ must be at least $1-p^{1/n}$ at tail probability
$p$. Give probability $q$ to zero and the rest to one. The all-zero
sample occurs with probability $q^n$. For $q^n>p$ the limit must cover
$1-q$. Take $q$ down to $p^{1/n}$ and reflect the argument for the
lower limit. At the primary tail probability the minimum half-widths
on an all-tie sample are 18.0, 12.4 and 4.0 percentage points for
40, 60 and 192 units. A tie in sample recall gives little evidence of
equivalence at one percentage point.

The report also checks Monte Carlo error in the bootstrap limits. It
keeps the original draws and decision rule. For $B$ draws, choose
one-based ranks $\ell,u$ so the lower and upper tails of a
$\mathrm{Binomial}(B,p)$ outside $[\ell,u-1]$ are each at most
$0.01/(4m)$, where $m$ is the number of comparisons in that family.
The number of draws strictly below the exact bootstrap $p$-quantile
is stochastically bounded above by this binomial. The count at or below
the quantile is bounded below by it. Thus the two order statistics
bracket the quantile, allowing ties, except for these tails. Reflect the
ranks for the upper quantile. Take the same envelope and minimum over
controls at both extremes. A union bound gives 99% simultaneous coverage
of these numerical ranges conditional on the observations within each
family. The label `sensitive` means the ranges permit different decisions.
This check concerns simulation error only. It cannot establish population
coverage of a percentile interval.

For timings the primary service ratio divides two medians. A descriptive
check pairs methods by randomized round and takes the median of the
within-round ratios with a pointwise 95% order interval. System load can
correlate adjacent rounds and weaken this interpretation.

### Additional recurrent controls

The [STEPQuant adaptation](THEORY.md#mixed-width-dual-axis-control)
and its uniform-width ablation were added after the primary protocol was
fixed. Their comparisons are descriptive. They use the same state and
arithmetic limits and do not change the primary decision rule.

```sh
python -m bench.stepquant "$DATA" "$DATA/stepquant.npz"
python -m bench.suite "$DATA" "$OUT" step_language step_ledger step_pg
python -m bench.suite "$DATA" "$OUT" time_step memory_step
python -m bench.evidence "$OUT" step_language step_ledger step_pg time_step memory_step --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/step.json" \
  rwkv_primary rwkv_ledger rwkv_pg step_language step_ledger step_pg time_step memory_step
```

### Independent stream implementation

The [NumPy replication](bench/stream_replica.py) uses 64 new seeds,
starting at 410641, on the seven primary workloads. The stream generator,
scoring targets and budget are shared. The alternative implementation uses
FP64 arithmetic with INT4 coefficients and FP32 scales in the persistent
state. It computes the read in the incoming frame, uses a triangular
system for the second projection pass, solves all two-column eigensystems
and selects the removal counts by dynamic programming. It also reconstructs
the two sign caches in newest-first order, comparing signs by inner product
for the Hamming rule. These are quality checks outside the computation cap.

For each implementation, compare recall with the fixed-width rule and
both sign caches. Report pointwise 95% intervals for the differences on
paired seed means, using the primary interval estimators. The archive also
records agreement of predicted labels and per-head occupancy counts.
Low-bit rounding can change later actions even when the first few reads
agree. All these comparisons are descriptive.

### Independent cache implementation

The [NumPy and SciPy path](bench/bolt_replica.py) recomputes the
first-order price, chooses upgrades by a heap, computes quantizer levels
on the positive half of the sphere and uses explicit Sylvester matrices.
It packs the coefficients with NumPy. This is a quality replication
outside the compute cap. The model forward pass, weights, calibration
arrays, rotation seed and prompt construction are shared. The first 32
books in the fixed PG-19 permutation are paired with the corresponding
native results. Compare on those same books by running

```sh
python -m bench.suite "$DATA" "$OUT" bolt_replica
python -m bench.evidence "$OUT" bolt_replica --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/cache_replication.json" bolt_pg bolt_replica
```

### Pricing the encoded state

Passing `policy="packet"` to `memory` or `subspace` prices the candidates
after decoding and uses an [exact two-removal solver](THEORY.md#allocation-after-rounding).
The sum of rank units is fixed before comparing the prices. The original
plane rule and this extension share the carried state format.

The [single-capacity algorithm](THEORY.md#selecting-a-single-capacity-without-sorting)
replaces two sorts with one partition and a correction for a split pair.
On x86-64 with GCC and libstdc++, the 32-head `packet16` configuration
uses 54,084 bytes of shared workspace, down from 55,244. The change
saves 1,160 bytes per workspace, shared across all 24 layers. The carried
state stays at 2,162,112 bytes. To reproduce the archived workspace
and timing measurements with the previous allocator, use revision
`37bbfd057e0d95a250bdd3e1a07c71a003e3567e0ec6b17cae3701ddaf7a1a5c`.
The archived times do not measure the selection algorithm.

These comparisons are supplementary. At 2,304 bytes per head and 65,536
products per head, the eight-head stream can carry 255 four-bit columns
with the original rule or 235 with encoded prices. `capped4` uses the
original rule with 235 slots, isolating the price change. Both eight-bit
rules carry 135 slots. In RWKV, `packet16` uses the same core, frame, quota
prior, trained sensitivity and 323 residual slots per layer as `causal16`.
The report gives descriptive paired intervals. Positive stream differences
favor the encoded prices. On RWKV a positive `causal16_advantage` favors
the original prices.

```sh
python -m bench.suite "$DATA" "$OUT" packet_stream packet_language packet_ledger packet_pg
python -m bench.suite "$DATA" "$OUT" time_packet_stream time_packet memory_packet
python -m bench.evidence "$OUT" packet_stream packet_language packet_ledger packet_pg \
  time_packet_stream time_packet memory_packet --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/packet.json" \
  stream_primary rwkv_primary rwkv_ledger rwkv_pg packet_stream packet_language \
  packet_ledger packet_pg time_packet_stream time_packet memory_packet
```

[Pricing replay](THEORY.md#separating-the-sources-of-residual-error)
measures how much forecast loss comes from transfer limits, candidate
selection and rounding on the same incoming states. The choices are
causal. Later readouts are used only for evaluation. To compare against
the original replay, run

```sh
python -m bench.suite "$DATA" "$OUT" pricing
python -m bench.evidence "$OUT" pricing --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/pricing.json" replay pricing
```

### Follow-up on PG-19

Can [successive rotations](THEORY.md#refining-the-discarded-direction)
improve end-to-end language modeling at the same resource ceilings?
The suffix `x8` allows up to eight rotations per write. It still uses 323
INT8 residual slots and a core of 16 per head. The upper bound for
`causal16x8` is 1,618,904 products per layer, below the cap of 2,097,152.
The calibrated quotas are refitted on the same six training documents.
`branch16x8` fixes these quotas. `adaptive16x8` permits transfers without
the live sensitivity predictor. Both use the same successive rotations.
Comparing with `causal16` includes the change in fitted quotas.

The [follow-up plan](bench/suite.py) was specified separately after
development on WikiText and before scoring any PG-19 books. It keeps
the original analysis intact. Combine the previously specified PG-19
methods with the new runs on the same 100 books. For `causal16x8`,
compare the mean negative log likelihood over 512 tokens per book
against all 19 bounded native alternatives. They comprise the original
13 recurrent primary controls, `causal16`, `step4`, `dual4`, `packet16`
and the two matched eight-pivot controls. Dense inference is a reference.

Use the primary 0.5% relative perplexity margin and all-controls rule,
with 99% simultaneous intervals within this separate family. Use the
outer envelope of paired Student and paired book-bootstrap intervals,
400,000 resamples and tail probability $0.01/38$. The latency check
compares with the best observed PG-19 control in a new randomized
timing run under the same 5% allowance. Its timing prompt follows
`time_rwkv`. These checks concern this model and these workloads.
The PG-19 data also support the original replication. These are
overlapping analyses, with no pooled confidence guarantee.

Additional WikiText scores and a separate double-precision implementation
on the first 12 books in the fixed permutation are descriptive. The
latter computes half-angle rotations, updates full arrays in NumPy and
uses a heap to assign rank. The same checkpoint, tokenizer and calibration
arrays are shared. Packed recurrences can diverge after small numerical
perturbations.

After running the original suites and the supplementary controls above,
use the following commands. Run all timing measurements without concurrent
evaluation jobs.

```sh
python -m bench.quota "$DATA" "$DATA/calibration.npz" \
  "$DATA/quotas-16-compactx8.npz" --compact --core 16 --pivots 8 --threads 2
python -m bench.suite "$DATA" "$OUT" pivot_language pivot_ledger pivot_pg controls_pg pivot_replica
python -m bench.suite "$DATA" "$OUT" time_pivot memory_pivot
python -m bench.evidence "$OUT" pivot_language pivot_ledger pivot_pg controls_pg \
  pivot_replica time_pivot memory_pivot --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/followup.json" \
  rwkv_primary rwkv_ledger rwkv_pg step_pg packet_pg pivot_language pivot_ledger \
  pivot_pg controls_pg pivot_replica time_pivot memory_pivot
```

### Separating one-step errors from accumulated errors

The [component replay](bench/carry.py) follows up the difference
between the native and NumPy implementations on the 12 books in
`pivot_replica`. It uses the same layers as the forecast replay
(3, 11 and 19, zero-based). It is a numerical diagnostic outside
the inference budget.

Freeze each layer's input sequence to the one recorded in the
corresponding native run. After each write, copy the native packed
state into the NumPy implementation except for the components named
in the `carry` column. For example, `core` preserves the NumPy core
and replaces its residual with the native residual. Compare before
making these copies. The current read precedes truncation. The two
state errors use the decoded packets after truncation, reconstructing
the residual matrix to remove sign and basis ambiguity in the factors.

For each component, report the square root of total squared error
divided by total squared reference norm. Count unequal head ranks,
updates with any rank difference, and the minimum number of column
transfers to make the two rank vectors agree (half their L1 distance).
Equal counts can hide different retained directions. These replays
hold the inputs fixed and cannot attribute a downstream loss change
to a single layer. The four conditions share one native score per
book and policy.

In the [288 measurements](results/numerics), the two live-price
implementations disagree on 8 of 589,824 head counts when both start
each step with identical packets. With separate histories the count
rises to 209,913. Keeping only the NumPy residual reproduces most of
the discrepancy.

| NumPy history | Unequal ranks, live | Read error, live | Read error, fixed |
| --- | ---: | ---: | ---: |
| Neither | 8 | 0.000000217 | 0.000000216 |
| Core | 10 | 0.000409 | 0.000307 |
| Residual | 209,571 | 1.37686 | 0.02055 |
| Both | 209,913 | 1.37686 | 0.02055 |

The pooled live-price error is dominated by one failure. With both
components carried forward, layer 19 of book index 9 contributes
99.983% of the summed squared read error. The median of the 12
per-book relative errors is 0.01863. As a post hoc sensitivity check,
omitting that book gives 0.01811 pooled over the other 11. All books
remain in the release. Fixed quotas agree by construction.

Verify the archived rows, native references and pooled estimates with
`python -m bench.carry_report results/numerics`.

After generating the two PG-19 reference tables, run

```sh
mkdir "$OUT/numerics"
python -m bench.carry "$DATA" "$OUT/numerics/carry.csv"
python -m bench.carry_report "$OUT/numerics" --books "$CLEAN" \
  --output "$OUT/numerics/summary.json"
```

### Does the order of the projection matter?

After observing the read error above, we found an algorithmic
difference between the two implementations. The native correction
updates the residual after each stored direction. The original
NumPy implementation uses one residual for every column in that pass.
The [ordered variant](bench/replica.py) changes just this second pass.
Both preserve the full untruncated write in exact arithmetic.
[The amplification bound](THEORY.md#projection-order-in-a-packed-recurrence)
depends on whether earlier corrections in the pass are visible.

The [comparison](bench/projection.py) uses the same layers, policies
and native input trajectories as the component replay. Both replicas
carry their full history. The first 12 books in the permutation are
diagnostic. The next 12 have native scores but were withheld from this
numerical comparison. Use these additional books to test whether the
ordered pass reduces relative read error on more than half of books.
Pool all three layers within each book and count ties as failures to
improve. Use two-sided exact binomial intervals with a 99% family level
over the two policies under an independent book model.

For each layer, record the largest ratio of the remaining value norm
to the incoming complement norm and the Gram eigenvalue there. Count
ratios above one by more than $10^{-10}$. Step, head and layer indices
start at zero. The separate language run uses the original 12 books
and lets *all* layers evolve freely. Its estimates are descriptive.
Keep the original NumPy scores in all prior analyses. The NumPy
implementations use the same packed state allowance. Their temporary
arrays and the spectral checks are outside the native service budget.

The [ordered replay](results/projection) reduced relative read error
on all 12 additional books for each policy. Both simultaneous 99%
intervals for the probability of improvement are [0.607, 1]. The
original 12 books also improved under both policies. The initial
failure recurred on the additional books, so the pooled error and
the median book error convey different information.

| Additional books | Batch, pooled | Ordered, pooled | Batch, median | Ordered, median |
| --- | ---: | ---: | ---: | ---: |
| Live prices | 1.49008 | 0.01478 | 0.01812 | 0.01461 |
| Fixed quotas | 0.01745 | 0.01026 | 0.01730 | 0.01051 |

For the live policy, 118 of 589,824 simultaneous corrections on these
books increased the residual above the incoming norm. The largest
ratio was 859.8. The ordered pass had zero such cases on the same
inputs. The theorem bounds one correction. It cannot rule out future
amplification through other parts of the recurrence.

On the original 12 books, the mean absolute difference from the
native per-book loss fell from 40.45 to 3.82 millinats per token
for live pricing and from 6.79 to 3.45 for fixed quotas.

| Full model | Live perplexity | Fixed perplexity | Fixed minus live loss, millinats |
| --- | ---: | ---: | ---: |
| Native | 14.1449 | 14.1340 | −0.772 |
| NumPy, simultaneous | 14.7170 | 14.2191 | −34.420 |
| NumPy, ordered | 14.1416 | 14.1423 | +0.046 |

The live advantage is small and changes sign between the native and
ordered runs. The numerical improvement gives no evidence of a useful
gain in language modeling. The separate one-rotation NumPy comparisons
on PG-19 and QASPER retain the original simultaneous correction.

Check all 312 rows and the two intervals with
`python -m bench.projection_report results/projection`.

Run these commands after generating the original PG-19 tables,
including the component replay. Use `numpy_ordered` as the engine
in `bench.recurrent` for other calibrated residual runs.

```sh
mkdir "$OUT/projection"
python -m bench.projection "$DATA" "$OUT/projection/layers.csv"
python -m bench.projection "$DATA" "$OUT/projection/language.csv" --language
python -m bench.projection_report "$OUT/projection" --books "$CLEAN" \
  --components "$OUT/numerics" --output "$OUT/projection/summary.json"
```

### Sensitivity to CPU build flags

The [build comparison](bench/portability.py) repeats the complete
three-policy `pivot_pg` table on 100 books. Both builds use GCC 14.2,
the same CPU model, two PyTorch threads and the same measurement
source at `b807261`. The portable build omits `-march=native`
and `-mprefer-vector-width=256`. Both use `-ffp-contract=fast`.
The intervention changes code generation for the extension. It cannot
isolate a particular instruction or numerical operation.

Use one 99% family of nine paired comparisons. For each policy,
subtract portable loss from native loss. For each control, subtract
`causal16x8` loss from control loss in each build. Finally, subtract
each native advantage from its portable counterpart. All differences
use book means in nats per token. Take the outer interval of paired
Student and bootstrap bounds with 250,000 whole-book resamples.
An interval strictly inside $\pm\log(1.005)$ establishes agreement
within the chosen factor of 1.005 on the perplexity or ratio scale.
These follow-up comparisons leave the original quality decision intact.

A fresh native run reproduced the 300 [original rows](results/pivot_pg.csv)
byte for byte after excluding run time. Switching the build changed all
300 losses. All nine [aggregate intervals](results/portable/summary.json)
fell inside the chosen bounds. The last two columns below are in
millinats per token. The last column subtracts portable loss from native
loss and reports the simultaneous interval for that mean.

| Policy | Native PPL | Portable PPL | Mean absolute change | Mean change [99%] |
| --- | ---: | ---: | ---: | ---: |
| `causal16x8` | 14.8984 | 14.8896 | 4.525 | +0.591 [−1.333, 2.514] |
| `adaptive16x8` | 14.9059 | 14.8950 | 4.190 | +0.733 [−0.996, 2.462] |
| `branch16x8` | 14.9076 | 14.9005 | 3.777 | +0.477 [−1.062, 2.017] |

The sign of the live advantage changed on 51 of 100 books against
`adaptive16x8` and 41 against `branch16x8`. Its mean change against
`adaptive16x8` was −0.142 [−2.878, 2.593] millinats per token.
Check the [portable scores](results/portable/pivot_pg.csv) with
`python -m bench.portability results/portable`.

To repeat the portable build, use absolute paths for `DATA` and a
new output directory `DEST`. Extract the pinned sources separately to
avoid reusing an extension from another build. The engine name
`native` in both tables selects C++ instead of NumPy.

```sh
mkdir -p "$DEST/source"
git archive b807261 | tar -xf - -C "$DEST/source"
(
  cd "$DEST/source"
  unset WIGRA_NATIVE
  python setup.py build_ext --inplace
  python -m bench.suite "$DATA" "$DEST/raw" pivot_pg
)
python -m bench.evidence "$DEST/raw" pivot_pg --export "$DEST/portable"
python -m bench.portability "$DEST/portable" --baseline results \
  --output "$DEST/portable/summary.json"
```

### Which intervention accounts for the gain?

The WikiText results motivated a separate analysis of two ordered
sequences of policies. The [allocation protocol](bench/suite.py)
specifies the sequences before scoring PG-19. Use the 100 paired books
from the existing RWKV and Bolt runs. Measure RWKV negative log likelihood
and Bolt divergence from the dense model, both in nats per token.

| Step | RWKV | Bolt |
| --- | --- | --- |
| 0 | Equal fixed residual widths, weighted16 | Equal matrix shares, fixedquota |
| 1 | Fit fixed per-head widths, branch16 | Free 10% for static reallocation, guardstatic |
| 2 | Allow transfers with a quota prior, adaptive16 | Price current feature energy, guardrate |
| 3 | Add the live sensitivity forecast, causal16 | Add observed query sensitivity, guarded |

Write $L_j$ for the loss of policy $j$ on one book and
$g_j=L_{j-1}-L_j$ for each step's gain. For each checkpoint estimate the
three mean gains, their sum and the difference $g_1+g_2-g_3$. A positive
difference means the first two steps together save more loss than the
last step. The steps are conditional on this particular order. Effects
can change when interventions are combined in a different order.

Use a separate approximate 99% family for these ten means. Each tail
receives 0.0005. Take the outer envelope of paired Student and percentile
intervals, using 200,000 whole-book resamples with seed 531611. Keep each
book together across both checkpoints. Interpret a direction only if
both limits have the same strict sign. The analysis makes no change to
the primary targets or the other PG-19 comparisons.

### Conditional error over a full sequence

For the first 32 primary stream seeds, integrate the squared distance to
the correct value over all eligible queries at every scored position.
The [linear oracle](THEORY.md#a-lower-bound-for-complete-trajectories)
knows the current write, address history and probe law. It can synthesize
arbitrary factors at each step. It serves as a lower bound on conditional
squared error. Recall and nonlinear cache policies have different objectives.

Compare the best possible use of all slots, the best use of the occupied
slots, the best fit at the actual per-head widths and the achieved error.
The fourth minus the third includes all previous state approximation.
The evaluator checks the ordering at every step. It separately reproduces
the original sampled hits and squared errors. This descriptive analysis
uses the same streams. Each seed contributes equally, averaging its seven
tasks first. Pointwise 95% intervals compare each WIGRA variant with the
fixed-width policy of identical precision.

```sh
python -m bench.suite "$DATA" "$OUT" risk
python -m bench.evidence "$OUT" risk --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/risk.json" stream_primary risk
```

### Adversarial query changes

The [query analysis](THEORY.md#adversarial-queries-and-label-recall) uses
the same addresses as the first 32 primary stream seeds. It changes only
the queries, allowing a perturbation of norm at most 0.20 before
normalization. The native replay uses a separate perturbation for each
method. It also checks each method's original hit count against the
unmodified stream.

The numerical tables separate strict correctness in the real arithmetic
model at radii 0.10 and 0.20 from survival of the center and an explicit
perturbation in native arithmetic. The linear rule uses distances to class
boundaries. Cache comparisons cover integer Hamming distance and continuous
softmax reads with identical sign codes. Their sufficient conditions can
underestimate worst-case accuracy. A successful replay on one perturbation
does not establish robustness to all perturbations.

```sh
python -m bench.suite "$DATA" "$OUT" robustness
python -m bench.evidence "$OUT" robustness --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/robustness.json" stream_primary robustness
```

### A sharp robust-recall ceiling

For an exact counterexample, run `python -m bench.geometry`. The
[clustered dictionary](THEORY.md#an-exact-separation-on-a-clustered-dictionary)
has 64 labels per head. A hidden query can move up to 0.20 from its address
before normalization. At most 263 of 512 addresses can be robust under
the four-bit rank limits. A real-valued linear map attains the bound.
The effect of the update rule can be much larger. A full-precision delta
rule protects eight addresses and an additive rule protects all 512.

The program prints both coordinate frames. `safe` gives the analytical
counts for the real maps and sign caches. For packed linear states it
counts computed class-boundary distances greater than 0.200001.
`clean` and `survived` give native hits at the center and at both the center
and a specified perturbation. These counts concern a finite construction
separate from the sampled stream experiments.

### Optional INT4 decoder

Call `cell.paired_unpack(True)` on a rank, matrix or associative cell to
unpack both four-bit coordinates of each byte together. Odd widths have
one trailing coordinate. This changes neither the bit layout nor the
number of floating-point products. The default uses the original loop.

`time_unpack` compares both loops on the same stream in 31 randomized
rounds, checking both trajectories before recording times. The eight-bit
and Hamming methods exercise unchanged paths. The supplementary report
gives paired service ratios and pointwise median intervals. These timings
are separate from the primary service checks.

### Follow-up on Bolt

The original Bolt fidelity experiment fixes dense-to-compressed KL as
its endpoint. The report also compares held-out next-token loss with all
20 controls and dense inference. This exploratory analysis uses paired
article means, a separate 95% family across 21 comparisons, 100,000
bootstrap draws and the same Student and bootstrap envelope. A positive
difference favors `guarded`.

The [PG-19 follow-up](bench/suite.py) specifies two checks before scoring
books. The [weighted refinement](THEORY.md#repricing-individual-token-errors)
tries two alternative encodings for each retained direction. It uses
the prefix sensitivity at each token to choose the codes. The experiments
share the 100 books used for replication. Each uses a 1,024-token prefix
and 64 predictions.

* Does `shapeguard` reduce mean divergence by at least 5% versus each
  of 18 bounded controls? These include all 14 original PG-19 methods,
  `kivi64`, and three controls for the refinement. Compare service time
  against the best observed control in a new randomized trial, using
  the original 5% allowance.
* Does `kivi64` have lower mean next-token loss than `guarded`? This
  quality contrast has zero margin. A positive value favors `kivi64`.

The 19 comparisons use one 99% family, tail probability $0.01/38$ and
400,000 paired book resamples. This family is separate from the primary
study and the recurrent follow-up. There is no pooled coverage claim.
The high-level service check applies only to the first question.

`shaperate` omits live query prices from the bit allocation but uses
them to refine the resulting codes. `shapequota` fixes each matrix's
share and refines the within-matrix allocation. `flatguard` retains
the live allocation and gives equal weight to all compressed tokens
during refinement. The report verifies that each new method keeps
the same byte count, rank and bit totals as its unrefined counterpart.

```sh
python -m bench.suite "$DATA" "$OUT" shape_pg
python -m bench.suite "$DATA" "$OUT" time_shape memory_shape
python -m bench.evidence "$OUT" shape_pg time_shape memory_shape --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/shape.json" bolt_pg shape_pg time_shape memory_shape
```

### Block and single-token inference

On the first 12 books of the PG-19 permutation, the
[continuation check](bench/continuation.py) evaluates the same 24
teacher-forced predictions twice. For RWKV these are the final positions
in the 512-token block. For Bolt they start with the first read after
the prefix. The block path must reproduce the corresponding full-length
PG-19 count and loss for each shared method. The separate single-token
path advances the state after each input.

The RWKV comparison implements the dense recurrence in PyTorch with
transposed state. It shares the checkpoint projections. The Bolt
comparison uses the Transformers attention and cache code. The report
measures top-1 agreement and KL from the corresponding dense path and
from block to sequential inference within a method. Finite precision
and kernel dispatch can change logits between layouts. These checks
measure teacher forcing with a common sequence of tokens.

The timing tables also give service time per response token for shorter
responses, using the actual first steps of each timed continuation.
They charge the whole measured prefill and encoding cost even for one
step. They do not project beyond the timed length.

### Pairing resident columns

The original local oracle motivated a separate test of which columns
can compete for removal. With `policy="matching"`, each innovation
competes against every resident and disjoint resident pairs can also
merge. The [support bound and algorithm](THEORY.md#which-planes-should-compete)
show why this sparse choice has the same worst-case additive guarantee
as checking all pairs for a single removal. The policy optimizes two
removals jointly in linear time. `star` isolates joint removal on the
original planes. `fixed_matching` keeps widths fixed.

* `matching_oracle` replays the original FP64 states. It measures
  loss immediately and over the same eight open-loop steps, adding
  a reference that checks every pair. Each intervention lasts one write.
* `matching_stream` uses 128 new seeds starting at 827101, all seven
  workloads, the original 512 steps, 18,432 bytes and 524,288 scalar
  products or divisions per layer. It compares INT4 matching to the
  original dynamic and fixed policies, joint removal on the star,
  fixed matching (`local4`), sign softmax and Hamming lookup. For each
  paired recall difference, average cases within seed. Use a separate
  99% family across six comparisons with the same envelope as the
  primary recall analysis, 100,000 draws and resampling seed 119773.
* `time_matching` measures these seven policies in the same randomized
  rounds. None of these runs changes the original decision rule.

### Routing the same writes through different heads

The transfer gains on the original streams were concentrated in the two
regimes with uneven address counts. The supplementary [routing
experiment](bench/routing.py) tests that observation on 128 new paired
seeds starting at 912743. Its design changes only the head receiving
each event. It preserves the keys, values, queries, answers and ages at
each position.

Split eight heads into pairs. Give each pair a two-by-two grid of address
sets. In each consecutive two steps, use the two possible permutations
of columns in random order. Each step has one event per row and column.
Within a 128-step phase, each cell of the busy row serves 40 distinct
addresses and each cell of the other row serves four. Visit every address
once before sampling with replacement. Switch the busy row in each new
phase. Row routing gives 80 and eight distinct addresses to the two heads.
Column routing gives 44 to each.

Each query uniformly samples an earlier distinct address of the same
cell, excluding the current address. Add noise of norm 0.20 to the key
and renormalize. The target is the latest value. Skip the first visit
to each cell and the first 16 steps of the stream. This leaves 3,920
probes in both routes. The 64-dimensional vectors, 512 positions, decay, write rate, state and
arithmetic limits match the primary stream experiment. No routing
labels enter the memory. For phases two to four, report the mean
occupied width on busy events minus the mean on other events over
positions 1–8, 9–32 and 65–128.

For each of the original four- and eight-bit policies and four-bit
matching, compare with its fixed-width equivalent. Compute two paired
contrasts per seed. The first is the recall gain under uneven routing.
The second subtracts the gain under balanced routing from the first.
Report means and medians of these six contrasts in a separate 99%
family. Each tail gets $0.01/24$. Use the primary recall envelope with
200,000 draws and seed 270671 for means. Divide the interaction by two
to place it in $[-1,1]$ before inverting the bounded bets, then restore
the original units. Use exact binomial order intervals for medians.

This comparison estimates the effect of routing on the value of rank
transfer in these streams. Routing also changes within-head interference
and repetition patterns. It cannot isolate a universal effect of address
count. The extra update and lookup controls are descriptive. The primary
decision rule is unchanged.

### Replicating the mean effect of uneven load

The first routing comparison suggested a difference in typical transfer
gains. Its simultaneous intervals for the means were wide. A separate
[replication](bench/suite.py) uses 1,536 new paired seeds starting at
1,059,231. It reuses the generator, ceilings, two routes and all 3,920
probes per route. No seeds from the first comparison enter this report.

Define a gain as four-bit WIGRA recall minus control recall on one
seed and route. Use the same five comparisons for every seed.

| Comparison | Target for the mean |
| --- | --- |
| Uneven gain over fixed rank | Above 1 percentage point |
| Balanced gain over fixed rank | Between −1 and +1 percentage points |
| Uneven minus balanced gain over fixed rank | Above 1 percentage point |
| Uneven gain over write energy | Above 1 percentage point |
| Uneven gain over the Hamming cache | Above 1 percentage point |

Fixed rank removes transfers. Write energy retains the transfers and
changes the admission price. The Hamming cache tests a different read
rule at the same resource ceilings. The two fixed-rank comparisons and
their interaction ask whether mobility helps selectively under uneven
load. They cannot establish that the interference forecast beats simpler
admission rules.

Use a separate 99% family for the five means with 0.001 in each tail.
Use the same outer envelope of paired Student, percentile and bounded
intervals as in the primary comparison. Use 100,000 paired bootstrap
draws with seed 274363. Rescale only the interaction by two for the
bounded calculation. A target passes if the entire interval lies strictly
inside its target region. It is refuted if the interval lies strictly
outside on one side. Otherwise the comparison is unresolved. On an
all-tie sample of this size the bounded half-width is 0.573 points for
a single route and 1.145 points for the interaction.

**Why use more seeds?** There is a limit even for a different test.
Suppose a paired gain lies in $[-B,B]$. Under an alternative law $F$
with mean $\mu>\theta>-B$, form a null law by drawing from $F$ with
probability $q=(B+\theta)/(B+\mu)$ and returning $-B$ otherwise.
Its mean is $\theta$. For $n$ independent draws, all come from $F$
with probability $q^n$. A test with size at most $\alpha$ for every
law of mean at most $\theta$ therefore has power at most
$\min(1,\alpha/q^n)$ against $F$. For instance, at the original routing
tail probability $0.01/24$ with $B=1$, $\theta=0$ and a hypothetical
mean of 0.03, power with 128 observations cannot exceed 1.84%.
This argument relies only on the support and assumes no additional
structure in the distribution of paired differences.

This replication is conditional on the choice of follow-up question.
Its estimates and decisions do not enter the original primary family.

### Why Hamming lookup can saturate

In the routing comparison the oldest possible target is 127 steps old.
The sign cache can hold 143 entries per head. The [spherical
calculation](THEORY.md#when-random-noise-leaves-sign-lookup-nearly-perfect)
bounds the probability of another code matching the query at least as
well, or of misreading the signed value. Under the idealized continuous
generator, the probability of zero Hamming errors across both routes
and all 1,536 independent streams exceeds 71%. This explains why even
a large number of probes can have little power to distinguish very
accurate lookup rules here. The calculation covers random noise only.

Recompute the bounds in rational arithmetic with
`python -m bench.isotropic`.

### Diagnosing obsolete answers on Bolt

The descriptive [overwrite replay](bench/overwrite.py) reuses the 40
two-write prefixes from the primary recall comparison. It asks whether a
wrong answer is the previous letter for that record or an unrelated one.
The three policies are dense attention, WIGRA and the best primary recall
control. This analysis was motivated by the observed errors.

For every policy, encode the full 2,048-token prefix once. Evaluate the
intact cache, then separately delete the 16 old or the 16 new letter
positions from each global key and value matrix after reconstruction.
Keep the original rotary positions, all other contextual representations
and the local windows. The two deletions use the same number of rows.
The diagnostic uses privileged record boundaries. It does not measure
the performance of an implementable eviction policy. Other tokens may
still carry information from the deleted entries.

The [choice scorer](bench/bolt_eval.py) breaks ties among candidate
letters in alphabetical order. Full-vocabulary scoring breaks ties by
token ID. A correct full-vocabulary choice can therefore lose a tie in
the restricted comparison.

The two masks record correct and obsolete choices among 26 letters.
The report also gives the mean log probability ratio of the latest to
the old letter, and the mean probability of the latest after restricting
each prediction to those two choices. Verify the intact choices and
losses against the original run by analyzing both tables together.

```sh
python -m bench.suite "$DATA" "$OUT" bolt_overwrite
python -m bench.report "$OUT" overwrite.json bolt_recall bolt_overwrite
```

### Forecast accuracy and action quality

A better sensitivity forecast can leave the chosen action unchanged.
It can also change which head receives a column without improving
later reads. Compare the forecast with the training mean on dense
trajectories and compare its selected actions with static pricing on
the [same incoming states](THEORY.md#one-action-evaluation-after-packing).

For article $i$, let $X_i$ be reference loss and $G_i$ the reduction
from using live estimates. Two descriptive summaries answer different
questions. Pooling gives $\sum_i G_i/\sum_i X_i$, weighting articles
by reference loss. Averaging $G_i/X_i$ weights every article equally.
Report both for log sensitivity squared error, future read loss summed
over the three replay layers, and future read loss at each layer. Also
report the range of pooled estimates obtained by omitting one article.

The [analysis](bench/inference.py) keeps all writes and overlapping
horizons from one article together. For the pooled reduction, use the
outer envelope of a paired percentile interval and Fieller's interval.
The latter inverts a Student test on $G_i-rX_i$ for a proposed reduction
$r$. With $n$ articles and sample standard deviation $s$, retain

$$
|\bar G-r\bar X| \le t_{n-1,1-p}\,s(G-rX)/\sqrt{n}.
$$

If this set is unbounded, report no finite pooled interval. For the
article mean, combine the paired percentile and Student intervals.
Use 100,000 bootstrap draws with seed 235381 and $p=0.05/20$ per tail
across ten estimates. This is an exploratory analysis chosen after
inspecting the pooled losses. Its approximate 95% family intervals
cover the specified contrasts under the sampling assumptions and
do not account for the choice of analysis.

```sh
python -m bench.report "$OUT" forecast_effects.json forecast replay
```

### Sensitivity to head prices

The [stability certificate](THEORY.md#how-a-prediction-error-can-change-the-allocation)
uses at most three candidate changes of each size. It checks in linear
time whether the current removals minimize the total charge and how far
the head prices can move independently without losing optimality.

The [diagnostic](bench/stability.py) revisits the same RWKV writes as
the pricing analysis. For each write, optimize the forecast after packing.
Keep the incoming factors and packed choices fixed. Perturb the 32 head
multipliers independently by up to 1%, 5% and 20%. Count the decisions
that remain optimal under every perturbation and sum the largest possible
excess cost at each radius. A separate dynamic program checks the exact
rational signs. Also count changes from setting all live multipliers to
one while retaining the fitted quota prior.

This is a descriptive sensitivity analysis motivated by the pricing
results. Each write can have a different worst perturbation. The
calculation makes no assumption about the actual frequency of such
errors and runs outside the timing measurements.

```sh
python -m bench.suite "$DATA" "$OUT" stability
python -m bench.report "$OUT" sensitivity.json pricing stability
```

### Transfer to scientific papers

Does the live forecast help when both policies already move capacity?
The [transfer study](bench/domain.py) asks this on
[QASPER](https://huggingface.co/datasets/allenai/qasper)
([Dasigi et al., 2021](https://aclanthology.org/2021.naacl-main.365/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
It follows the WikiText comparisons and uses the original fitted arrays.
The two families below have separate error budgets and leave the primary
decision unchanged. Both are conditional on the choice of these follow-up
questions.

**Language modeling.** Use all test papers with at least 8,192 Unicode
characters of body text after stripping paragraphs, dropping empty ones
and joining with double newlines. Both models take the start of the same
397 papers. RWKV scores 512 predictions from an empty state. Bolt encodes
1,024 tokens and scores 64 continuations as on PG-19. Dense runs supply
references. The caps remain 2,304 bytes per recurrent head on average
and 3.125 bits per global KV scalar.

Use the [native and array implementations](bench/suite.py) to compare
`causal16` with `adaptive16` and `guarded` with `guardrate`. The NumPy
implementations share frozen calibration, tokenization and model
projections. They reimplement allocation and compression. They have no
compute certificate. Test the following seven paired contrasts together.

| Contrast | Number | Positive direction |
| --- | ---: | --- |
| RWKV, each implementation | 2 | Control NLL minus WIGRA NLL exceeds $-\log(0.995)$ |
| Bolt, each implementation | 2 | 0.95 times control KL exceeds WIGRA KL |
| Bolt, native KIVI-64 | 1 | WIGRA NLL exceeds KIVI-64 NLL |
| Native minus NumPy effect, each model | 2 | The unscaled control loss minus WIGRA loss is larger with native code |

Use NLL for the RWKV interaction and KL for the Bolt interaction. An
interval spanning zero for an interaction cannot establish equivalence.

**Reading intervention.** The [derived binary task](bench/papers.py)
uses the first eligible question per paper, independent of the language
length filter. Require at least two annotators, unanimous Yes or No,
and nonempty evidence from each annotator matching body paragraphs
exactly after stripping. Use the union of cited paragraphs in paper order
once each. Allow up to 768 evidence tokens and 96 question tokens. Require
enough remaining text from the same paper to fill a 2,048-token prompt,
even when the evidence is absent.

Use the start of the remaining text as common background. Pick a uniform
token boundary that leaves at least 512 trailing background tokens. Insert
the evidence there, or replace it with the same number of tokens from
immediately after the common background. Keep the delimiters, position,
question and gold label fixed. The cache is encoded before the question.
Score the next token among Yes and No. Replacement can retain other clues
and need not be coherent at the cuts. This is a test of sensitivity to
annotated evidence, outside the official QASPER task.

In the second family, use paired changes in accuracy and binary NLL for
five comparisons. Measure support versus replacement for dense Bolt and
`guarded`. With support present, compare `guarded` with `guardrate`,
`kivi32` and `kivi64`. Orient all ten differences toward improvement
and use zero as the threshold. Report the constant-answer baseline.

**Uncertainty.** Use one unit per paper and the same interval envelope
as in the primary analysis, including the bounded interval for accuracy.
Target 99% simultaneous coverage within each family, using 0.01/14 or
0.01/20 per tail respectively. Use 300,000 paired bootstrap resamples in
increasing paper index order, with seeds 139169 and 378661 respectively.
Report above or below the threshold only if the entire interval is on
that side. Otherwise leave the direction unresolved. The unbounded loss
intervals use large-sample approximations.

```sh
python -m bench.assets "$DATA" papers
python -m bench.passages "$DATA" --papers
python -m bench.suite "$DATA" "$OUT" paper_rwkv paper_causal paper_adaptive paper_bolt paper_qa
python -m bench.report "$OUT" transfer.json paper_rwkv paper_causal paper_adaptive paper_bolt paper_qa
```

### Depth experiment

This follow-up uses [128 papers](bench/loop_cost.py) from the QASPER
validation partition, outside the test partition used above. Among the
209 rows from index 64 onward with at least 8,192 body characters, take
the first 128 in a NumPy permutation seeded with 411907. Rows below 64
are excluded from scoring. The per-channel gates use the first 128
content tokens of each of the 12 WikiText training passages used for
Bolt calibration. They regress the hidden state after layer 29 for each
order independently.

Across 133,248 overlapping windows of 16 natural-text tokens, none
match the 12 WikiText calibration passages. The QASPER test passages
share 608 windows and no paper IDs. Of the 4,096 windows ending on
scored tokens, 14 occur in those test passages. Keep all 128 papers
and repeat the mean loss comparison after dropping the two affected
papers. The [overlap check](bench/loop_tasks.py) cannot measure
contamination of the pretrained checkpoint.

**Neither selected loop met the joint quality target.** Both increased
natural-text perplexity. These tests reuse frozen Bolt layers and leave
open how a model trained with a repeated core would perform. The
[paired results](results/depth/summary.json) compare each path with the
strongest other policy at or below its call limit.

| Calls | Test | Selected path | Leading alternative | Gain [99%] | Decision |
| ---: | --- | --- | --- | ---: | --- |
| 35 | Two-hop | `visits_anchor` 101/1,024 | `kivi32_stock` 589/1,024 | −47.66 [−54.49, −33.73] | Refuted |
| 35 | Text PPL | `visits_anchor` 41,268.93 | `guarded_stock` 41.80 | −6.895 [−7.433, −6.357] | Refuted |
| 40 | Two-hop | `guarded_cycle` 486/1,024 | `kivi32_stock` 589/1,024 | −10.06 [−19.11, 0.53] | Refuted |
| 40 | Text PPL | `guarded_cycle` 539.35 | `guarded_stock` 41.80 | −2.558 [−2.933, −2.182] | Refuted |

Gains are percentage points for two-hop recall and nats of loss
avoided per token for text. Lower perplexity is better. Pairing each
half step with its repeat gave 59.63 perplexity at 40 calls.
The [second implementation](results/depth/replica.csv) matched rank and
precision totals on 312 of 312 rows. It changed the hit indicator on
13 of 1,664 lookup predictions.

For 16 answers, the median [time ratios](results/depth/timing.csv) to
ordinary guarded decoding were 1.016 [0.986, 1.091] for the folded
path and 1.138 [1.043, 1.191] for the cyclic path. These are answer
times alone with 95% intervals over repeated rounds on one prompt.

The [two workloads](bench/loop_tasks.py) share the same paper IDs.

* **Lookup.** In a 1,024-token prompt, eight files map to eight bins.
  Each bin maps to a single letter. Four letters are superseded by later
  assignments. All inserted facts precede the final 512 background
  tokens. Each prompt branches into eight direct bin questions and eight
  corresponding two-hop file questions. Score the last position against
  the 26 space-prefixed uppercase letters using the tied head and softcap
  in FP32. Positions 0–3 in each response mask correspond to updated bins.
  A stale answer is the superseded letter. This is constrained retrieval.
* **Natural text.** Use an unmodified 1,024-token prefix, followed by
  32 teacher-forced inputs and the full softcapped vocabulary. The first
  scored target follows the first suffix input.

Each [configuration](bench/loop_eval.py) uses the same dense prefill.
The global prefix cap is 1,228,800 bytes, including metadata. Report
dense KV separately. The eligible codecs are `guarded`, its prior-only
control `guardrate` and the KIVI group size with the best relevant
observed primary score, 32 on lookup and 64 on text loss. The four
folded schedules also admit `visits`, which prices the repeated read
using the same probe count. Relative to `guarded`, `moved` counts
reassigned bit planes and `flips` counts directions crossing zero
precision. The temporary copy of the last source's observation tensor
in `visits` adds 1,310,720 workspace bytes during allocation. It is
released before decoding. All six-component vectors are in key then value order for
layers 4, 9 and 14.

At 35 decoder calls the target is `visits_anchor`. At 40 the target is
`guarded_cycle`. Each must beat every other eligible configuration at
or below its cap, including ordinary single-pass decoding. The paired
orders control for matrix products, attention dimensions, interpolation
and gate storage. The 35-call cap allows one channel mix. The 40-call
cap allows ten. The [product bounds](bench/loop_cost.py) count each
standalone configuration, including cache reconstruction and attention,
excluding common dense prefill and scalar operations. The lookup cost
covers all 16 branches together, so it is repeated on the two answer
rows. Quality evaluation reuses identical hidden states. Timing executes
each schedule separately.

The [statistical plan](bench/loop_cost.py) has four endpoints. At each
cap, test a one percentage point increase in two-hop recall and a 0.5%
relative decrease in natural-text perplexity. Both must pass to support
that cap. Use a separate 99% family level across 96 contrasts, with the
same paired interval rules as the primary analysis and 500,000 resamples
of whole papers. Direct recall, obsolete letters, choice loss and
timings are descriptive. The two caps and this family leave the original
study unchanged.

An [additional implementation](bench/loop_replica.py) uses the
independent NumPy allocator and captures the stock decoder's inputs
to replay the middle layers. It runs the entire question prefix through
all 35 layers. Every sixteenth selected paper, starting with the first
in index order, is evaluated on all 13 schedules for `guarded` and
`visits` combined. The two implementations share the trained model,
tokenizer, calibration and examples. This numerical check is outside
the product cap.

After fitting the Bolt transforms and responses above, run the following
in a fresh output directory. Use an idle machine for timing.

```sh
python -m bench.assets "$DATA" papers
python -m bench.anchor "$DATA" --threads 2
mkdir "$DATA/depth"
python -m bench.loop_eval "$DATA" "$DATA/depth/ledger.csv" ledger
python -m bench.loop_eval "$DATA" "$DATA/depth/text.csv" text
python -m bench.loop_replica "$DATA" "$DATA/depth/replica.csv"
python -m bench.loop_timing "$DATA" "$DATA/depth/timing.csv"
python -m bench.loop_report "$DATA/depth" --output "$DATA/depth/summary.json"
```

The timing workload is validation row 0, excluded from quality analysis.
After one warm-up, each of 15 rounds permutes the stages of the same
four-thread workload. Report the median answer time, the median sum of
separately timed stages and the paired time ratio to the corresponding
stock decoder. Use `guarded` as the stock comparator for `visits`. The
stages have prebuilt inputs, so the sum estimates a batch cost and does
not measure end-to-end service latency. Timing intervals describe
variation on one machine and prompt. Weight storage counts unique
parameter tensors, including addressable file-backed weights. It differs
from resident memory. It excludes 35 BF16 scalar buffers, one per layer.
Static bytes count numerical tables and gates.

#### What changes when a layer is used twice?

The [intervention analysis](bench/loop_effects.py) uses the same 128
paper clusters. Its 12 comparisons have four outcomes each. Higher
utility means higher direct recall, higher file recall, a larger file
minus direct difference or lower full-vocabulary loss. A shift in the
difference can come from a drop in direct recall. It does not by
itself show improved reasoning.

With the guarded codec, separate the 35-call change into replacing a
block, fitting the gate and repricing the cache. Separate the 40-call
change into repeating a block and damping the residuals. Compare order
at each depth using identical layer multisets, and compare per-layer
with whole-block damping. Finally, compare the gains from the anchored
and damped paths over stock under guarded compression with those under
dense KV and the prior-only codec. These last four contrasts hold
the path fixed across codecs.

Use a separate 99% family over 48 two-sided contrasts, with 300,000
whole-paper bootstrap resamples, Student intervals and the same bounded
betting interval for recall. Each difference across question types or
codecs doubles the support radius before normalization. These intervals
do not change the four depth decisions.

The [routing ceilings](THEORY.md#limits-of-selecting-a-depth-schedule)
give credit if any eligible path recovers the answer. They also report
the best achievable hit count when all eight questions of one kind in
a paper must use the same path. These bounds use the answers and apply
to the recorded outputs only.

#### Can layer order close the perplexity gap?

This [exploratory analysis](bench/interleave.py) reuses the same 128 text
passages after examining the paired and cyclic results. With guarded KV
fixed, interleave two copies of layers 20–24 in every way that preserves
the ascending order within each copy. Use a half step after each call,
then apply layers 25–34 normally. All 42 distinct orders use 40 calls,
ten mixes and the same product count. The [runner](bench/interleave_eval.py)
shares computation across common prefixes only to collect the predictions.
It also reruns the 35-call reference. The checker requires exact agreement
with the earlier stock, paired and cyclic scores on every paper.

Of the [42 orders](results/interleaving/summary.json), immediately
repeating each layer (`aabbccddee`) gave the lowest perplexity at
59.63. Ordinary decoding scored 41.80. Even with the correct targets in
hand, choosing one loop per paper could only reach 52.77. Allowing one
switch within a paper gave 42.43. Two switches gave 35.99, the first
allowance to clear the 0.5% improvement target. Selecting a loop for
each token reached 15.95. These hindsight bounds use only the
[recorded loop predictions](results/interleaving/orders.csv).

For each limit from one to 32 contiguous runs of an order per paper,
compute the [lowest possible loss](THEORY.md#interleaving-two-passes)
after seeing all the answers. Report the best single order separately.
These bounds apply to selectors of the recorded predictions. Changing
the readout, adapting the layer weights or mixing the output distributions
changes the question. This reuse of the evaluation sample cannot establish
a new held-out gain.

```sh
mkdir "$DATA/interleaving"
python -m bench.interleave_eval "$DATA" "$DATA/interleaving/orders.csv"
python -m bench.interleave "$DATA/interleaving" --base "$DATA" \
    --output "$DATA/interleaving/summary.json"
```

### Which questions get another pass?

A separate [routing experiment](bench/route_cost.py) uses the remaining
81 eligible validation papers. They share no paper IDs with the
128-paper depth experiment or the QASPER test set. Use the same
lookup construction and the same `guarded` prefix for every method.
Within each group of eight direct or eight two-hop questions, permute
the rows with a seed independent of the answers. Select exactly four
for `cycle` and send the rest through `stock`. This is a batch policy.
It assumes all questions in a group are available together.

**The one-point target remains unresolved.** The [Fisher selector](results/routing/summary.json)
answered 328 of 648 two-hop questions correctly, compared with 360 for
ordinary decoding. The difference was −4.94 [−16.63, 7.84] percentage
points at the 99% family level. Uniform allocation had an expected
337.5 hits. Knowing both outcomes would allow 382 hits at the same
quota. Regrouping the selected rows reproduced the final hidden
states exactly on these 81 papers.

On the fixed timing batch, the median ratio of Fisher to ordinary
answer time was 1.189 with a 95% interval of [1.138, 1.220].
See the [paired timings](results/routing/timing.csv).

The [selector](wigra/route.py) applies the final norm and the 26-letter
head after layers 14 and 19. Rank questions by the variance of the
logit change under the later probability distribution. This is the
[Fisher approximation](THEORY.md#allocating-a-fixed-number-of-extra-passes)
to the KL cost of continuing that change. Compare it to unweighted
logit variance, entropy, the smallest top-two probability gap, the
reverse Fisher ranking and a uniform draw. Each selector receives both
probes. All masks are fixed before computing either alternative.
Compare to ordinary decoding as well. Running `cycle` on all rows
exceeds the budget and serves as a reference.

* **Compute.** Each selector spends 600 decoder layer calls on the
  16 answer tokens and mixes 122,880 hidden coordinates. The product
  bound is 259,484,172,288 including the known suffix, attention,
  cache reconstruction, final head and 1,277,952 probe products.
  Prefix encoding adds at most 3,725,000,704 products after common
  prefill. Timing includes normalization, selection and regrouping.
* **Space.** The prefix cap and cursor are unchanged. The common
  readout retains 49,152 bytes for the earlier hidden state. Compact
  dispatch reorders only the private suffixes in the attention
  workspace. The largest live gathered tensor payload is 376,832
  bytes versus 21,516,288 for a full gather of eight rows. Both
  figures exclude indices, outputs and the underlying model and KV
  workspace. Check equality of the two Fisher implementations on every
  batch. Record any hidden-state differences from full-batch fixed paths
  in `different`, and extra visits in `extended`, in original order.
* **Decision.** Test a one percentage point improvement in two-hop
  recall over all six eligible alternatives. Supporting endpoints are
  a one point improvement in direct recall and a 0.5% reduction in
  two-hop 26-choice perplexity. Use one 99% family over 18 comparisons,
  with 250,000 resamples of whole papers and the same interval rules
  as the primary study. The expected uniform and best hindsight hit
  counts condition on fixed-path predictions. Only the realized
  routed scores enter the comparisons.

Use the Bolt transforms, responses and paper data from the depth study.
The four-thread timer
uses one separate paper, one warm-up round and 15 randomized
rounds. It measures the 16 final answers after priming, including
both probes for each selector. `gather` uses the full-copy Fisher path.

```bash
mkdir "$DATA/routing"
python -m bench.route_eval "$DATA" "$DATA/routing/routing.csv"
python -m bench.route_eval "$DATA" "$DATA/routing/timing.csv" --timing
python -m bench.route_report "$DATA/routing" --output "$DATA/routing/summary.json"
```

### Predicting the gain from another pass

The [benefit experiment](bench/benefit.py) asks two questions. Does the
Fisher selector replicate against its six eligible controls? Can a
policy trained on paired outcomes beat those seven policies, a forced
quota and a randomized policy with the same number of passes?

The [transfer study](results/benefit/summary.json) uses 6,776 new
two-hop questions. The table gives counts of correct answers and the
gap from the strongest eligible alternative in percentage points.

| Selector | Leading alternative | Gain [99%] | Decision |
| --- | --- | ---: | --- |
| `fisher` 3,514 | `stock` 3,782 | −3.96 [−5.41, −2.45] | Refuted |
| `gain` 3,782 | `stock` 3,782 | 0.00 [−1.17, 1.17] | Unresolved |

The fitted selector predicted a loss on every two-hop question.
The predicted change in accuracy ranged from −18.99 to −0.49 percentage
points. It used no extra two-hop passes. Its hit indicators matched
ordinary decoding and the count-matched random policy on all 6,776
questions. Forcing four extra passes per group reduced correct answers
to 3,535. The advantage of the optional quota over the forced quota
was +3.65 [2.16, 5.08] percentage points.

The paired differences against ordinary decoding were all zero. The
Student and bootstrap intervals collapsed to zero. The bounded
interval determines the limits for `gain` in the table. A [sensitivity calculation](THEORY.md#when-every-paper-ties)
explains why the planned rule needs at least 997 independent papers
to exclude a one-point gain on an all-tie sample.

On direct questions, the fitted selector used 147 extra passes. It
scored 5,429 correct against 5,440 for ordinary decoding. Across all nine
selectors and both tasks, regrouping changed 248 of 121,968 final
hidden states. All differences occurred on branches containing a
single question (`calls = 565` and `extended = 1` at that position).
Neither correctness nor stale-answer flags changed.

Across 31 paired prompts the median ratio of fitted to ordinary
answer time was 0.993 with a 95% interval of [0.932, 1.042].
See the [timings](results/benefit/timing.csv) and [observed answers](results/benefit/outcomes.csv).

* **Fit.** Use all 209 validation backgrounds from the two preceding
  experiments. Pair the guarded stock and cycle answers for each
  question. Before dispatch, collect 12 [probe features](bench/benefit_eval.py)
  from the same two layers as Fisher. They measure uncertainty,
  disagreement between layers and movement of the leading answer.
  Regress the difference of the two hit indicators on standardized
  features. Minimize mean squared error plus 1/16 times the squared
  slope norm. Fit separate regressions for direct and two-hop questions
  with unpenalized intercepts.
* **Decide.** In each group of eight, `gain` takes up to four positive
  predictions in descending order. `quota` always takes four, including
  predicted losses if needed. `count` takes the same number as `gain`
  in the independently permuted input order. All three have 208 bytes
  of fitted coefficients. The cap is 600 decoder calls and
  259,484,172,480 matrix products, including 192 for scoring. The common
  prefill, prefix encoding and scalar operations use the same accounting
  as the original selectors. See the [selection bound](THEORY.md#predicting-the-value-of-a-pass).
* **Transfer.** Reserve QASPER's training split as new background text.
  None enters either fit. Keep the first occurrence of each 512-token
  opening among papers with at least 8,192 body characters. This leaves
  847 of 888 papers with no shared IDs or such openings among the eligible
  test and validation passages. Add 1,000,000 to each source index for
  record and permutation seeds. Questions and answers are generated.
  This is a follow-up on new contexts for a fixed task, outside QASPER's
  official question answering evaluation.
* **Decide each claim separately.** Compare two-hop accuracy at a
  one percentage point margin. Use a single 99% family over all 15
  contrasts, 300,000 paired whole-paper resamples and the same interval
  rules as the original selectors. The two decisions use the actual
  regrouped outputs. Fixed-path counterfactuals, direct recall, choice
  losses and counts of rescued and broken answers are descriptive.
  Measure all 16 final answers in randomized order on each of 31
  validation papers after warm-up on paper zero. Each ratio pairs the
  two policies on the same prefix.

Start from the Bolt transforms and the two earlier lookup tables under
`results`. To use fresh measurements, put the earlier tables at
`depth/ledger.csv` and `routing/routing.csv` under a common directory
and supply it with `--base` to evaluation, timing and reporting.
The fit command collects pre-dispatch features. Evaluation fits the
coefficients using only the earlier outcomes. Run timing in isolation.

```sh
python -m bench.benefit_eval "$DATA" prepare
python -m bench.benefit_eval "$DATA" fit "$DATA/benefit"
python -m bench.benefit_eval "$DATA" evaluate "$DATA/benefit"
python -m bench.benefit_eval "$DATA" timing "$DATA/benefit"
python -m bench.benefit_report "$DATA/benefit" --output "$DATA/benefit/summary.json"
```

### Paired layers and updated records

The [paired-layer replication](bench/paired_depth.py) tests whether
the effect of pairing half steps differs between records with one
assignment and records with a subsequent correction. This question
arose from the 128 validation papers. The same layer order also
competes on overall two-hop recall.

Take the first 512 backgrounds from a permutation of the 847 transfer
papers seeded with 639017. Generate new files, bins, letters and
positions by adding 2,000,000 to each source index. The two experiments
share background texts. Their generated records and their statistical
decisions are separate. Freeze all choices before scoring either set.
With a within-paper standard deviation of 0.20, 512 papers give a
paired Student half-width of about three percentage points at this
family level. The combined interval may be wider.

* The target is `guarded_pair`. Compare it with ordinary decoding
  under `guarded`, `guardrate` and KIVI-32, paired decoding under
  `guardrate` and KIVI-32 and cyclic decoding under `guarded`. Use
  the 40-call budget of the [depth experiment](#depth-experiment)
  including the same prefix, precision and product limits. Each of
  the six overall two-hop comparisons has a one-point recall margin.
* For each codec, subtract ordinary recall from paired recall on the
  four updated records and separately on the four unchanged records.
  Test their difference, updated minus unchanged. For `guarded`, also
  test those two individual effects and the change in direct recall
  over all eight bins. The split replicates only if the guarded
  interval on updates is entirely positive, the interval on unchanged
  records entirely negative and the difference entirely positive.
* Use one 99% family for all 12 contrasts. Compute paired Student,
  whole-paper bootstrap and bounded betting intervals, then take the
  outer limits. Use 300,000 common resamples. Divide differences of
  effects by two before applying the bounded procedure and rescale
  afterwards. This compares read orders within record types. A
  correction also changes the number and positions of the writes,
  so the difference cannot isolate a specific cause of interference.

On the new records, paired guarded decoding answered
2,288 of 4,096 two-hop questions correctly. The leading alternative,
`kivi32_stock`, answered 2,338. The overall effect against
the strongest control was −1.22 [−3.77, 1.38] percentage points.
The one-point target was **unresolved**.

| Paired minus ordinary with guarded KV | Recall change in points [99%] |
| --- | ---: |
| Updated files | +2.39 [−0.89, 5.81] |
| Unchanged files | −2.20 [−4.44, 0.04] |
| Difference of those changes | +4.59 [−0.08, 9.17] |
| Direct questions | −3.83 [−6.29, −1.29] |

With guarded KV, pairing answered 49 more updated questions and
45 fewer unchanged questions correctly. The intervals did not establish the
predicted split. The difference of the two changes was +4.59
[−0.08, 9.18] points for `guardrate` and +7.28 [2.36, 12.07] for
KIVI-32. The latter reflects 58 more correct updates and 91 fewer
correct unchanged answers, a net loss of 33.
See the [paired answers](results/paired/pairs.csv) and [all contrasts](results/paired/summary.json).

Replaying interrupted batches from the original seeds reproduced
all 742 previously written rows byte for byte.
The analysis counts each paper once.

After preparing the same background data and fits as above, run

```sh
mkdir "$DATA/paired"
python -m bench.paired_depth "$DATA/paired" --data "$DATA" --run pairs.csv
python -m bench.paired_depth "$DATA/paired" --output "$DATA/paired/summary.json"
```

#### Did resampling affect the decision?

For the 512 papers, each of the 12 reported intervals was set by
the bounded component at both ends. Replacing the simulated percentiles
with the [exact empirical bootstrap quantiles](THEORY.md#checking-the-tails-without-simulation)
left all 12 intervals unchanged. The checker also brackets each
bounded endpoint with rational arithmetic.

At zero, the bounded test statistic divided by its rejection threshold
was 0.027 for a gain on updates, 0.822 for a loss on unchanged records
and 0.840 for a positive interaction. Each ratio must exceed
one for this component to exclude zero in the specified direction.

```sh
python -m bench.paired_exact results
```

#### What could a selector recover?

As an exploratory calculation, assign paired visits to four of eight
two-hop questions on each paper. If those four were always the updated
records, guarded allocation would score 2,333 and KIVI-32 would score
2,396. Ordinary KIVI-32 scored 2,338. These counts combine the recorded
answers and assume update status is known.

One swap moves paired visits from an updated record to an unchanged
one on the same paper. Even with the labels, guarded allocation needs
at least 45 swaps to beat ordinary KIVI-32 by one percentage point.
For KIVI-32, nine swaps can already erase that margin. The
[sharp bounds](THEORY.md#when-is-it-enough-to-recognize-an-update)
apply to this fixed set of answers. There is no new inference run or
change to the statistical decisions.

```sh
python -m bench.paired_limits results/paired --swaps 9
```

#### Do the results depend on how the cache is read?

The [implementation comparison](bench/precision_eval.py) fixes the same
512 papers, assignments, questions, frozen weights, dense prefill and
letter scorer. It crosses two ways of storing and reconstructing the
prefix with two ways of executing the suffix. The published comparison
in `results/paired` supplies the original combination.

* `hooks` keeps the original cache. It runs the full decoder on the
  earlier suffix positions. At the last position, hooks save the layer
  inputs used to replay the cyclic and paired orders.
* `numpy` keeps the original readout. It uses the separate
  [NumPy and SciPy implementation](bench/bolt_replica.py) with FP64
  projections, heap allocation and explicit Hadamard matrices. For
  KIVI-32 it groups and packs the two-bit codes independently in NumPy.
* `both` uses these alternative caches with hooks.
* `indices` changes only the quantizer indices on directions with the
  same positive width in both implementations. Directions with
  different widths keep the original codes. The original ranks, norms,
  means, reconstruction arithmetic and readout stay fixed. KIVI-32
  has no such directions and repeats the original run.

Both WIGRA policies assigned identical widths to every direction in
both implementations. Across the two policies, just 3,240 of
3,099,610,112 indices differed. Changing only these indices changed
5.63% of the decoded BF16 entries. [One code](THEORY.md#how-far-can-a-single-code-change-travel)
can affect an entire matrix. Rebuilding the full packet changed 5.69%
of the entries. All 512 KIVI-32 reconstructions agreed exactly.

| Change from original | Changed hit indicators | Paired guarded hits | Gain over ordinary KIVI-32, points |
| --- | ---: | ---: | ---: |
| Hooks only | 0 | 2,288 | −1.22 [−3.77, 1.38] |
| Indices only | 133 | 2,290 | −1.17 [−3.72, 1.41] |
| NumPy only | 148 | 2,292 | −1.12 [−3.69, 1.49] |
| Both | 148 | 2,292 | −1.12 [−3.69, 1.49] |

The first count covers 57,344 answers across all methods and tasks.
The last two columns use the same 4,096 two-hop questions. Ordinary
KIVI-32 answered 2,338 correctly throughout. Of the 133 hit indicators
that flipped under index substitution, only 66 also flipped with the
full NumPy implementation. Changing the suffix execution alone left
every hit, stale indicator and group loss unchanged for either cache.

Each [sensitivity check](results/precision/summary.json) repeats the
12-contrast analysis and nine-swap calculation. All four checks left
the one-point target unresolved and failed to establish the predicted
split. Exact bootstrap percentiles left all 48 intervals unchanged.
The checks share calibration, model execution code and observations
with the original study. Each interval family covers one implementation.
The reference runs fall outside the service budget. Repeating interrupted
batches reproduced 708 rows byte for byte. Each row enters once.

```sh
python -m bench.precision_eval "$DATA" "$DATA/precision"
python -m bench.paired_precision "$DATA/precision" --base results/paired \
  --output "$DATA/precision/summary.json"
python -m bench.paired_exact results --precision
```

### Run the 68-suite comparison

Without suite names, the runner and both analysis commands use the original
protocol. Use `--all` for the 68 suites including the book and scientific
paper follow-ups. The [depth](#depth-experiment) and [routing](#which-questions-get-another-pass) experiments run separately.
Use a fresh output directory. This example assumes that both checkpoints,
all four datasets and the original fitted arrays are ready from the
reproduction commands above. The first two commands add the supplementary
fits. Skip any fit that is already complete.

```sh
python -m bench.stepquant "$DATA" "$DATA/stepquant.npz"
python -m bench.quota "$DATA" "$DATA/calibration.npz" \
  "$DATA/quotas-16-compactx8.npz" --compact --core 16 --pivots 8 --threads 2
python -m bench.suite "$DATA" "$OUT" --all --show
python -m bench.suite "$DATA" "$OUT" --all
python -m bench.evidence "$OUT" --all --export "$CLEAN"
python -m bench.report "$CLEAN" "$CLEAN/summary.json" --all
```

Once the numerical tables are available, verify an evidence directory
and recompute its summary with the [archive checker](bench/archive.py).
The optional input directory checks all eleven fitted arrays by name,
shape, type and numerical contents. These digest checks require bitwise
agreement. Different linear algebra libraries or hardware can produce
small changes in fitted values.

The `measurement_revisions` field in the [manifest](results/manifest.json)
identifies the source commit used to run each table. For example,
`stream_primary` includes the cold-start correction. In a full
Git clone, add `--history` to check that the recorded
revisions belong to the current history and that the primary protocol
matches its original contents. This check reads the protocol without
running code from earlier revisions. Input repository names and pinned
revisions are checked against the [asset list](bench/assets.py). To
verify downloaded files separately, use `bench.assets` in offline mode.

```sh
python -m bench.archive results
python -m bench.archive results --data "$DATA" --history
# Include all follow-ups once the depth gate and paper data are available.
python -m bench.archive results --complete --data "$DATA" --history
python -m bench.assets "$DATA" rwkv bolt wiki pg squad papers --verify-only
```
