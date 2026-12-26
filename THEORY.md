# What a rank is worth at write time

Consider a layer of $H$ independent gated delta heads. Each stores a linear map
$S=XU^\top$ from value to key space, with $U^\top U=I_r$. A read is $S^\top q$.
A **rank unit** is one column of each factor. It bounds matrix rank, even when
columns become dependent. Heads share a pool of $R$ units. All inputs below
are visible by the current token. The allocator never sees the next query.

## Update and interference

With $\lVert k\rVert\leq 1$, $0\leq\alpha\leq 1$, $0\leq\beta\leq 2$, define

$$
A=\alpha(I-\beta kk^\top),\qquad
M=AS+\beta kv^\top.
$$

This is the [gated delta rule](https://arxiv.org/abs/2412.06464).
The squared change due to the write alone, evaluated at queries with second
moment $C$, is $\beta^2 k^\top Ck\,\lVert v-\alpha S^\top k\rVert^2$.
Part of that change is intentional correction. Ranking heads by this quantity
alone can waste capacity on overwrites that fit the existing subspace.

We instead estimate **additional interference caused by enforcing the rank
budget on this write**. For each candidate carried state $N$, the damage is

$$
L_C(N)=\operatorname{tr}((M-N)^\top C(M-N)).
$$

This equals the expected squared read perturbation for second moment $C$.
The output for the current token is always $M^\top q$, before reduction.
An exact interpretation for later reads is possible on a fixed input process.
Let $F_j=A_{t+j}\cdots A_{t+1}$. If the two copies receive the same later
writes without further truncations, the conditional discounted sum of squared
read deviations is $L_C$ with

$$
C=\mathbb E\left[\sum_{j=1}^J \gamma^{j-1} F_j^\top q_{t+j}
q_{t+j}^\top F_j \mid \mathcal F_t\right].
$$

This follows by propagating the state difference linearly. Only a forecast
of this matrix is causal at inference. Identity weighting gives Frobenius
loss and is proportional to expected immediate damage for isotropic probes.
A calibrated diagonal or a head weight changes the forecast. Neither specifies
the future queries of a running language model.

## Expansion and the causal spectral bound

Write $p=U^\top v$, $w=v-Up$, $\rho=\lVert w\rVert$. For a nonzero innovation,

$$
M=BV^\top,\qquad
B=[AX+\beta kp^\top,\ \beta\rho k],\qquad V=[U,\ w/\rho].
$$

Omit the extra column for a zero write or zero residual. Expansion costs
$O((r+1)(d_k+d_v))$ and introduces at most one new rank per head.
The commutation with right projection and single-plane approximation follow
[Krivorotov et al.](https://arxiv.org/abs/2612.02307). Related work uses
[online subspace rotation](https://arxiv.org/abs/2612.27979) or
[preconditions the write direction](https://arxiv.org/abs/2611.34985).
Our question is when to **transfer** a unit between heads.

**Proposition 1.** For prescribed positive definite $C_h$ and the *same
incoming represented states*, a causal oracle for one compression decision
is obtained by pooling squared singular values of $C_h^{1/2} B_h$. Reserve
each head's minimum (clipped to its available rank), exclude components above
its cap and retain the largest remaining values that fit. The sum of all
discarded values is a lower bound on the loss of any representation under
these matrix rank limits.

*Proof.* Right multiplication by $V^\top$ preserves the nonzero singular
values. Left multiplication by $C^{1/2}$ preserves rank and converts the
objective to squared Frobenius distance. By Eckart–Young the best rank-$s$
error is the sum of the squared singular values after $s$. Taking the largest
marginals is feasible since each list is ordered. An exchange of any smaller
retained marginal for a larger feasible one improves the objective. Invert the
left scaling to realize the bound. This argument uses no future tokens. ∎

It is a bound on a single action, conditional on the current state and metric.
A spectral policy rolling forward on its own states need not bound another
policy's recall. It also need not fit the same arithmetic budget.

## Linear work in the size of the factors

For an expanded head, try pairing each incumbent column $b_i$ with the new
column $z$. Form

$$
G_i=[b_i,z]^\top C[b_i,z],\quad
\ell_i=\tfrac12\left(G_{11}+G_{22}-
\sqrt{(G_{11}-G_{22})^2+4G_{12}^2}\right).
$$

The smaller eigenvalue is the cost of keeping just the leading direction in
that plane. If $a$ is the leading unit eigenvector, the retained pair is
$([b_i,z]a,[V_i,V_{\rm new}]a)$. Choose the plane with smallest $\ell_i$.
This gives three nested actions per head.

1. Grow by one and pay zero.
2. Keep the old rank and pay $\ell=\min_i\ell_i$.
3. Donate one more unit by dropping the cheapest remaining column of the
   rotated factors, paying another $m=\min_j b_j'^\top C b_j'$.

If there is no innovation, permit a single donation. For an empty incumbent
span only the new column can be removed. Respect floors and caps throughout.

**Proposition 2.** The least expensive feasible marginal removals minimize
total forecast loss within this action set.

*Proof.* Errors for directions removed in sequence are orthogonal on the
value side, so their weighted squared norms add. Each untouched column cost
is at least $\ell$, since its two-dimensional minimum cannot exceed its own
diagonal. The retained rotated column costs the larger eigenvalue, also at
least $\ell$. Thus $m\geq\ell$. Apply mandatory removals above the cap and
then take the cheapest remaining removals until the pool fits. Ties preserve
the order within a head. The nondecreasing marginal costs give the same
exchange argument as in Proposition 1. The previous allocation itself is
feasible, so a solution exists when starting within the limits. ∎

There are at most $2H$ offers. A total order on (cost, head, removal
index) makes partial selection unambiguous even at ties. The native
implementation uses `nth_element` for an average of $O(H)$ comparisons.
With diagonal weights the expected work per token is
$O((R+H)(d_k+d_v))$, independent of context length. The FP64
[reference](wigra/reference.py) sorts the offers in $O(H\log H)$.
Its optional SVD oracle explicitly constructs the candidate truncations.

## Limits of the bounds

If $(1-\epsilon)C\preceq\widehat C\preceq(1+\epsilon)C$ with $\epsilon<1$,
the optimizer of forecast loss has true loss at most
$(1+\epsilon)/(1-\epsilon)$ times the best true loss over the **same fixed
candidate set**, by applying the two inequalities to the selected and optimal
actions. For the restricted solver this comparison fixes the candidate
rotations and donation order. It cannot charge their approximation error
to calibration alone.

**Allocation stability.** Keep the list of legal offers fixed, with mandatory
removals already applied. If each forecast differs by at most $\eta$ from
its true marginal, optimizing the forecast incurs at most $2m\eta$ excess
loss where $m$ counts selected offers absent from a true optimum. Subtract
the common terms in the two sums. Each of the remaining sums contains $m$
terms and changes by at most $m\eta$. The forecast optimum has the smaller
forecast sum. In particular, a true gap greater than $2\eta$ at the selection
boundary protects the decision. This assumes the order within each chain
is preserved. Without fixed candidates, changing the metric can also change
the rotation itself.

**No uniform spectral approximation.** In three dimensions take $C=I$,
$V=I$ and $B=[e_1,e_1+\delta e_2,e_3]$ for $\delta>0$, with $e_3$ the
innovation. This is feasible under a unit gated delta write with key and
value $e_3$ and no decay. At rank two either innovation plane costs one.
Replacing the middle column by $e_1$ already gives rank two at cost
$\delta^2$. The optimal spectral cost is no larger. Thus the ratio can
diverge even if the forecast is exact. The empirical oracle comparison
holds incoming factors fixed for this reason.

On identical open-loop inputs, let $E_t$ be dense minus compressed state after
reduction, $D_t=M_t-N_t$. Then $E_t=A_t E_{t-1}+D_t$ and
$\lVert A_t\rVert_2\leq\alpha_t$. Starting from zero,

$$
\lVert E_t\rVert_F \leq \sum_{s=1}^t \lVert D_s\rVert_F
\prod_{j=s+1}^t\alpha_j.
$$

Rounding and packing errors must be included in $D_t$. Finite precision can
break orthogonality, in which case the plane costs are estimates. Neither
proposition gives an end-to-end guarantee under changed downstream inputs,
nonlinear normalization or an adversarial query shift. A query can be chosen
along a discarded direction even when its forecast weight was negligible.

## Generalized transitions

The expansion works for any causal $M=A S + k v^\top$. Replace the
coefficient update with $AX+kp^\top$ and the innovation with $\rho k$.
The native `affine` entry point uses $A=\operatorname{diag}(w)+l r^\top$.
This includes the transposed [RWKV-7](https://arxiv.org/abs/2503.14456)
state update. Its local rank losses obey the same propositions. In the
propagation bound use $\lVert A_j\rVert_2$ in place of $\alpha_j$.
A contraction is no longer automatic.

## Storage

For $b\in\{4,8,16,32\}$, put
$P_b(d)=\lceil bd/8\rceil + 4\,\mathbf 1_{b<16}$ bytes.
The native pool reserves $R(P_b(d_k)+P_b(d_v))+4H$ bytes including per-head
counts. A two-pass compaction moves packed columns in place. Only one head is
unpacked at a time. The scratch buffers hold at most two packed alternatives
per head, one head's expanded FP32 factors and linear-size auxiliary arrays.
The spectral comparator also allocates a square Gram matrix and LAPACK work
space. Library code, allocator bookkeeping, Python objects, inputs, outputs and
optional traces are outside these buffer sizes.

For integer packing we round coordinates against a symmetric absmax grid
with limits 7 or 127. A value-side basis vector is rescaled to unit norm
after rounding. For an INT4 coefficient row $x$ with integer codes $z$ we
fit the scale $x^\top z / (z^\top z)$ for nonzero $z$. This is the
least-squares amplitude for those codes and cannot increase the row norm.
It does not guarantee mutual orthogonality of the rounded basis.

## A calibrated core and a transferable complement

Let $[E,F]$ be a fixed orthogonal value frame with $c$ columns in $E$.
For $M=AS+kv^\top$, the two blocks are
$ME=A(SE)+k(E^\top v)^\top$ and $MF=A(SF)+k(F^\top v)^\top$.
Consequently a dense coefficient matrix $SE$ evolves independently of
the residual $SF$ on the same input trajectory. Storing a compact factorization
of $SF$ in $d_v-c$ coordinates prevents rounding in the residual basis from
leaking into the core in exact frame arithmetic. The current output is the
sum of both readouts mapped back through $E$ and $F$.

Right orthogonality splits $L_C$ into the sum of the two block losses.
Fix the core representation and condition on its rounding. Propositions 1
and 2 then apply to the complement alone. They give bounds conditional on
this particular core choice. A competing representation can spend the core
bytes differently.

The stream uses

$$
Hc P_b(d_k) + R[P_b(d_k)+P_b(d_v-c)] + 4H
$$

bytes with an adaptive complement. A core-only variant omits the pool and
counts. The full-frame version uses $4Hd_v^2$ static bytes and two frame
transforms per head, costing $O(Hd_v^2)$ in addition to the pool update.
The compact version constructs a different orthogonal completion from a
thin QR factorization of $E$. It stores $c$ half-precision Householder
vectors per head and one FP32 multiplier per reflector. For each rounded
vector $z$ recompute the multiplier $-2/(z^\top z)$, treating a zero
vector as identity. Thus each map is still a reflection in exact arithmetic.
Application in reverse order inverts the transform. This uses
$Hc(2d_v+4)$ static bytes and $O(Hcd_v)$ work. The axis change can affect
a finite-precision trajectory, so each variant needs its own fitted quotas.

Pooling read covariances
across three layers follows the [shared basis method](https://arxiv.org/abs/2612.02307).
A second variant fits each layer separately. The uncentered covariance
uses readouts before normalization, gating and projection.

## Conditional sensitivity in RWKV-7

Let $y$ be the untruncated read of a head, $g$ its output gate, $u$ its
GroupNorm gain and $o_j$ column $j$ of its output projection. Write
$\sigma^2=\operatorname{Var}(y)+\epsilon$ using population variance, and
$w=d_v^{-1}\sum_j g_j^2 u_j^2\Vert o_j\Vert^2$. A scalar approximation
to the squared downstream gain is $w/\sigma^2$. It ignores cross-channel
terms and the directions suppressed by the normalization Jacobian.

On a training trajectory define the per-position read metric

$$
G_t=\sum_{j=1}^{16} 0.9^{j-1}
\frac{w_{t+j}}{\sigma^2_{t+j}} z_jz_j^\top,\qquad
z_j=A_{t+1}^\top\cdots A_{t+j}^\top q_{t+j}.
$$

The static diagonal averages these terms, normalizes the mean entry to one
in each layer and shrinks 5% toward identity. Truncated horizons contribute
their available terms. A separate regression uses positions with a full
horizon to predict the change in log sensitivity. Its label is
$\log(\operatorname{tr} G_t/d_k)$ minus the training mean for that head.
Seven causal features enter in log space, with a small positive floor.

1. Mean squared query, key and value (three features).
2. Mean of one minus the diagonal decay.
3. Mean squared left factor of the rank-one transition.
4. Current $w$ and $\sigma^2$ (two features).

Fit a separate ridge regression per head on standardized inputs with
penalty $0.1\Vert b\Vert^2$ added to mean squared error. At inference,
multiply the static metric by $\exp(\operatorname{clip}(b^\top x,-2,2))$.
The log regression estimates a typical scale. Its exponent can differ from
the arithmetic conditional expectation of sensitivity. Only training uses later queries to fit this
multiplier. The predictor adds $O(H(d_k+d_v))$ work and no stream state.
To obtain variance in frame coordinates, use the read norm and its dot
product with the transformed all-ones vector. That vector, the squared
output gains and the regression parameters count as static storage.

A second independent multiplier may shrink transfers toward calibrated
quotas $r_h^*$ via $(r_h^*+1/2)/(r_h+1/2)$, using the incoming rank $r_h$.
Both multipliers are constant within a head for the current decision.
Neither changes its minimizing plane or the monotone ordering of offers.

The static quotas use separate training documents. For each layer and head
the cost at a sampled rank is the average squared deviation of normalized
readouts from the dense readouts, weighted coordinatewise by
$g_j^2 u_j^2\Vert o_j\Vert^2$. Linear interpolation supplies integer costs
$f_h(r)$ on the unsampled ranks. With $D_0(0)=0$ and other initial entries
infinite, $D_h(b)=\min_r D_{h-1}(b-r)+f_h(r)$, subject to the common
floor and cap, gives the minimum fitted loss for budget $b$. Backtracking
from $b=R$ yields an exact static allocation for this table in
$O(H R r_{\max})$ offline work. This control has the same total number of
factor slots as the online allocator.

## Controlled alternatives

* The one-write adaptation of [FastRebase](https://arxiv.org/abs/2612.28739)
  solves $(B^\top B+\lambda I)s=B^\top z$ with
  $\lambda=10^{-4}\max(1,\lVert B\rVert_F^2/r)$ for incumbent block $B$
  and innovation $z$. A Householder map sends the excluded direction
  $[-s^\top,1]^\top$ to the last axis. The retained span is exactly the
  graph of $s^\top$. Basis-dependent rounding can differ from a QR
  implementation. This control uses fixed rank profiles and a unit rebase
  interval.
* [PACE](https://arxiv.org/abs/2610.29545) motivates a channel-aligned
  rounding control. Each group of $g$ key coordinates has one FP16 scale.
  For a flush interval $p$, the affine adaptation stores $p-1$ pending
  writes, each with four key-width vectors and one value vector in FP16.
  Its per-head bytes are $d_k d_v (b/8+2/g) + 2(p-1)(4d_k+d_v)$,
  plus one shared four-byte counter for $p>1$. It replays the buffer to
  read, with $(p+1)/2$ transitions per token averaged over a full interval.
* The [diagonal interference-aware rule](https://arxiv.org/abs/2611.34985)
  uses $u=(k/D)/(k^\top(k/D))$ as its write direction, with coordinatewise
  division and $D$ initialized to ones. It adds $k^2$ to $D$ after the
  write. It pays for the FP32 diagonal.
* The bounded attention controls read before eviction. FIFO, fixed initial
  sinks, cumulative mass with recent protection and last-attention eviction
  use per-head capacities. A keyed variant replaces byte-identical keys.
  A pooled variant replaces those keys and compares decayed attention mass
  across heads. These controls use explicit packed pairs, counts and any
  persistent scores. They are adaptations to an associative stream, where
  the current write can be absent. For unit inputs the sign variant stores
  one bit per coordinate and decodes at levels $\pm0.797885/\sqrt{d}$.
  A nearest-neighbor control ranks these keys by Hamming distance with a population count
  per 64-bit key. It charges the packed value signs as well as the address.

## Arithmetic budgets

For a diagonal-metric plane update, a conservative upper bound on the
number of scalar multiplications and divisions in a layer is

$$
P(R)=R(14d_k+8d_v+32)+H(20d_k+20d_v+128).
$$

Count the product part of a fused multiply-add once. For each incumbent
the two projection passes use $4d_v$ products. The affine transition and
read need at most $5d_k+d_v+3$. Two weighted inner products for the plane
need $4d_k$. Factor decoding and key re-encoding together use at most
$4d_k+d_v+4$, including the least-squares scale. The remaining per-rank
allowance covers the scalar eigensolve. Per head there is one innovation,
one pair rotation, normalization and at most two alternative encodings,
plus the scalar score modifiers. The head allowance also covers zero writes
and the implicit delta transition. The budget excludes sorting, indexing,
additions, special functions, byte movement and the enclosing model.
Those operations still affect latency.

For a fixed core, replace $d_v$ in $P$ by $d_v-c$. Add per head
$c(10d_k+8)+3d_k+2d_v$ for core updates, $c(4d_v+2)$ for two compact
transforms (or $2d_v^2$ for the full frame), and $4d_k+6d_v+48$ if using
the conditional predictor. The controller picks the largest integer pool
fitting **both** the byte constraint and this arithmetic bound. It rejects
infeasible floors. A comparator using LAPACK receives no plane certificate.
[The accounting code](bench/costs.py) also checks envelopes for direct
matrices, periodic rounding and bounded attention.

## One-action evaluation after packing

For a saturated pool on a frozen trajectory, compare the selected action
to keeping the incoming ranks and to allocating with an unmodulated
training metric. Hold all incoming packets, gates, rotations and offered
actions fixed. Measure each action's residual error $D_h(a)$, including
integer re-encoding, against the untruncated residual. Evaluate
$\sum_h\operatorname{tr}(D_h(a)^\top G_{t,h}D_h(a))$.
Every later query and transition comes from the common dense trajectory.
Core errors are excluded since the intervention only changes the residual.

A stronger **hindsight** comparison minimizes those measured costs over
the same admissible actions. Packing can invalidate the ordering of
marginals. For each head enumerate its feasible removal counts from zero
to two, then use the same dynamic program as for static quotas with a
total equal to the overflow. This gives a lower bound conditional on
the action menu and exact number of removals. Its use of future reads
makes it unavailable at inference. It is separate from Proposition 1,
which is causal and concerns the prescribed metric before packing.
