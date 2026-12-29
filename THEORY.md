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
During startup the oracle can use the attained floors before the write.
This relaxes both the admission priority and the limit on donations,
so its feasible set contains every allowable transfer.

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
span only the new column can be removed. For target floor $f$ and incoming
width $r$, the protected minimum is $\min(f,r)$. An innovation below
the target has priority over ordinary requests. First maximize the number
of such admissions, then minimize the loss. Every head that has reached
its floor keeps at least that many units.

This distinction matters during startup. With four heads, a floor of four
and a pool of sixteen, one active head can initially use the entire pool.
If three others first write together, that head can donate at most one
unit. Admit one request and defer the other two. The current read in
all heads still sees the untruncated update.

**Proposition 2.** Sort removals by admission priority, then by their
marginal loss. Taking the first feasible removals until the pool fits
solves the two objectives above within this action set.

*Proof.* Errors for directions removed in sequence are orthogonal on the
value side, so their weighted squared norms add. Each untouched column cost
is at least $\ell$, since its two-dimensional minimum cannot exceed its own
diagonal. The retained rotated column costs the larger eigenvalue, also at
least $\ell$. Thus $m\geq\ell$. Apply mandatory removals above the cap and
then consider ordinary removals before any that would defer an admission
below the floor. A head below the floor has at most one removable unit.
Thus this priority order respects nesting. Ties preserve the order within
a head. The nondecreasing costs within each tier give the same exchange
argument as in Proposition 1. Reverting every innovation to its incoming
width is feasible. An admission below the floor is deferred only when
all ordinary removals are insufficient. This leaves every feasible
decision under immediate admission unchanged. ∎

There are at most $2H$ offers. A total order on (priority tier, cost, head, removal
index) makes partial selection unambiguous even at ties. The native
implementation uses `nth_element` for an average of $O(H)$ comparisons.
With diagonal weights the expected work per token is
$O((R+H)(d_k+d_v))$, independent of context length. The FP64
[reference](wigra/reference.py) sorts the offers in $O(H\log H)$.
Its optional SVD oracle explicitly constructs the candidate truncations.

### Refining the discarded direction

One pivot is the plane update of Proposition 2. To use a larger compute
allowance, keep the trailing column after the rotation. Pair this residual
with each current incumbent in turn as a candidate, rotate only the best
pair, and repeat up to $J$ pivots. Each rotation applies the same orthogonal
change of coordinates to the key and value factors. Growing the head
still takes the original, unrotated expansion. To hold the width, discard
the final residual. To donate, also discard the cheapest remaining column.
The corresponding fitted fixed-width control uses the same pivots.

**Proposition 3.** For an orthonormal value basis, a fixed metric and no
rounding, every extra pivot weakly decreases the forecast loss for *each*
permitted removal count. The sorted allocation remains optimal on the
refined menu.

*Proof.* Let $c$ be the trailing energy and $m$ the minimum among the
other columns after at least one pivot. We have $c\le m$. The next small
eigenvalue $c'$ cannot exceed $c$. The chosen incumbent gains exactly
$c-c'$ by trace conservation and the other incumbent energies do not
change. Hence $m\le m'\le m+c-c'$. This gives both $c'\le m'$ and
$c'+m'\le c+m$. Argument by induction and the exchange proof of Proposition
2 give the result. The claim is conditional on the same incoming state.
It does not order two rollouts that have already diverged. ∎

**Proposition 4.** Let $G=B^\top C B$ in the original expanded frame,
of dimension $r+1$ with $r>0$. Order its eigenvalues increasingly and write
$D=\lambda_{r+1}-\lambda_1>0$. After $j$ pivots let $v_j$ be the unit trailing
direction in this frame, with $c_j=v_j^\top Gv_j$. Then

$$
c_j-c_{j+1}\ge
\frac{\lVert Gv_j-c_jv_j\rVert^2}{rD}.
$$

In particular, among the first $J$ attempted updates the minimum squared
residual of the eigenvalue equation is at most $rD(c_0-\lambda_1)/J$.
If $c_j<\lambda_2$ then

$$
c_{j+1}-\lambda_1 \le
\left(1-\frac{\lambda_2-c_j}{rD}\right)(c_j-\lambda_1).
$$

*Proof.* The squared couplings to the other $r$ basis vectors sum to the
squared residual above. For a plane with coupling $b$ and eigenvalues
$\ell,u$, the identity $(c_j-\ell)(u-c_j)=b^2$ and $u-c_j\le D$ imply
$c_j-\ell\ge b^2/D$. Selecting the best plane gives at least the progress
at the largest absolute coupling. Sum this inequality for the first
bound. For the second, the spectral theorem gives
$v_j^\top(G-\lambda_1 I)(G-\lambda_2 I)v_j\ge0$. Expanding yields
$\lVert Gv_j-c_jv_j\rVert^2\ge(c_j-\lambda_1)(\lambda_2-c_j)$. ∎

There is no unconditional convergence to the smallest eigenvalue. For
$0<\epsilon<1/2$, take

$$
G=\begin{bmatrix}
1 & 1-\epsilon & 0 \\
1-\epsilon & 1 & 0 \\
0 & 0 & 1/2
\end{bmatrix},\qquad v_0=e_3 .
$$

Every allowed plane keeps the trailing direction at cost $1/2$ even though
the best discarded direction has cost $\epsilon$. The ratio is unbounded
as $\epsilon$ tends to zero. This example is achievable with $C=I$, a
Cholesky factor for $B$ and orthogonal value directions.

With `pivots` from 1 to 16, the native loop stops at a zero trailing cost,
after the first rotation if only one incumbent exists, or from the second
pivot onward when the relative reduction is at most $10^{-6}$. It stages
only the distinct changed columns, normalized and encoded once per
candidate. The extra scratch arrays have space for $(J-1)H$ packed columns,
$JH$ integer indices and a byte per possible incumbent. The arithmetic
allowance above the single-pivot budget is

$$
(J-1)\big[R(2d_k+24)+H(10(d_k+d_v)+128)\big].
$$

This covers one weighted inner product and a two-dimensional solve per
incumbent, one rotation of both factors per head and at most one additional
encoding per head per pivot. For fixed $J$, average time per token remains
linear in the factor sizes. Comparing policies with the same $J$ separates
the effect of transferring rank from the effect of more rotations.

### Which planes should compete?

The counterexample in Proposition 4 hides the cheap direction in two
incumbent columns. We can examine that plane directly. For an expanded
head of width $n\ge2$, call the last column the hub. The star contains
its $n-1$ incident edges. Add a matching between consecutive remaining
columns, $(1,2),(3,4),\ldots$, leaving the last resident unpaired when
necessary. This adds $\lfloor(n-1)/2\rfloor$ edges. A removal may use
any singleton or one edge. Each edge costs one weighted inner product
and a two-dimensional solve once the diagonal is known.

**Sharp single-removal bound.** Let $G=B^\top C B$ have increasing
eigenvalues with spread $D=\lambda_n-\lambda_1>0$. Let $\ell_E$ be
the minimum Rayleigh quotient on the permitted supports. Over all such
positive semidefinite matrices, the largest possible normalized excess
$(\ell_E-\lambda_1)/D$ is

| Permitted edges | Sharp excess |
| --- | --- |
| Star | $1-1/(n-1)$ |
| Star plus the matching | $1-2/n$ |
| All pairs | $1-2/n$ |

The matching uses the minimum number of extra edges needed to achieve
the last bound while retaining the star.

*Proof.* For any unit bottom eigenvector $u$, let
$p=\max_S\sum_{i\in S}u_i^2$ over eligible supports. Its normalized
restriction to a maximizing support has squared overlap $p$ with $u$.
Its excess is at most $D(1-p)$. Equality holds for the optimal support on
$G=\lambda_1 I+D(I-uu^\top)$, since the largest possible squared overlap
is exactly $p$. The choice $\lambda_1=0$ needs only $n-1$ key dimensions.

For the star, the largest incident sum is at least
$u_n^2+(1-u_n^2)/(n-1)$, with minimum $1/(n-1)$ attained by uniform
mass on the residents. For even $n$, the resident pairs and the edge
from the unmatched resident to the hub form a perfect matching. For odd
$n$, assign weight $1/2$ to each edge of the triangle on the hub and
the first two residents, then weight one to each remaining resident
pair. In both cases every vertex has incident weight one. The weighted
edge sums total one, with total weight $n/2$, so $p\ge2/n$. Uniform
mass on all vertices attains equality even for all pairs.

With fewer added edges, $k\ge2$ residents are untouched by any added
edge. Give each
untouched resident mass two, the others mass one and the hub zero, then
normalize. Every eligible support has mass at most $2/(n-1+k)<2/n$.
The same matrix construction proves necessity. ∎

This is a worst-case additive guarantee. A particular excluded pair
can be much better than any checked pair. For $n>2$, even all pairwise
comparisons can incur positive loss at $\lambda_1=0$.

### Optimizing two removals together

Suppose the value frame is orthonormal and the objective is evaluated
before rounding. Each offer removes one direction, either a singleton
priced at $G_{ii}$ or a plane's cheaper direction at the smaller eigenvalue.
Allow two orthogonal removals. If their true supports overlap in one
coordinate, their inner product cannot vanish. If they occupy the same
plane, they remove both coordinates and can be replaced by two singletons.
Thus a minimum-cost pair of disjoint offers is exact for this action set.
The prices add because the removed value directions are orthogonal.

**Linear search.** Find a cheapest offer $e$. First try $e$ and a
cheapest disjoint partner. If an optimal solution has an offer disjoint
from $e$, its other offer can be replaced by $e$ at no higher cost.
Otherwise the optimum meets both ends of $e$ separately. This case
requires $e$ to be an edge. For each endpoint keep the two cheapest
offers touching it and avoiding the opposite endpoint. Each offer on
one side conflicts with at most one offer on the other side, since there
is only one offer per support. Some optimum uses just these lists.
Checking their four possible combinations finishes the search in
$O(n+|E|)$ time. This also covers $n=2$, where the two singletons
can be the only feasible pair.

If the best one- and two-removal prices are $a$ and $b$, then $b\ge2a$.
The marginal list $(a,b-a)$ therefore preserves Proposition 2 even when
the optimal two-removal state uses different axes from the one-removal
state. This menu contains every original plane decision in cost or
improves it, including dropping the surviving rotated column. The
guarantee applies to one action with the same inputs, orthonormal
frame and loss weights. Packing and future reads can change the ordering.

The [native solver](cpp/matching.h) stages the innovation and at most
three alternative rotated columns per head. With no innovation it allows
one donation. The matching policy uses the last resident as the hub
in this case, while the star ablation allows only a singleton donation.
The additional arithmetic allowance for either policy is

$$
R(d_k+32)+H\big[20(d_k+d_v)+256\big].
$$

There are at most $R/2$ extra weighted products and plane solves, plus
two extra rotated, normalized and encoded alternatives per head. The
menu is reused between heads. Three index pairs and staging offsets per head
suffice after scoring. The persistent state is unchanged.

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

### The cost of a hidden next query

A causal decision and a hindsight decision can have very different risks.
Fix the incoming factors and legal actions $\mathcal A$ including any
packing. Let $D_h(a)$ be the actual matrix error of action $a$. Let
$G_h$ be the future open-loop read Gramian and $C_h=\mathbb E[G_h
\mid\mathcal F_t]$. Write $L_G(a)=\sum_h\operatorname{tr}(D_h(a)^\top
G_hD_h(a))$. Then

$$
\mathbb E[\min_{a\in\mathcal A} L_G(a)\mid\mathcal F_t]
\ \le\ \min_{a\in\mathcal A} L_C(a)
\ \le\ \mathbb E[L_G(\pi_t)\mid\mathcal F_t].
$$

For the left inequality, the realized minimum is at most the loss of
each fixed action. For the right, a causal policy $\pi_t$ randomizes over
actions independently of future inputs given its information. Its
conditional risk is a convex combination of their forecast losses.
The middle expression is attainable on a finite menu by minimizing the
conditional mean. If that mean is estimated, the right inequality still
holds for the true conditional oracle. A fitted policy need not attain it.

**Sharp separation.** Consider one $N\times N$ head and a rank cap
$0<R<N$. Start with an exactly represented rank-$R$ diagonal state with
ones in its first $R$ positions. Write $k=v=e_{R+1}$ with
$\alpha=\beta=1$. The candidate now has $R+1$ unit singular values.
The next token has no write or decay and queries one of these $R+1$
coordinates uniformly, independently of the prefix. For every causal
rank-$R$ reconstruction $B$, the mean squared read error is

$$
\frac{1}{R+1}\sum_{i=1}^{R+1}
\lVert e_i-B^\top e_i\rVert^2 \ge \frac{1}{R+1}.
$$

The first $R+1$ rows of $B$ have rank at most $R$, so best rank-$R$
approximation of the corresponding identity rows incurs squared error
at least one. Keeping any $R$ of the directions attains equality.
A hindsight allocator can keep the queried coordinate and incur zero.
The argument also applies to a pool of $R+1$ scalar heads with a total of
$R$ rank units and zero floors, when one uniformly chosen head is read.
Thus even perfect conditional calibration cannot give a universal finite
multiplicative guarantee against future-aware allocation. This bound
concerns squared read error. A nonlinear label decoder can recover the
correct class from a distorted vector.

### A lower bound for complete trajectories

A bound against the previous compressed state can be small even when
earlier writes have already destroyed useful information. We can instead
price the entire error relative to a **label**. This requires a specified
probe law and a linear memory read. The following argument covers all
times, without resetting a policy to an oracle state.

Condition on the prefix and the current write, before the query and its
target are revealed. For one head write the output as
$S^\top z + D^\top q$, with $z=A^\top q$, $D=\beta k v^\top$, and $S$ the
incoming memory. Let $g=y-D^\top q$ for target $y$ and define

$$
C_z=\mathbb E[zz^\top],\qquad J=\mathbb E[zg^\top],\qquad
T=(C_z^\dagger)^{1/2}J,\qquad e=\mathbb E[\|g\|^2].
$$

Expectations are conditional. If no probe is scored, take the whole
loss and all singular values to be zero.

**Proposition 5.** Let $\xi_{hi}$ be the decreasing squared singular
values of $T_h$. At each time remove the entries beyond each head's
cap. From the remaining lists take the largest $R$ entries across heads.
Denote the selected indices by $I$. Then

$$
B_t=\sum_h e_h-\sum_{(h,i)\in I}\xi_{hi}
$$

bounds the conditional expected sum of squared label errors from below
for every incoming allocation of total rank at most $R$. For any causal
policy with this read rule and these rank limits, the expected cumulative
loss is at least $\sum_t\mathbb E[B_t]$. The policy may depend on all past
observations. Its incoming state cannot depend on the new probe beyond
the conditioning information.

*Proof.* A vector in the null space of $C_z$ has zero inner product with
$z$ almost surely. Hence every column of $J$ lies in the range of $C_z$.
Completing the square gives

$$
\mathbb E[\|S^\top z-g\|^2]
=e-\|T\|_F^2+\|C_z^{1/2}S-T\|_F^2 .
$$

A truncated SVD of $T$ stays in that same column space, so the minimizing
transformed matrix can be attained with no increase in rank by applying
the inverse square root on the range. The gain from each retained component
is exactly $\xi_{hi}$. Pooling these gains gives the stated minimum for
unconstrained synthesis. Conditional expectation and addition over time
prove the trajectory bound. ∎

This oracle sees the current write and the conditional law of the probe.
It can reconstruct an arbitrary real matrix afresh for each read. A policy
that has to commit its state one write earlier, use discrete factors, or
limit transfers is more constrained. The oracle is also a relaxation of
a pre-write oracle that must average over the unknown next write before
choosing the matrix. Neither oracle sees the realized question. Nonlinear
address lookup and retained label dictionaries are outside the bound.

The [trajectory evaluator](bench/risk.py) integrates over probes on each
fixed sequence of writes. It reconstructs the eligible address set using
only the write history and the task's sampling rule. Each eligible key
$u$ is chosen uniformly and paired with the value of its latest write.
For a unit key the query is $q=(u+\sigma w)/\|u+\sigma w\|$, with $w$
uniform on the unit sphere. Put $a=\mathbb E[u^\top q]$ and
$b=\mathbb E[(u^\top q)^2]$. Rotation symmetry gives

$$
\mathbb E[q\mid u]=a u,\qquad
\mathbb E[qq^\top\mid u]=b uu^\top+
\frac{1-b}{d-1}(I-uu^\top).
$$

The axial coordinate $x=u^\top w$ has density proportional to
$(1-x^2)^{(d-3)/2}$. Integrate the first two powers of
$(1+\sigma x)/\sqrt{1+2\sigma x+\sigma^2}$ by Gauss-Jacobi quadrature,
checking 32 and 64 nodes against each other. Averaging over the eligible
keys gives the query moment $C$ and the cross moment $F=\mathbb E[qy^\top]$.
Then $J=A^\top(F-CD)$ and $e=\mathbb E\|y\|^2-2\langle F,D\rangle+
\langle D,CD\rangle$. We compute in FP64 using unit-normalized active keys.
The continuous law idealizes floating-point sampling.

For the unit-rate delta update, $A=\alpha P$ with
$P=I-kk^\top$ and $\alpha>0$. Absorb $\alpha$ into $S$.
The implementation uses a Cholesky factor $LL^\top=PCP+kk^\top$,
whitens $P(F-CD)$ with $L^{-1}$ and compares it with $L^\top P(\alpha S)$.
The extra term makes the factorization nonsingular without changing the
quadratic on the range of $P$. For an inactive write $k=0$ and $P=I$.
As a numerical check, each decoded state also predicts the actual sampled
read and the largest coordinate discrepancy is recorded.

For every policy we report the unrestricted linear error, the relaxed
pooled bound, the best use of the occupied slot count, the best use of
the actual per-head widths, and the error of the decoded factors. These
quantities increase weakly in that order. Consecutive gaps isolate the
cost of the rank limit, unused slots, allocation across heads, and the
remaining error at fixed widths. The last includes the writing rule,
previous compression and rounding. A single sampled error can fall below
a conditional expectation. These are squared errors with no implication
of a matching bound on top-1 recall.

### A sharp causal bound with slow transfers

A rank decision can be locally optimal and still leave the wrong head
with most of the capacity after a change in load. The following
two-head problem separates the cost of moving columns from the cost of
learning which head needs them.

Use integers $1\le m<r$, $b=r-m$ and $a\ge r+m$. Two identity maps
of size $a$ share $2r$ columns. After step $t$ the head widths are
$r+x_t$ and $r-x_t$, with integer $x_t$, $|x_t|\le m$ and $|x_t-x_{t-1}|\le1$.
A sign $Z_t$ designates the broad head, first for $+1$ and second for
$-1$. Probe one uniformly random head **after** compression. The broad
head receives a uniformly random coordinate from all $a$ coordinates.
The other head receives one from the first $b$. A probe is a read of
the committed state with no additional write. Given the sign, the draw
is independent of the history and of the committed state.

Conditional on the sign and widths the minimum mean squared error is

$$
L_t^*=\frac{a-r-Z_t x_t}{2a}.
$$

The identity on the broad head costs at least one unit of squared
Frobenius error per missing direction. Both heads can retain the first
$b$ coordinates. These facts give the lower bound and show equality
for coordinate projectors. Crucially, the same projectors can achieve
it for *both* signs at a given width.

**Realizability over time.** Cycle through coordinates $b+1,\ldots,a$
in the same order on both heads. Write $k=v=e_i$ with unit rate and
no decay. This sets row $i$ to the identity row and preserves the dense
identity. Initialize by writing the first $b$ coordinates and sweeping
the cycle. At width $s$, keep the first $b$ coordinates and the $s-b$
most recent distinct cycle entries. The new window is contained in the
old window plus the current write, since a width grows by at most one.
This realizes every admissible path by discarding columns. The writes
carry no information about the load. Arithmetic and storage here are
exact and only the committed rank is charged.

**Optimal tracking.** Suppose the sign flips independently each step
with probability $0<p<1$. Measure gains in mean squared error relative
to equal fixed widths, with a positive gain denoting a reduction. The
largest long-run gains are

$$
g_{\rm seen}=\frac{m}{2a[1+(2m-1)p]},\qquad
g_{\rm delayed}=|1-2p|\,g_{\rm seen}.
$$

The first policy observes $Z_t$ before deciding. The second observes
the sign only after deciding, with $Z_{t-1}$ known and no other
predictive information. Both know $p$. The bounds allow randomized
controllers and arbitrary rank-limited linear maps at each step.
With the sign given and no limit on transfer speed the corresponding
gain is $m/(2a)$. The denominator $1+(2m-1)p$ measures the loss of
this advantage from limited mobility.

*Proof.* With the sign observed, maximize the expected sum of $Z_t x_t$.
For $n$ steps left, let $y=Z_t x_{t-1}$ and $z=Z_t x_t$. Write
$V_0=0$ and

$$
G_n(z)=z+(1-p)V_{n-1}(z)+pV_{n-1}(-z),\qquad
V_n(y)=\max_{|z-y|\le1,\ |z|\le m}G_n(z).
$$

Every forward difference of $V_n$ belongs to $[0,u_n]$ for
$u_n=(1-(1-p)^n)/p$. Indeed, assuming the previous bound, the
differences of $G_n$ are at least $1-pu_{n-1}=(1-p)^{n-1}>0$ and
at most $1+(1-p)u_{n-1}=u_n$. Thus $V_n(y)=G_n(\min(m,y+1))$,
which preserves the bound and starts the induction from $V_0$.
Moving one column toward the broad head until saturation is optimal
at every finite horizon. Randomization cannot improve the maximum.

The resulting chain on $(x_t,Z_t)$ has stationary mass $c$ at each
interior position and sign. It has mass $c/p$ at each of $(m,+1)$
and $(-m,-1)$ and zero at the two remaining endpoints. Incoming mass
at an interior state is $(1-p)c+pc=c$, or $p(c/p)=c$ just after
leaving an endpoint. An occupied endpoint receives $c+(1-p)c/p$.
The accessible states communicate and have a self-loop at saturation.
Normalization gives $2c(2m-1+1/p)=1$. Only the endpoints contribute
to $\mathbb E[Z_t x_t]=2mc/p$, proving the first formula.

For delayed observations,
$\mathbb E[Z_t x_t]=(1-2p)\mathbb E[Z_{t-1} x_t]$.
For $p\ne1/2$ the sign of $(1-2p)Z_{t-1}$ is observed and follows the
same transition law. Apply the finite-horizon argument to this predictor.
At $p=1/2$ the advantage is zero for every choice of widths when the
projections attain their conditional lower bounds. ∎

**A single reversal.** Start at saturation on the previously broad head
and hold the new sign for $T$ steps. The best possible aligned displacement
at step $t$ is $\min(m,t-m)$. Hence the cumulative gain over equal widths is

$$
\frac{1}{2a}\left[Tm-\sum_{t=1}^T(2m-t)_+\right].
$$

For $1\le T\le 2m$ the numerator is $T(T+1-2m)/2$. Each later step
adds $m$. The gain is positive exactly when $T>2m-1$. This assumes a saturated
starting state. A controller anticipating the switch could start earlier.
The result concerns squared read error on nested orthogonal dictionaries.
It does not predict classification accuracy on the noisy routing experiment.

### Forecast error with packed actions

Fix the actual action menu, including rotations, caps and rounding.
Suppose a policy selects $a$ within $\eta$ of the minimum of
$L_{\widehat C}$ on that menu. Write $a^*$ for its true conditional
optimum and $\delta_h=\lVert C_h-\widehat C_h\rVert_2$. Then

$$
L_C(a)-L_C(a^*)\le \eta+
\sum_h \delta_h\left(\lVert D_h(a)\rVert_F^2+
\lVert D_h(a^*)\rVert_F^2\right).
$$

Insert and subtract both forecast risks. Each remaining trace difference
is bounded by the spectral norm of the metric error times the squared
Frobenius norm of the residual. If a cheaper proxy differs uniformly from
$L_{\widehat C}$ by $\tau$ and its allocation is solved exactly, one may
set $\eta=2\tau$ by the same argument. In particular, given ideal errors
$E_h$ and additional packing errors $P_h$, a valid $\tau$ is the maximum over
the menu of

$$
\sum_h\lVert\widehat C_h\rVert_2
\left(2\lVert E_h\rVert_F\lVert P_h\rVert_F+\lVert P_h\rVert_F^2\right)
$$

when the proxy is the exact pre-packing quadratic loss. This follows by
expanding $D_h=E_h+P_h$ and bounding the cross term. These are conditional
inequalities. They do not assume that all numerical errors in the native
implementation arise from packing.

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
unpacked at a time. The default policy holds at most two packed alternatives
per head, one head's expanded FP32 factors and linear-size auxiliary arrays.
Multiple pivots and resident pairs use the extra staging described above.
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

### Equilibrating the key coordinates

For $S_t=A_tS_{t-1}+k_tv_t^\top$ with
$A_t=\operatorname{diag}(a_t)+l_tr_t^\top$, let
$D=\operatorname{diag}(s_i)$ have positive entries. The state $X_t=DS_t$
obeys the same type of transition under

$$
(k,l,r,q)\longmapsto (Dk,Dl,D^{-1}r,D^{-1}q).
$$

Indeed, $D A_t D^{-1}=\operatorname{diag}(a_t)+(Dl_t)(D^{-1}r_t)^\top$.
The rank and the read $X_t^\top D^{-1}q_t=S_t^\top q_t$ are unchanged.
For a future read metric $C$, transport it to $D^{-1} C D^{-1}$.
This preserves the loss of every corresponding perturbation $D\Delta$
and hence the ordering of the unrounded allocation offers on the same
state. The value frame and all scalar quota priors stay fixed. Leaving
the metric unchanged would instead reweight the offers. This identity
assumes exact arithmetic and identical external inputs. It does not
equate two independently rounded state histories.

**A bound for the core coefficients.** Fix an orthonormal value frame
$E$ for the core and a diagonal rounding metric $W=\operatorname{diag}(w_i)$
with positive weights. Consider encoding each column of $DS_t E$ with
its own symmetric integer scale, largest code $L$ and nearest rounding.
Let $R_t$ be the error in the original coordinates after undoing $D$.
With exact scale arithmetic and zero columns represented exactly,

$$
\begin{aligned}
|(R_t)_{ij}| &\le \frac{\max_k s_k |(S_t E)_{kj}|}{2 L s_i},\\
\sum_t \|W^{1/2} R_t\|_F^2
&\le \frac{1}{4 L^2}
\left(\sum_i w_i/s_i^2\right)\left(\sum_i m_i s_i^2\right),
\qquad m_i=\sum_t \|(S_t)_{i,:}\|_2^2 .
\end{aligned}
$$

The second inequality bounds each squared maximum by the sum of squares
and uses $EE^\top\preceq I$. When all $m_i>0$, Cauchy–Schwarz gives
the minimum of the product as $(\sum_i\sqrt{w_i m_i})^2$, attained at
$s_i\propto(w_i/m_i)^{1/4}$. This optimizes a bound on local rounding
on a prescribed trajectory. It excludes the error of coding the
complement, propagation through later writes and changes to the model
inputs. In particular it gives no perplexity guarantee.

The [implementation](wigra_affine.py) defaults to $W=I$ for this bound.
It estimates $m_i$ offline on dense states, divides $m_i/w_i$ by its head
mean with a denominator floor of $10^{-20}$, floors the ratio at
$10^{-6}$, and normalizes the gains to unit root mean square before
clipping them to $[1/16,16]$. These safeguards can change the optimum.
The deployed metric for rank transfers still uses the calibrated $C$.
Like [SmoothQuant](https://arxiv.org/abs/2211.10438), this uses a diagonal
change of coordinates. Here both sides of the transition and the future
read metric must transform together.

For $H$ heads of key width $d_k$, equilibration costs $4Hd_k$ extra
products or divisions per token. The operator deducts them before sizing
the rank pool. It stores $4Hd_k$ additional bytes of shared FP32 scales
and uses four one-token work arrays, with no additional recurrent state.

### Removing an unobservable value direction

In RWKV-7 each head's recurrent read passes through GroupNorm
before the separate value bonus enters. Let $e$ be the value width,
$P=I-\mathbf 1\mathbf 1^\top/e$ and
$f(y)=Py/\sqrt{\epsilon+\|Py\|^2/e}$ with $\epsilon>0$.
The affine gains and biases follow $f$. The equality
$f(y+c\mathbf 1)=f(y)$ holds even with nonuniform gains.
Keep the original value for the bonus and all other branches.

Let $G$ be a positive diagonal value scaling and $b=G\mathbf 1$.
A Householder reflection with unit normal proportional to
$b+\|b\|e_e$ sends $b$ to the negative last axis. Delete the last
row of the reflection to obtain $R$, and set $A=RG$, $B=G^{-1}R^\top$.
Then $AB=I_{e-1}$ and

$$
BA=I-\mathbf 1\,\frac{\mathbf 1^\top G^2}{\mathbf 1^\top G^2\mathbf 1},
\qquad PBA=P.
$$

With the key scaling $D$ above, store $X_t=DS_t A^\top$. Write $Av_t$
in the transformed recurrence and apply $B$ to the reduced read
$X_t^\top D^{-1}q$. In exact arithmetic this gives the same normalized
output at every step without truncation. The omitted component cannot
reappear through a later transition because the transition acts on
the key axis. This argument requires no estimate of future queries.
A consumer of the raw, uncentered read could detect the change.

**A conditional rank bound.** Fix a prefix and a conditional second
moment $C$ of a probe $q$ applied to the current state. For a candidate
$Z$ in the reduced coordinates define

$$
L(Z)=\mathbb E\left[\|f(S^\top q)-f(BZ^\top D^{-1}q)\|^2\mid
\text{prefix}\right],
\qquad
T(Z)=\|C^{1/2}D^{-1}(X-Z)\|_F^2.
$$

Let $g_-,g_+$ be the smallest and largest diagonal entries of $G$.
For any $w$, $\|Aw\|=\min_c\|G(w-c\mathbf 1)\|$ lies between
$g_-\|Pw\|$ and $g_+\|Pw\|$. The derivative of $f$ on centered inputs
has transverse eigenvalue $(\epsilon+\|Py\|^2/e)^{-1/2}$ and radial
eigenvalue $\epsilon(\epsilon+\|Py\|^2/e)^{-3/2}$. If the two centered
reads have norms at most $M$ almost surely, the same holds along their
line segment. Integrate the derivative along that segment. Taking an
inner product with the displacement gives the lower bound. The
operator norm gives the upper bound, which needs no radius restriction.

$$
\frac{\epsilon^2}{g_+^2(\epsilon+M^2/e)^3}\,T(Z)
\ \le\ L(Z)\ \le\ \frac{1}{g_-^2\epsilon}\,T(Z).
$$

For rank at most $r$, $T(Z)$ is bounded below by the sum of squared
singular values of $C^{1/2}D^{-1}X$ past $r$. Projecting $X$ onto
the leading right singular vectors attains that tail in real arithmetic.
For several heads under a common rank cap, multiply each spectrum by
its lower factor and apply the pooled oracle to bound the sum of the
normalized losses. The radius must hold for every eligible candidate
for this last lower bound. The bound can be loose, especially near
saturation. It concerns the read before affine gain, gating and output
projection, with no guarantee on vocabulary loss.

**Calibration.** The [centered fit](bench/center.py) takes the fourth
root of each channel's average squared gate times squared GroupNorm
gain times squared output column norm. It uses the same normalization
and floors as the key fit and clips to $[1/8,8]$. It diagonalizes the
uncentered second moment of $Av_t$ and by default keeps 16 principal directions
in the compact core. For key equilibration it uses $w_i=\sqrt{C_{ii}}$.
The rank metric still uses the full diagonal $D^{-1} C D^{-1}$.
The diagonal value scaling is a calibration heuristic.

Each read and write pair adds $6e+2$ products or divisions per head
for the two value maps. The additional static arrays store $G$ and
the reflector normal in $8e$ bytes per head. A residual slot now uses
$64+47+8=119$ bytes at INT8. With 32 heads, the two state budgets
for 325 slots and 326 slots are 73,619 and 73,738 bytes respectively.
The 73,728-byte cap admits 325 slots. The operator counts persistent
state, shared parameters and temporary numerical storage separately.

**Pricing transfers near a fitted quota.** For each head $h$ and
residual rank $j$, measure $R_h(j)$, the normalized read error
weighted by squared gate, GroupNorm gain and output column norm.
Also measure $P_h(j)$, the mean predicted loss of discarded
directions, omitting the first 48 updates of each trajectory from
this second statistic. Both measurements hold rank fixed. Interpolate
linearly between measured ranks. The fitted integers $q_h$ minimize
$\sum_h R_h(q_h)$ by the same multiple-choice dynamic program used
for the other fixed controls.

A unit of discarded energy need not have the same effect on two
different heads. Estimate an effect near the fitted quota by

$$
a_h=[R_h(q_h-3)-R_h(q_h+3)]_++0.01R_h(q_h),
\qquad p_h=P_h(q_h),
$$

with arguments clipped to the profiling range. Let $N(x)_h$ be the
exponential of the deviation of $\log\max(x_h,10^{-35})$ from its
layer median, clipping the deviation to $[-4.5,4.5]$. At incoming
residual rank $r_h$, multiply both predicted removal costs by

$$
\sqrt{N(a)_h/N(p)_h}
\left(\frac{q_h+0.5}{r_h+0.5}\right)^3.
$$

The ratio estimates how changes in rank affect observed read loss
relative to the scale of the head's predicted removal costs. The
square root shrinks the correction toward one. The cubic factor
encourages a return to the fitted allocation. These are heuristics.
The multiplier is positive and shared by both removals, so their
marginal order and the local allocation argument are preserved.
At fixed pivot count the update takes linear work in the resident
factors, plus the compact frame change and expected linear selection
over at most two offers per head.

The calibration grid uses independent states for each tested rank.
Those fits can use larger temporary pools. Deployment enforces the
joint storage and arithmetic caps even for the fixed controls.

| Protected directions | Maximum pivots | Residual slots | Floor per head | Bytes per layer | Product bound per layer and token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10 | 495 | 7 | 73,677 | 1,990,256 |
| 8 | 11 | 442 | 6 | 73,670 | 2,040,144 |
| 12 | 12 | 386 | 6 | 73,718 | 2,065,728 |
| 16 | 12 | 325 | 5 | 73,619 | 1,970,656 |
| 20 | 14 | 261 | 4 | 73,663 | 2,026,672 |
| 24 | 16 | 192 | 3 | 73,664 | 2,025,152 |

### Charging the one-write graph solve

The centered `rebase` control has the same frame, coefficient format,
quota profile and uncompressed read as the centered fixed-rank plane
control. It substitutes the [ridge solve](#controlled-alternatives)
in the residual. This is a weighted, single-write adaptation. It does
not simulate a block rebase schedule.

For a head with $r$ residual slots, $d$ key coordinates and $w$ residual
value coordinates, write $n=r+1$. Start with the one-pivot plane bound
for the entire layer, retaining its allowance for factor expansion, reads,
staging and packing even when the corresponding work is skipped. For
each head add

$$
d\,n(n+1) + \frac{r(r+1)(r+2)}{6} + r(r+2)
+ n(2d+6w+40) + 2d.
$$

* The upper triangle of the weighted Gram matrix requires
  $n(n+1)/2$ inner products with at most $2d$ products each.
* For Cholesky column $j$ (zero based), the diagonal costs $j$
  products and the rows below it cost $(r-1-j)(j+1)$ products and
  divisions. Summing gives at most $r(r+1)(r+2)/6$. The two triangular
  solves cost $r(r+1)$, covered by $r(r+2)$.
* Two sweeps of the reflector cost $2n(d+w)$ products, plus scalar
  gains. Allow another $4nw$ for encoding the value vectors, $40n$
  for scalar work including the ridge, normalizations and gains, and
  $2d$ for the loss of the excluded direction.

As elsewhere, these counts describe the mathematical operations.
Library blocking, integer instructions, memory traffic and elapsed
time require separate measurements. Add the same frame, core and
coordinate-change costs as for the plane control. The constructor
checks the sum for the supplied quotas. Charging each solver at its
actual rank limit matters because the cubic term can make a skewed
profile infeasible even when it has the same total rank. The global
cost of this control has no linear-in-rank guarantee.

### Two candidate directions for the next write

The [Ritz allocator](wigra_ritz.h) spends some of the product budget
on a larger search than a prescribed sequence of plane rotations.
Consider the residual immediately after the affine transition, expansion
and current read. Let $X\in\mathbb R^{d\times n}$ denote its key factors,
$U\in\mathbb R^{w\times n}$ the corresponding value basis, and $C$ the
diagonal read metric in the scaled key coordinates. Define

$$
G=X^\top C X,\qquad B=(G+\lambda I)^{-1}.
$$

Use the same ridge as in the one-write control, computed on the first
$n-1$ columns. Write $p=n$ for the final coordinate and select
$j\in\arg\max_{i\ne p} B_{ii}$, taking the lowest index on a tie.
The trial subspace is $\mathcal V=\operatorname{span}(Be_p,Be_j)$.
The two columns are independent since $B$ is positive definite. With
no innovation the final coordinate belongs to a resident. The solver
runs only for $n$ above the floor, so $n\ge 2$.

For an orthonormal basis $Q$ of $\mathcal V$, let
$\theta_1\le\theta_2$ be the eigenvalues of $Q^\top GQ$. The corresponding
unit directions in the original coordinates are $v_1,v_2$. A head offers
to discard $v_1$ first, then $v_2$ if it can also donate a resident
slot. A retained write can grow the head by one. A donor can shrink
by at most one. The operator applies each selected orthogonal reflection
to both factors. For a second cut it also reflects the second direction
and removes its now-zero last coordinate.

**Relation to the ridge control.** Let $A$ comprise the first $n-1$
columns of $X$ and $z$ its last. Block elimination shows

$$
B e_p \ \propto\
\begin{bmatrix} -(A^\top C A+\lambda I)^{-1}A^\top C z \\ 1\end{bmatrix}.
$$

Thus the single-write graph control excludes a direction in
$\mathcal V$. The minimum Rayleigh quotient in this space cannot exceed
its cost. The statement compares the same incoming factors, metric
and ridge. Separate recurrences have different incoming states.

**Causal bounds.** Let $\mu_i$ be the increasing eigenvalues of $G$,
and $T=\operatorname{tr}B$. For $k=1,2$,

$$
\max(0,k^2/T-k\lambda)
\le \sum_{i=1}^k\mu_i
\le \sum_{i=1}^k\theta_i,\qquad
\theta_1+\lambda \le n/T .
$$

The first inequality follows from Cauchy-Schwarz on the $k$ smallest
shifted eigenvalues and $\sum_{i\le k}1/(\mu_i+\lambda)\le T$.
The second follows by minimizing trace over all orthonormal $k$-frames.
For the final bound choose an index $a$ of the largest diagonal of
$B$. One such index is among $p,j$. The shifted Rayleigh quotient of
$B e_a$ is $B_{aa}/(B^2)_{aa}\le 1/B_{aa}\le n/T$. All these quantities
are functions of the prefix and fixed calibration. For each feasible
number of removals, multiplying its lower and upper costs by the same
positive head price and minimizing the two sums separately brackets
the best weighted loss of an unrestricted spectral cut with those
same rank constraints.

When $U^\top U=I$, discarding a frame $V$ costs exactly
$\operatorname{tr}(V^\top GV)$ in squared weighted matrix error.
If $\delta=\lVert U^\top U-I\rVert_2$, the true pre-encoding cost
is $\operatorname{tr}(V^\top GV V^\top U^\top U V)$, between
$\max(0,1-\delta)$ and $1+\delta$ times that surrogate. These are
exact-arithmetic results. A new INT8 encoding adds another error
term. No ordering of packed trajectory loss or recall follows.

**Pool and cold heads.** With minimum $f$ and capacity $R$, charge
$\sum_h\max(f,r_h)$ even when some heads are empty. This reserves
space for simultaneous activations. If the expanded charge exceeds
$R$ by $m$, exactly $m$ units of charge must be released to reach
capacity. Reversing all charge-increasing admissions would
always suffice. Each available removal saves one slot and the second
has no lower price than the first. Select the $m$ least costly offers
with ties resolved by head and then removal order. This minimizes
the priced surrogate among the allowed reductions. The write-energy
ablation substitutes the input write energy for the first admission
price and raises a smaller second price to that value, keeping the
same rotations, rank constraints and multiplier.

**Work.** Cholesky factors $G+\lambda I=LL^\top$. Squared column norms
of $L^{-1}$ give the inverse diagonal. Only the two required columns
of $B$ are formed. The fixed-quota graph control uses one triangular solve
after Cholesky. With $w=63-c$, $d=64$ and $n=\min(r+1,w)$, the shared
[product envelope](wigra_affine.py) adds the following terms per head
to the centered transforms and compact core.

| Operation | Products and divisions |
| --- | ---: |
| Decode, project twice, update, read and encode | $n(7d+8w+8)+8(d+w)+128$ |
| Scale the keys and form half of $G$ | $dn+dn(n+1)/2$ |
| Cholesky and inverse lower triangle | $n(n+1)(n+2)/3$ |
| Inverse diagonal, two rays, orthogonalization and reduced solve | $4n^2+50n+128$ |
| Up to two joint reflections | $4n(d+w)+12n+16$ |

The cubic term covers two triangular constructions. In the next row
one square term covers the diagonal, one forms the two columns using
the final column's triangular sparsity, and two multiply by $G$.
The remaining terms cover dot products, normalization, the two-by-two
rotation and scalar prices. The bound also applies to a full head:
it decodes $w$ incumbents but cannot append another basis vector.

For the worst-case layer bound replace each rank by its reserved
charge clipped to $w-1$. The charge polynomial is increasing and
convex up to that cap. Moving one slot from a smaller interior rank
to a larger one never reduces the sum. Consequently, after reserving
the floors, fill heads to $w-1$ one at a time until the pool is
exhausted or every head is saturated. If $f\ge w-1$ charge all heads
at saturation. The constructor performs this check before allocating
the state. Work per head grows as $O(dn^2+n^3+nw)$, with expected
linear selection work over the heads and no dependence on prefix length.
The solver shares its temporary matrices and expanded factors across
sequential layers. In this residual pool, only packed rows and resident
counts persist per stream.

The limits below cover every legal allocation, including the graph
and fixed controls. All use 32 heads per layer. The 32-bit resident
counts are included in the byte column. The fitted frame, read metric,
prices, quotas and scratch arrays have separate size counters.
The total product cap is 2,097,152 per layer and token.

| Protected directions | Residual slots | Floor per head | Bytes per layer | Product bound |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 495 | 7 | 73,677 | 2,096,534 |
| 8 | 442 | 6 | 73,670 | 1,925,694 |
| 12 | 386 | 6 | 73,718 | 1,677,174 |
| 16 | 325 | 5 | 73,619 | 1,547,038 |
| 20 | 261 | 4 | 73,663 | 1,388,122 |
| 24 | 192 | 3 | 73,664 | 1,270,576 |

### Refining the removal subspace within a work limit

[ReBasis](https://arxiv.org/abs/2612.27979) tracks a moving subspace,
reads before truncation and drops a direction of low energy. Its fused
decode algorithm estimates the weakest direction with three inverse
iterations and a reflection. We use this idea on the **value** side
of RWKV-7. Coordinatewise decay and the erase term transform the keys
and preserve the span of incumbent values. Hence a single value
innovation still suffices. Assuming scalar decay to preserve an
orthonormal key basis would change the transition.

In this adaptation, start empty and compress every write, including
prefill. Use the common protected core, equilibration, INT8 packing,
fitted residual counts and full pre-truncation read. Hold the quotas
fixed. In the unweighted control the metric before key scaling is the
identity. The reduced Gram is $G=X^\top W X$, where $W$ undoes the
change of key units. With $B=(G+\lambda I)^{-1}$ and the ridge used
above, take the unit vector along $B^3 e_n$ and drop it by a Householder
reflection. This choice of start, ridge, double-precision Cholesky
solves, packed storage and treatment of prefill specify the adaptation.
The original experiments use FP32 factors, dense prompt processing
and a GPU kernel on other architectures. Packing can perturb
orthogonality. We distinguish the compressed objective from the actual
state error.

**Two directions.** Let $j$ be the resident coordinate selected by
the inverse diagonal. Apply $B$ twice to the span of $Be_n,Be_j$,
orthogonalizing between applications. Compute the two ordered
Ritz values in this new span. Pass both prices to the original allocator
and charge the same transfer costs and floors. The rule uses only the
state at this write. If just one direction is available there is no
two-dimensional choice.

Both prices are nonincreasing for a fixed incoming state in exact
arithmetic. In an eigenbasis of $G$, write a nonzero vector $z$ with
normalized squared weights $p_i$ and eigenvalues $\gamma_i$. The change
in its Rayleigh quotient under one application of $B$ is

$$
\frac{\operatorname{Cov}_p(\gamma_i,(\gamma_i+\lambda)^{-2})}
     {\mathbb E_p[(\gamma_i+\lambda)^{-2}]} \le 0.
$$

For the sign, expand twice the covariance as the mean product of
differences on two independent draws. One factor is increasing in the
eigenvalue and the other decreasing. The map $B$ is invertible and
therefore maps every $j$-dimensional subspace of the trial span to
a $j$-dimensional subspace of its image. Taking a maximum quotient over
that subspace and a minimum over the choice of subspace proves the
claim for each ordered Ritz value by Courant–Fischer. With the same
metric, the new span contains the three-step single ray. Its lower
Ritz value can be no larger than the loss of that ray. These statements
concern the unrounded projected problem. They give no ordering of
errors on different trajectories or future logits.

**Subspace error.** Suppose $n>2$, $\gamma_1\le\cdots\le\gamma_n$,
and $\gamma_2<\gamma_3$. Write $U_1$ for the first two eigenvectors
and $U_2$ for the rest, in an orthonormal eigenbasis. Set $E=[e_n,e_j]$
and suppose $U_1^\top E$ is
invertible. For $k$ inverse iterations the largest angle $\theta_k$
between the trial span and $\operatorname{range} U_1$ satisfies

$$
\tan\theta_k\le
\left(\frac{\gamma_2+\lambda}{\gamma_3+\lambda}\right)^k
\left\|U_2^\top E (U_1^\top E)^{-1}\right\|_2.
$$

Indeed, express $B^k E$ in this eigenbasis. Right multiplication by
the inverse of its top block leaves the identity above a block
$F$ with norm bounded by the right side. The span is the graph of $F$,
so its largest tangent is $\|F\|_2$. For $i=1,2$ restrict the leading
block to the first $i$ coordinates. Any unit vector on this smaller
graph has squared tail at most $\sin^2\theta_k$. Its quotient is at
most $\gamma_i+(\gamma_n-\gamma_i)\sin^2\theta_k$. Minimax gives the
same upper bound on Ritz value $i$. This requires overlap. For example,
with $G=\operatorname{diag}(0,1,M)$ and $M>1$ the rule picks $j=1$.
The second price stays at $M$ for every iteration, even though the
second eigenvalue is one. This head can overprice a second removal
by an arbitrarily large factor.

**Budget guard.** For $n$ active columns, two triangular substitutions
cost $n(n+1)$ products and divisions. Two normalizations cost $4n+2$,
and the two projection passes on the second vector cost $4n$.
Two extra rounds therefore add at most $4n^2+20n+4$ products per head.
The fixed single-ray control fits in the original two-ray allowance
even with three iterations. Its initial back substitution costs at most
$n(n+1)/2$, the two extra applications $2n(n+1)$, normalization
$6n+3$ and the Rayleigh quotient $n^2+n$. Their sum is below
$4n^2+50n+128$ for $n\ge1$. It needs only one triangular factorization.

For the two-ray option precompute the work allowance at every incoming
rank $r$ with $n=\min(r+1,63-c)$. Before the layer update sum the
entries at the actual counts. Use all three iterations only if the sum
fits the layer limit. Otherwise use the original trial space, whose
worst-case charge was checked at construction. The precheck adds one
integer table access and accumulation per head. The table and its
limit cost $4(64-c)+8$ shared bytes per layer on the measured platform.
The two substitutions reuse the current trial vectors and the
Cholesky factor. No additional stream state or permanent workspace
is required. Across any $T$ tokens the total charge is at most $T$
times the cap even for adversarial sequences of rank transfers.

For the four-direction layout, the augmented charge remains convex
up to saturation. The same exchange argument gives a maximum of
2,185,782 at five residual ranks of 58, one of 23 and 26 of seven.
At that allocation the guard charges 2,096,534 for the original
search. With the same floor, a pool of at most 475 residual slots
would admit refinement at every allocation. The maximum increases
from 2,096,682 at 475 to 2,105,912 at 476. The guard lets the allocator
retain all 495 slots while still refining less concentrated profiles.

### A bounded second removal price

The failure with $G=\operatorname{diag}(0,1,M)$ is a choice of starting
coordinates. More inverse steps leave the missing direction untouched.
We can control the second price with two diagonal pivots while retaining
the write direction as a separate option for one removal.

Use the same $G,B,\lambda$ and increasing eigenvalues $\mu_i$ of $G$
as above. For $n\ge2$ let $p$ maximize $B_{pp}=a$ over **all** indices.
Remove that column's contribution and let $j\ne p$ maximize the remaining
diagonal. Use the smallest maximizing index at each step.

$$
D=B-\frac{Be_p e_p^\top B}{a},\qquad d=D_{jj},\qquad
E=[e_p,e_j].
$$

These are the first two steps of diagonally pivoted Cholesky on $B$.
Compute the two Ritz prices $\theta_1\le\theta_2$ on the span of $BE$,
with optional inverse iterations as above. Both pivots are chosen
before applying those iterations.

**Proposition.** In exact arithmetic, without any gap or initial
overlap assumption,

$$
\theta_1+\lambda \le \frac{1}{a}
\le \frac{n}{\operatorname{tr} B}\le n(\mu_1+\lambda),
\qquad
\theta_2+\lambda\le\frac{2}{d}\le 2(n-1)(\mu_2+\lambda).
$$

For the first inequality, test $Be_p$. For the second, $D$ is
positive semidefinite and its $p$th row and column vanish. A nonzero
vector in the span of two leading eigenvectors of $B$ can be chosen
orthogonal to $Be_p$. Its quotient under $D$ equals its quotient under
$B$, which is at least $1/(\mu_2+\lambda)$. Thus
$(n-1)d\ge\operatorname{tr} D\ge1/(\mu_2+\lambda)$.
For $C=E^\top BE$, we have $\det C=ad$ and
$\operatorname{tr} C\le2a$, so $\lambda_{\min}(C)\ge d/2$.
Also $E^\top B^2E\succeq C^2$ by orthogonal projection. On any nonzero
vector $BEz$ the quotient of $G+\lambda I$ satisfies

$$
\frac{z^\top C z}{z^\top E^\top B^2 E z}
\le \frac{z^\top C z}{z^\top C^2 z}\le\frac{2}{d}.
$$

Take the maximum over $z$. Additional inverse steps can only reduce
both Ritz prices. For the diagonal example, the pivots are 1 and 2 and
the second price is one for every $M>1$.

**Dimension dependence.** There is a sharper uniform result. For $n=2$
the pair spans the full space, so set $c_1(2)=c_2(2)=1$.
For $m=n-2\ge1$ define
$c_1(n)=\min(m+1,\max(3,m))$ and $c_2(n)=2m$.
Then

$$
\theta_i+\lambda \le c_i(n)(\mu_i+\lambda),\qquad i=1,2.
$$

Set $S=\{p,j\}$ and write $U$ for its complement. Form the rank-two
Nyström approximation $FF^\top$ with $F=BEC^{-1/2}$, for the proof
only. The remainder $R=B-FF^\top$ is the Schur complement after both
pivots, padded with zeros on $S$. Its diagonals on $U$ are at most $d$,
since the second pivot only subtracts a positive semidefinite term from
$D$. Thus $0\preceq R\preceq md P_U$ for coordinate projector $P_U$.
If $s_1\ge s_2$ are the eigenvalues of $F^\top F$, then
$F^\top B^{-1}F=I$. The shifted Ritz values before refinement are exactly
$1/s_1,1/s_2$. Also $F_S^\top F_S=C$, so
$s_1\ge a\ge d$ and $s_2\ge d/2$.

For the second price take a right singular vector $h$ of $F$ for
$s_2^{1/2}$ and put $v=Fh$. Removing the first singular component of
$FF^\top$ is a rank-one change. Hence $\beta_2$, the second largest
eigenvalue of $B$, is at most $\lambda_{\max}(vv^\top+R)$. We have
$\|v_U\|^2\le s_2-d/2$, so

$$
(v^\top x)^2\le
2s_2\|x_S\|^2+(2s_2-d)\|x_U\|^2.
$$

Adding the remainder gives
$\beta_2\le 2s_2+(m-1)d\le 2m s_2$.
For the top eigenvalue, take any unit $h$ instead. The same calculation
with $s_1$ and a maximum over $h$ gives $\beta_1\le(m+1)s_1$.
If $m\ge3$, the identity $\det C=ad$ gives
$\lambda_{\min}(C)\ge ad/s_1\ge d^2/s_1$. Therefore
$\|v_U\|^2\le 2(s_1-d)$. Apply $(b+c)^2\le 3b^2+3c^2/2$
to the two inner products on $S$ and $U$. Adding $md\|x_U\|^2$
bounds the quotient by $m s_1$ for every unit $x$. Inverting the
shifted Ritz values and using monotonicity under refinement proves
both assertions.

The second constant is sharp over positive definite $B$, including
after any number of inverse iterations. Fix $a>1$, $0<\epsilon<1$
and take block diagonal $B$ with blocks

$$
\begin{pmatrix}a&\sqrt{a(a-1)}\\ \sqrt{a(a-1)}&a\end{pmatrix}
\quad\text{and}\quad
(1-\epsilon)\big[(1-\epsilon){\bf 1}{\bf 1}^\top+\epsilon I_m\big].
$$

The selected coordinates are 1 and 2, with $d=1$. Their span is
invariant and $s_2=a-\sqrt{a(a-1)}$ tends to $1/2$. The unselected
block has leading eigenvalue tending to $m$ as $\epsilon$ tends to
zero. The ratio $\beta_2/s_2$ thus approaches $2m$. Replacing the
first block by $I_2$ gives the limiting ratio $m$ for the first
price when $m\ge3$. These examples allow arbitrary positive shifts
with $B^{-1}-\lambda I\succeq0$. They establish sharpness over
that class. The fixed ridge prescription may restrict the attainable
ratios on a checkpoint.

**Keeping a separate write option.** Let $g$ be the quotient of $G$
on $Be_n$. Offer total costs
$C_0=0,\ C_1=\min(\theta_1,g),\ C_2=\theta_1+\theta_2$.
For one cut use the direction that attains $C_1$. For two cuts use
the Ritz pair. These actions need not be nested. The increments
are still ordered since $C_2\ge2C_1$, so selecting the cheapest
marginal offers remains exact for this menu. When the write direction
wins the first comparison, the second **increment** can exceed
$\theta_2$. The second Ritz bound applies to the pair through its
total cost.

With the usual projected prices (excluding the energy ablation),
let $w_h>0$ be the head weights. Let $k_h^*$ minimize the weighted
spectral cost under the same head limits and total number of removals.
Write $\widehat L$ for the optimal weighted cost on the menu. Applying
the two bounds to the feasible choice $k^*$ gives

$$
\widehat L\le
\sum_h w_h\left[
{\bf 1}_{k_h^*\ge1} c_1(n_h)(\mu_{h1}+\lambda_h)
+{\bf 1}_{k_h^*=2} c_2(n_h)(\mu_{h2}+\lambda_h)
-k_h^*\lambda_h\right].
$$

Ignore absent terms for heads with no legal action. This comparison
uses unrounded factors, the same metric and a single incoming state.
The ridge offsets matter even for a zero spectral optimum. Neither this
bound nor the one-cut option guarantees a better packed trajectory.

**Cost and storage.** Write $W=L^{-1}$ with $LL^\top=G+\lambda I$.
A diagonal entry of $B=W^\top W$ uses a squared column norm. Forming
the diagonal and the two selected columns uses at most
$3n(n+1)/2$ products, starting each inner product at its first possible
nonzero term. Only $n-1$ scalar Schur updates are needed. The last
row $v^\top$ of $W$ is proportional to the write direction and
$g=1/\|v\|^2-\lambda$. Recovering this alternative costs at most
$2n+2$ products and divisions. With $2n^2$ products for the two Gram
multiplications, allow another $8n+2$ for
orthogonalization, $3n$ for the reduced quadratic form, $4n$ to mix
the two directions and 128 scalar products or divisions for prices,
ridge and the small eigensolve. Even with two operations per Schur
update, this fits the original $4n^2+50n+128$ allowance for $n\ge2$.
Iteration charges are unchanged.

**Storing pending cuts.** Each head needs up to two directions for a
double cut and one alternative for a single cut. They must survive
until the global allocation is known. The [kernel](wigra_ritz.h)
decodes and expands a head before reusing its old packed rows. A head
with no legal cut needs no saved direction. Otherwise $n\ge2$ and at
least $n-1$ rows have been consumed. Each row has $64+w$ signed bytes
and two FP32 scales, with $w\ge1$. Thus

$$
(72+w)(n-1)\ \ge\ 73(n-1)\ \ge\ 24n.
$$

This fits three vectors of $n$ doubles without rounding. A head offers
a second removal only when it grew from above the floor. The two
directions are saved together in that case. Fixed quotas allow at most
one removal. Each head writes inside its own old range. After deciding
the cuts, the kernel reads the selected directions and reflects the
expanded factors for every head before repacking any of them. This
ordering prevents a new slot from overwriting a later head's directions.

For $H$ heads and $R$ residual slots, at most $R+H$ expanded directions
exist. Saving at most three vectors and restoring at most two therefore
copies at most $40(R+H)$ bytes of direction data per layer update.
The product count is unchanged. On a build with 32-byte decisions and
1,072-byte trials, replacing $H$ full trials by one trial and $H$
decisions saves $1040H-1072$ bytes of shared workspace. This saves
32,208 bytes at 32 heads and costs 32 additional bytes at one head.
The state carried across updates is unchanged.

### Checking a cut against later reads

The [cut audit](bench/ritz_audit.py) compares policies on the same
incoming state of the [NumPy implementation](bench/ritz_replica.py).
Inspect layers 0, 4, 9, 14, 19 and 23 at zero-based writes
63, 127, 191, 255, 319, 383, 447 and 503. The solver never receives
a future input. Only after completing a layer do we examine alternatives.

Take a snapshot after expansion, with the packed protected block held
fixed and the residual still uncut. Let $m$ be the excess charge after
expansion. For a head with previous rank $r$, expanded rank $n$ and
floor $f$, its largest allowed cut is
$\ell=\mathbf 1\{n>f\}+\mathbf 1\{n>r>f\}$.
For any table of per-head costs $a_{hk}$ for cutting $k$ directions,
compute

$$
D_{h,j}=\min_{0\le k\le\min(j,\ell_h)}
    \{D_{h-1,j-k}+a_{hk}\},\qquad
D_{0,j}=\begin{cases}0 & j=0\\ +\infty & j>0.\end{cases}
$$

Enumerating the final head's allowed cuts proves by induction that
$D_{H,m}$ is the minimum total over these choices. Work is $O(H(m+1))$
and two rows suffice. With the prices above, compute three such minima
for the trace lower bounds, the unrestricted spectral costs and the
two-direction costs. The third must agree with greedy allocation.
All three depend only on the prefix. The trace and spectral values
concern the quadratic surrogate before INT8 packing.

**Actual errors on future reads.** Decode the protected block
and concatenate it with the expanded, uncut residual. Undo the value
and key transforms to obtain a state $S$. For each allowed cut, apply
the same reflections as the solver, pack and decode both residual
factors afresh, undo the transforms and subtract $S$ to get
$E_k$. Even a zero cut can introduce encoding error.

Freeze the layer's next eight inputs, including all gates, and disable
further compression in this local calculation. Let
$S_j=A_j S_{j-1}+b_j v_j^\top$ start at $S_0=S$, where
$A_j=\operatorname{diag}(d_j)+l_j r_j^\top$ is the checkpoint's
affine update. The additive writes cancel in the difference.
The read $y_j=q_j^\top S_j$ changes by
$q_j^\top A_j\cdots A_1 E_k$.
With $N$ the centered group normalization before gain and bias,
$g_{ja}$ the gate, $\gamma_a$ the normalization gain, $O_{:a}$
the output column and $d$ the head width, use the cost

$$
a_{hk}=\frac{1}{8d}\sum_{j=1}^8\sum_{a=1}^d
 g_{ja}^2\gamma_a^2\lVert O_{:a}\rVert_2^2
 \left[N(y_j+q_j^\top A_j\cdots A_1 E_k)_a-N(y_j)_a\right]^2 .
$$

The unchanged bias and value bonus cancel. This diagonal loss omits
cross terms between output columns. It is additive over heads, so the
same recurrence computes the hindsight optimum even if errors increase
and then decrease as more directions are cut. Compare the causal plan,
write-energy repricing, and reversing only admissions that consume a
slot. This last comparison freezes ranks at the incoming allocation,
which can differ from the fitted fixed-rank trajectory.
The hindsight value lower-bounds these choices on this conditional
problem. It gives no bound on whole-model KL or on performance with
feedback and subsequent compression. For summaries first average the
48 snapshots within each document. They share one trajectory.

### Accounting for interference between projected head outputs

The diagonal read cost above omits both within-head and between-head
interactions. These matter even with every future input fixed. Two
equal scalar errors at different heads have the same diagonal loss
whether their output columns agree or have opposite signs. Their
combined squared errors can be four and zero, respectively.

For head $h$, let $O_h$ be its block of output columns and let
$\delta_{hkj}$ be the change in its normalized read at offset $j$ after
cutting $k$ directions and packing. Form the vector

$$
v_{hk}=\operatorname{concat}_{j=1}^8
    O_h\left(g_{hj}\odot\gamma_h\odot\delta_{hkj}\right).
\qquad
L(a)=\frac{1}{8d}\left\|\sum_h v_{h,a_h}\right\|_2^2 .
$$

Use the signed gates and normalization gains. The bias and value bonus
are the same for every choice. For these eight inputs we propagate
each alternative state through the full affine recurrence, without
compressing again. Use the checkpoint projection in double precision
without casting the perturbed reads to the checkpoint dtype. This is a
conditional layer loss. It excludes later layers and the effect of
new predictions on subsequent inputs.

Compare the projected loss to the sum of separate head costs
$B(a)=\sum_h\lVert v_{h,a_h}\rVert_2^2/(8d)$. The difference
$L(a)-B(a)$ is exactly twice the sum of pairwise inner products
between distinct heads divided by $8d$. Likewise, $B(a)$ minus
the earlier diagonal cost collects the within-head cross terms.
These identities hold before rounding. In the replay, the original
diagonal weights also include FP32 reductions. Both additive costs
can be optimized with the same menu solver. Comparing their plans
under $L$ measures the cost of dropping these interactions.

**A finite problem.** Stack the sum of the zero-cut vectors and the
two differences $v_{hk}-v_{h0}$ per head as the columns of $Z$.
Use zero differences for unavailable choices. Divide $Z^\top Z$ by
$8d$ and round each entry to the nearest multiple of a power of two $u$
chosen to give at most $2^{40}$ ticks in absolute value. Call the
integer table $G$. If $z(a)$ selects the constant and the nonzero
choices, the stored loss in ticks is $F(a)=z(a)^\top G z(a)$. The
difference between $uF$ and evaluation on the unrounded double Gram
table is at most $(H+1)^2u/2$, by summing the entrywise errors. This
also bounds the displacement of the optimum, since it holds uniformly
over the feasible set. The allowance covers rounding the table, not
the floating-point operations used to produce it.

**A lower price for a change.** Fix any feasible reference plan $a$.
For each alternative $j$ at one head let $b_j$ be its change to $z(a)$.
Write $x_j=1$ if it is taken, with at most one change per head. Let
$K_{jk}=b_j^\top G b_k$ and $d_j=2b_j^\top Gz(a)+K_{jj}$. Then

$$
F(a')-F(a)=\sum_j d_j x_j+\sum_{j\ne k} K_{jk}x_j x_k .
$$

For any integer matrix $R$ with one column per alternative and scale
$s=64$, put $E=sK-R^\top R$. For each alternative $j$ of head $h$
set the price of changing to $j$ to

$$
p_j=s d_j-\lVert R_{:j}\rVert_2^2+
\sum_{t\ne h}\min\left(\{0\}\cup\{E_{jk}: k\text{ belongs to }t\}\right).
$$

Keeping the reference action costs zero. Then $\sum_j p_j x_j$ is
a lower bound on $s(F(a')-F(a))$. Expand the right hand side, separate
$\lVert Rx\rVert_2^2\ge0$ and lower-bound the remaining ordered cross
terms from each chosen row, one other head at a time. This works even
if rounding made the table indefinite. Minimize the additive prices
subject to the original cut total with the
[two-removal algorithm](#selecting-a-single-capacity-without-sorting).

**Search and certificate.** The [solver](bench/coupled_solver.py)
uses a feasible additive plan followed by improving one- and two-slot
exchanges. To construct $R$ it tries rounded triangular factors of
$sK-t\,\operatorname{blockdiag}_h K$ for $t=64,56,\ldots,0$ and
keeps the best lower bound. The integer residual is recomputed for
each trial. No accuracy assumption about a factor is needed.

Force a change and minimize the remaining prices. If the resulting
lower bound on improvement cost is nonnegative, that change cannot
occur in a strictly better solution. The reference itself remains
available. Repeat this deletion and repricing at most six times,
keeping the best certificate. Within a branch, fixing alternative $i$
makes its interactions with every remaining $j$ known. Add
$2sK_{ij}$ to each remaining change cost and remove the corresponding
row minimum for the now fixed head. For an unchanged head remove just
the row minimum. The same proof now applies to the free heads. Use the
larger of this bound and the parent bound. Evaluate every proposed
complete plan with $G$ to get an upper bound.

A branch enumerates every allowed action of one free head. Prune
infeasible totals and branches whose lower bound reaches the best
feasible loss. Thus the minimum of the incumbent and all open lower
bounds never exceeds the optimum. Stop on equality or after 4,096
expansions. The search can take exponential work to close a gap.
It is solely an offline diagnostic and consumes no live rank or
prediction budget.

**Integer ranges.** With $H\le32$, $|K_{ij}|\le2^{42}$ and
$|d_j|\le136\cdot2^{40}$. Each factor column has squared norm at most
$2^{48}$ by construction. Each of at most 31 other heads contributes
a residual discount or a known interaction of magnitude at most
$2^{49}$. Hence a live change price has magnitude below $2^{55}$.
A disabled action starts at $2^{61}$ and its subsequent adjustments
are below $2^{55}$ in magnitude. Any completion using it costs more
than $2^{60}$ in changes, whereas every legal combination costs less
in absolute value. Array computations fit signed 64-bit integers.
Menu differences, sums and heap keys use Python integers.

### Paired tests of memory retention

For each checkpoint let $M$ be six times the number of eligible
controls. For each signed paired effect $X$, larger values favor the
candidate. Subtract its prespecified target $b$ to obtain surplus.
Take tail probability $p=1/(80M)$ for each side of each comparison.
The two checkpoint families spend 0.025 each by a union bound.
This design covers only this experiment, without retroactive adjustment
of earlier results. Selection of the best observed method for a
predefined criterion is covered by simultaneous inference over its
whole control set.

Use the outer endpoints of a paired Student interval and a percentile
bootstrap interval. The Student half-width is
$t_{n-1,1-p}s/\sqrt n$ with the sample standard deviation of the paired
effects. For text, use 400,000 bootstrap draws of $n$ complete documents
with replacement, with the same indices across methods and metrics.
The NumPy generator uses seed sequence `[6751927, 0]`. Use linear
interpolation of the empirical quantiles. This is an approximate
procedure. Extreme tail estimates have Monte Carlo error, and both
approaches can be inaccurate for heavy-tailed effects.

For records, each $8X_i$ is an integer between $-8$ and $8$. Let
$z=\min_i 8X_i$ and $f(u)=\sum_i u^{8X_i-z}$. The probability mass of
the bootstrap mean at $(nz+j)/(8n)$ is the coefficient of $u^j$
in $f^n$ divided by $n^n$. Choose a power of 256 larger than $n^n$.
Evaluating $f$ at this base, raising the resulting integer to $n$
and reading consecutive digits gives all coefficients exactly, since
their sum is $n^n$ and none can cause a carry. The
[implementation](bench/retention_stats.py) inverts the CDF at $p$ and
$1-p$. This removes simulation error for the percentile component.
The resulting interval still relies on sampling assumptions for
population coverage.

**Bounded sensitivity check.** For $X_i\in[-1,1]$ put
$Z_i=(1+X_i)/2$. At a hypothesized mean $\mu\in(0,1)$ define

$$
E(\mu)=\frac{1}{|\Lambda|}\sum_{\lambda\in\Lambda}
       \prod_{i=1}^{n}(1-\lambda+\lambda Z_i/\mu),
\qquad
\Lambda=\{1,3/4\}\cup\{2^{-j}:1\le j\le10\}.
$$

At the true mean, independent observations with that common mean give
each product expectation one. Conditional means equal to $\mu$ given
all earlier observations also suffice. The mixture is nonnegative
and nonincreasing in $\mu$. Markov's inequality bounds the chance of
$E(\mu)\ge1/p$ by $p$. Invert by bisection to obtain a lower bound
and apply the construction to $1-Z$ for the upper bound. Transform
back to $[-1,1]$. The boundary means are degenerate. A constant
recall contrast uses these bounds in place of zero-width empirical
intervals. A constant unbounded contrast stops the analysis.
For varying recall contrasts report this as a separate finite-sample
sensitivity analysis, with the same multiplicity allocation. Its
coverage guarantee is separate from the approximate primary intervals.

For simultaneous intervals $[L_i,U_i]$, the minimum surplus lies in
$[\min_i(L_i-b_i),\min_i(U_i-b_i)]$ whenever all intervals cover.
For stale answers retain only the interval indexed by the control
with highest observed corrected recall. Its target is the effect
against that selected control. Keep all individual contrasts visible.
The design treats site groups as exchangeable draws from a population
of qualifying long documents. Grouping and overlap filters cannot
guarantee independence. The reported uncertainty excludes training,
checkpoint and implementation variation.

#### How much can 128 paired documents establish?

The record intervals above can miss rare differences even when we
compute the entire bootstrap law exactly. Consider a single comparison
of corrected recall. Independently on each document let the candidate
gain four correct answers with probability $1/74$, lose one answer with
probability $1/74$ and tie otherwise. Then $X$ takes values
$1,-1/4,0$ and its mean is $3/296$, above the target $0.01$.

Suppose a sample contains losses and ties but no wins. If $a$ is its
fraction of losses, every resampled mean is nonpositive. The paired
Student upper endpoint is

$$
\frac{-a+t\sqrt{a(1-a)/127}}4
\ \le\ \frac{\sqrt{1+t^2/127}-1}{8}
\ <\ 0.00765 .
$$

The first inequality follows by applying Cauchy–Schwarz to the unit
vector $(1-2a,2\sqrt{a(1-a)})$. Both critical values are below four.
For instance, the Student density at zero is below
$1/\sqrt{2\pi}<0.4$, since Cauchy–Schwarz gives
$\Gamma(x+1/2)^2\le\Gamma(x)\Gamma(x+1)$ at $x=127/2$.
Bounding the density at $x\ge4$ by $x/4$ times itself and integrating gives an upper
tail at four below $0.4(127/504)(127/143)^{63}<1/7680$.

This sample contains two distinct values, so the constant-sample safeguard does not apply.
Even the larger of the two upper endpoints excludes the true gain.
The event has probability

$$
(73/74)^{128}-(72/74)^{128}-(1/74)^{128}>0.145 .
$$

Negating every difference gives the corresponding false clearance
at a margin of $-0.01$. These are examples on the allowed support,
not estimates of the error rate for either model. They explain why
the bounded intervals matter even for nonconstant differences.

**A power limit for bounded differences.** Consider any test that
clears the threshold $b$ with probability at most $p$ for every
i.i.d. law on the allowed support with mean at most $b$. Take a law
$P$ with mean $d>b$, where $-1<b<1$, and set
$\rho=(1+b)/(1+d)$. The law $Q=\rho P+(1-\rho)\delta_{-1}$ has mean
$b$. With probability $\rho^n$ the entire sample under $Q$ comes
from $P$. Thus even a randomized test has power at most

$$
\min\{1,\ p[(1+d)/(1+b)]^n\}.
$$

The analogous bound for excluding $b$ when $d<b$ replaces the ratio
by $(1-d)/(1-b)$. These bounds assume that a document with either
extreme difference is allowed. They concern one contrast at the
specified tail allocation. Stronger modeling assumptions or a different
allocation can change them.

| Tail allocation | RWKV-7 | Bolt |
| --- | ---: | ---: |
| $p$ | $1/5280$ | $1/7680$ |
| Upper bound on power at $n=128$, $d=0.02$, $b=0.01$ | 0.067% | 0.046% |
| Necessary documents for 80% power at those effects | 848 | 886 |
| Necessary documents for 80% power to exclude $b=0.01$ at $d=0$ | 831 | 868 |

The counts round $\log(0.8/p)$ divided by the corresponding log ratio
up to an integer. They are necessary conditions. A particular test
can require many more documents. In particular, on an all-tie sample
a deterministic upper limit with this uniform guarantee must reach
at least $1-p^{1/n}$, about 6.48 or 6.75 percentage points at $n=128$.
Otherwise assign a positive probability between the reported limit
and $1-p^{1/n}$ to a gain of one, with ties elsewhere. The all-tie
sample alone then exceeds the permitted error probability. The paired Student
and percentile envelope has no such uniform guarantee. The finite-sample
sensitivity check has one under the assumptions above.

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

### A local scale fit can shorten memory

The full-matrix INT4 control and the channel-aligned group-of-64
control choose different scales. Both group the key coordinates of
one value column. At 2,304 bytes per head neither carries a delayed
write. For a group $x$, form the integer vector $u$ by rounding
$7x/\lVert x\rVert_\infty$ to nearest, using zeros for a zero group.
The [row codec](cpp/codec.h) refits the scale as
$\langle x,u\rangle/\lVert u\rVert^2$ when $u\ne0$ and stores FP32.
The [channel-aligned codec](cpp/periodic.h) keeps the peak scale
$\lVert x\rVert_\infty/7$ rounded to FP16.

An exact example separates scale choice from scale precision. Start
one column at $\mathbf 1\in\mathbb R^d$ with $d>1$. Apply only the
diagonal decay $\operatorname{diag}(1,\lambda,\ldots,\lambda)$ at
each subsequent step, with $13/14<\lambda<1$. Probe the first coordinate.
For either scale rule, starting from a positive constant column gives
an integer vector of all sevens after decay. In exact scale arithmetic
both decoded columns stay constant across coordinates. Their levels
after $t$ rounds of decay and compression are

$$
c_t^{\rm fit}=\left(\frac{1+(d-1)\lambda}{d}\right)^t,\qquad
c_t^{\rm peak}=1.
$$

Indeed the refitted level is the arithmetic mean of the decayed column,
while the peak level copies its maximum. The refit minimizes instantaneous
squared error for those integer codes, yet the squared error on the probe
tends to one. The peak rule has zero error on this probe and can have
large errors on the decaying coordinates. For $d=64$, $\lambda=0.98$ and
$t=128$ the refit retains only about 0.07846 of the first coordinate.
This gives a mechanism for selective loss in a recurrence. Isolating the
cause of a checkpoint's perplexity also requires measuring its full trajectory.

### Mixed-width dual-axis control

The supplemental [STEPQuant](https://arxiv.org/abs/2609.38169) comparison
adapts its key-row variant to the affine RWKV-7 transition. For each key
coordinate compute $\omega_i=\mathbb E[(A_t^\top q_t)_i^2]$ and
$\ell_i=\mathbb E[\log d_{t,i}]$ from the first eight training trajectories.
Use $w_i=\omega_i^{1/8}$ divided by its geometric mean within the head, and
$L_i=\sum_{j=0}^{1023}\exp(2 j\ell_i)$. The diagonal retention model omits
the rank-one term in $A_t$ when computing $L_i$.

For an updated matrix $X$ set
$r_i=\sqrt{\mathrm{mean}_j |X_{ij}|/w_i}$, $s_i=2^{8-b_i}r_i$ and
$Y_{ij}=X_{ij}/s_i$. The symmetric integer range is
$[-a_i,a_i]$ with $a_i=2^{b_i-1}-1$. Initialize each column scale by
$\max_i |Y_{ij}|/a_i$ over nonpivot rows. Round $Y_{ij}/c_j$ to the
nearest in-range integer $z_{ij}$, take one weighted least-squares step

$$
c_j \leftarrow \frac{\sum_i (w_i s_i)^2 z_{ij}Y_{ij}}
{\sum_i (w_i s_i)^2 z_{ij}^2},
$$

and round the codes again with the resulting scale. Retain the old scale
for a zero denominator. Store row and column scales in FP16, including
scale slots for pivot rows. A pivot itself is stored in FP16. All widths
share the same read-before-compression convention.

[Calibration](bench/stepquant.py) samples complete states after tokens
128, 256, 384 and 512. For each layer, retain the 13 rows with largest
lifetime-weighted reduction in reconstruction MSE from four bits to FP16.
This rounds the pivot fraction in the key-row configuration of STEPQuant
to a whole number of rows per layer. Exclude these rows and estimate the
error curve of each other row using shared column fits at each homogeneous
width $b\in\{2,4,6,8\}$. Use exact multiple-choice dynamic programming
to minimize the sum of these errors weighted by $L_i$. At inference refit
the column scales jointly at the assigned widths. The offline objective
is a proxy because these joint scales depend on the assignments.

The `step4` control charges all pivots **inside** the same total byte
constraint as the other policies. The average code width, including pivots,
is four bits. With $d=64$, scales cost another half bit per entry, giving
2,304 bytes per head on average. The `dual4` ablation uses the same scaling
with homogeneous four-bit codes and no pivots. Both charge $14d^2+32d$
products or divisions per head. Two products per coordinate unpack the
state, five cover the transition and read, and seven cover normalization,
the initial column bound, two code assignments and the least-squares sums.
The remaining term covers row and column scalars. Precision maps and
impact weights are static. [The kernel](cpp/dual.cpp) uses a single head
of floating-point scratch and byte-packed integer rows.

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

## Allocation after rounding

The optional `packet` policy minimizes forecast loss **after encoding**.
It retains the original candidate planes and donation indices so the only
change at a matched pool size is how the candidates compete. It uses no
future queries.

### A counterexample to marginal sorting

Consider one incoming factor with value direction $e_1$ and key coefficient
$(0,1,1)^\top$. Let a diagonal transition turn that coefficient into
$b=(0,3/5,4/5)^\top$ and add $e_1 e_2^\top$. Take identity weighting and a
zero floor. The two key factors are orthogonal with equal norm, so the tie
rule retains the incumbent when one column must be removed. In signed
four-bit storage with a least-squares scale, $b$ is represented by
$(43/370)(0,5,7)^\top$. The squared error is $\epsilon=1/1850$.
Every other factor is exact. With zero, one and two removals the losses are
$\epsilon,1+\epsilon,2$. The second marginal $1-\epsilon$ is strictly less
than the first. Thus the exchange proof for the ideal planes no longer
applies, even with exactly orthogonal value directions.

### Pricing without a dense matrix

Write $\langle X,Y\rangle_C=\operatorname{tr}(X^\top C Y)$ for the
forecast inner product. After projecting the incoming write, let $b_i$ be
the updated incumbent keys, $\widehat b_i$ their decoded versions, $u_i$
the original decoded value directions and $w$ the residual innovation.
Relative to storing only the updated incumbents, the common residual is

$$
E=\sum_i(b_i-\widehat b_i)u_i^\top+\beta k w^\top.
$$

For an affine update take $\beta=1$. The identity also holds when decoded
columns of $U$ are no longer orthogonal, since $w$ is whatever remains
after subtracting the projections used in the update. Define $P$ as the
decoded new column's outer product, $I$ as the decoded incumbent it could
replace, $T$ as the decoded rotated replacement and $D$ as a donor after
rotation. For an innovation with an incumbent, the three residuals are

$$
E-P,\qquad E+I-T,\qquad E+I-T+D.
$$

If the rotated column is donated then $D=T$. With an empty head the second
residual is just $E$. Without an innovation the alternatives are $E$ and
$E+D$. Disallow unavailable choices. Expand the squares and cancel the
common $\lVert E\rVert_C^2$. Each residual inner product needs only vector
dots because
$\langle xy^\top,uv^\top\rangle_C=(x^\top Cu)(y^\top v)$.
Only four changed outer products can appear in any head. The native
implementation scores these differences directly, then applies the same
causal head scale to all differences. The trace reports unscaled loss
relative to the fully expanded encoded state. Differences can have either
sign. A negative value means that removing a rank reduced the error.

### Exact allocation with two possible removals

Fix the number of removals to the smallest that fits the pool after
respecting the caps. This fixes total occupancy and excludes voluntarily
discarding more columns just because rounding happens to favor it.
Apply any compulsory removals. If ordinary offers suffice, forbid
deferrals below the floor. Otherwise consume all ordinary offers before
selecting the remaining deferrals. Subtract the new base cost of each
head. Each remaining cost list is $(0)$, $(0,a)$ or $(0,a,b)$.

**Proposition 6.** For any such real-valued lists, a minimum-cost
allocation of exactly $K$ removals can be found in $O(H\log H)$ comparisons
and $O(H)$ auxiliary space, including backtracking.

*Proof.* Split each list with $b\ge 2a$ into two singles of costs $a$ and
$b-a$. Sorting all single costs with the first removal first at a tie
preserves feasibility. Keep the lists with $b<2a$ as pairs. Two partially
used pairs cannot occur in an optimum. Replacing their first removals by
both removals from the pair with smaller $a$ costs strictly less.

Order the pairs by increasing total cost $b_i$, starting at index one.
Let $B_p$ be the sum of the first $p$ totals and $B_0=0$. For $2p$ removals
from pairs the optimum is $B_p$. For $2p+1$ it is

$$
\min\left(
B_p+\min_{i>p} a_i,\quad
B_{p+1}+\min_{i\le p}(a_i-b_i)
\right),
$$

with missing options valued at infinity. Indeed, if the partially used
pair lies outside the cheapest $p$, take all $p$ and add that first
removal. If it lies inside, take the cheapest $p+1$ and undo its second
removal. Prefix and suffix minima with their indices give all these costs
in linear time after sorting. For each possible number of removals from
pairs add the cheapest prefix of singles that reaches $K$. Record the
best split and partial index. Reconstructing its choices is linear. ∎

This result is exact for the prescribed menu and arithmetic in the reals.
The [implementation](cpp/packet.h) forms the dots in FP32 and accumulates
their products in FP64. It need not find the best
plane if the plane itself were optimized after rounding.

#### Selecting a single capacity without sorting

The preceding construction gives optimal costs for every possible
number of pair removals. A live update needs only one capacity. The
[packet allocator](cpp/packet.h) finds it with one order statistic,
linear scans and $O(H)$ storage.

Replace each discounted pair $(0,a_i,b_i)$ by two offers at $b_i/2$.
Keep the single offers from the proof of Proposition 6, including the
two increments of a convex list. Break a tie by preferring singles to
pairs, then by head and then by increment number. Each pair occupies
two consecutive positions. The sum of the $K$ lowest prices is a lower
bound since the first removal from a discounted pair really costs
$a_i>b_i/2$. If the boundary splits no pair this bound is attained.

Otherwise let $j$ be the split head and $q=b_j/2$. Discard the selected
half temporarily. There are now $K-1$ selected offers, with $s$ singles
and $p$ full pairs. Let $S$ and $P$ be those selected singles and pairs.
The exact extra cost, relative to their total, is the smallest of four
numbers, ignoring unavailable moves.

| Move | Extra cost |
| --- | --- |
| Add the cheapest remaining single | $\min_{u\notin S} c_u$ |
| Make one removal from an unselected pair, possibly $j$ | $\min_{i\notin P} a_i$ |
| Take both offers at $j$ and return a second removal from $P$ | $b_j+\min_{i\in P}(a_i-b_i)$ |
| Take both offers at $j$ and return the most expensive selected single | $b_j-\max_{u\in S} c_u$ |

Here $u$ ranges over single offers of cost $c_u$, and $i$ over
discounted pairs. Returning a tied single in reverse selection order
preserves precedence.

*Proof.* If there is no partially used pair in the optimum, the
difference between the number of selected singles and $s$ must be odd.
For at least $s+1$ singles it suffices to consider exactly $s+1$.
Replacing two more singles by the next full pair cannot increase cost,
since those singles each cost at least $q$ and the available pair costs
at most $2q$. The converse exchange reduces any solution with at most
$s-1$ singles to $s-1$ singles without increasing cost. These boundary
solutions give the first and last moves.

If an optimum uses a partial pair $i$, it uses only one by Proposition 6.
Set aside its true first cost and delete both copies of $i$ from the
relaxed list. The cheapest $K-1$ remaining offers can be taken without
splitting a pair. If $i\notin P$, these offers are $S$ and $P$.
If $i\in P$, replace its two copies by the two copies of $j$. Thus
the middle two moves cover every partial solution. This proves
optimality for the given prices, including negative prices and ties.

The boundary splits a pair exactly when the first unselected offer
in sorted order is its second copy. A partition around that order
statistic suffices. The C++ implementation doubles the comparison
prices by addition, compares local cost changes and uses
`std::nth_element`, with linear average comparison count. A worst-case
linear selection primitive gives the corresponding worst-case bound
in the comparison model. The argument is in real arithmetic. Results
can depend on floating-point rounding near a tie.

For a diagonal metric the extra arithmetic allowance over $P(R)$ is

$$
R(5d_k+4d_v+8)+H(24(d_k+d_v)+256).
$$

Per incumbent this covers one more key decoding and up to four pairs of
dots with preweighted atoms. The head allowance covers decoding and
weighting these atoms, their mutual products and the innovation terms.
As in the plane budget, comparisons and data movement are outside this
count. The sorted implementation takes $O((R+H)(d_k+d_v)+H\log H)$
work per update. Selection reduces this to $O((R+H)(d_k+d_v))$ on
average. Neither expression depends on context length. The working
arrays use $O(H+d_k+d_v)$ space. The carried state format is unchanged.

### How a prediction error can change the allocation

Consider a fixed table of action costs $c_{hj}$ with $j$ removals at head
$h$. An action is unavailable if its cost is infinite. Assume at most three
entries per head indexed by $0,1,2$ and fix the total number of removals.
A head price multiplier scales its entire row, just as the live sensitivity
scales the residual costs in RWKV-7. Holding the menu fixed isolates this
source of uncertainty from changes to a rotation or to the incoming state.

**Proposition 6a.** Given a feasible allocation $a$, one can check its
optimality and, if optimal, compute its exact stability radius in a single
pass with $O(H)$ arithmetic and comparisons and constant auxiliary space.
The radius is the largest $r\in[0,1]$ such that $a$ remains a minimizer
for every independent choice of multipliers in $[1-r,1+r]$. The result
allows ties, missing actions and nonconvex prices.

*Proof.* For any feasible competitor $b$, put
$\Delta_h=c_{h,b_h}-c_{h,a_h}$, $G=\sum_h\Delta_h$ and
$D=\sum_h|\Delta_h|$. Its smallest possible cost minus that of $a$
is $G-rD$, attained by taking the lower multiplier for positive differences
and the upper multiplier for negative ones. An unchanged row contributes
nothing. Assign the ratio $G/D$ the value one if $D=0$.

The displacements $b_h-a_h$ are integers between $-2$ and $2$ summing
to zero. Ignoring unchanged heads, partition them into exchanges on
distinct heads of the following four types.

$$
(+1,-1),\quad (+2,-2),\quad (+2,-1,-1),\quad (-2,+1,+1).
$$

Remove cancelling pairs until none remain. Any remainder must consist
of twos of one sign and ones of the other, which group into triples.
Each group alone gives a feasible alternative. Since the groups are
disjoint, the ratio for the full change is a weighted mean of the group
ratios with weights $D$, unless all differences vanish. Thus the minimum
ratio is attained on one pair or triple, or is one when no exchange exists.
A negative minimum certifies suboptimality. Otherwise it is the radius.

For each displacement keep the three smallest available differences and
their head indices. To see why this suffices, write the ratio as
$(P-N)/(P+N)$, where $P$ and $N$ are the sums of the positive parts and
negative magnitudes. It is nondecreasing in each signed difference, also
when the denominator vanishes under the stated convention. At most two
other heads in any exchange can block a replacement. Any chosen difference
outside its retained list can therefore be replaced by a retained one
without increasing the ratio. Checking all distinct-head combinations of
the four short lists takes constant work. ∎

Three heads can be necessary. For rows $(10,10,6)$, $(99,3,0)$ and
$(99,2,0)$, start at $(0,2,2)$. Every pair has ratio at least $95/103$,
but switching to $(2,1,1)$ has differences $(-4,3,2)$ and ratio $1/9$.
The [certificate](wigra/stability.py) compares ratios exactly for the
supplied binary64 table and returns the exchange when the margin is below
one. The complexity counts bounded-size operations on those inputs. It
does not include constructing the table or finding an initial solution.

**Cost of instability.** At a larger radius the optimal allocation can
change while the excess cost of keeping $a$ stays small. The exact worst
excess over the same box is

$$
\max_{b:\,\sum_h b_h=\sum_h a_h}
\sum_h(-\Delta_h+r|\Delta_h|).
$$

Indeed the two maxima, over multipliers and competitors, commute. The
worst competitor can now combine several disjoint exchanges. A dynamic
program over heads and total removals computes this quantity in
$O(H(K+1))$ work for $K$ removals. The [replay](bench/stability.py) uses
integer arithmetic after a common dyadic rescaling for rational radii.
It checks that the maximum is zero exactly when the linear certificate
covers that radius.

For a nominal minimizer with nonnegative action costs and total loss
$L$, worst excess is convex in $r$ and lies in $[0,2rL]$. It is a
maximum of affine functions including zero. After perturbation the
chosen action costs at most $(1+r)L$ and every competitor costs at
least $(1-r)L$. The bound is sharp for two identical heads with costs
$(0,1)$ and one removal. All guarantees concern the supplied menu.
The radius alone gives no bound on actual forecast error or downstream
recall.

## Adversarial queries and label recall

A rank bound on squared error does not by itself bound the number of
correct classifications. For $n\geq 3$ orthogonal addresses and matching
one-hot labels, the matrix $M_{ij}=\cos(2\pi(i-j)/n)$ reads every label
correctly. The sine and cosine addition rule gives rank two. Yet the
optimal rank-two squared error against the identity is $n-2$ in total.

A nonzero robustness radius changes the problem. Use the same read
matrix for all possible queries at a given time. Perturb a unit address
$u$ to $(u+z)/\lVert u+z\rVert$ with $\lVert z\rVert\leq\epsilon<1$.
The class score of word $v_c$ is the query's inner product with $Mv_c$.
Ties use a fixed order.

**Proposition 7.** If $n\geq 2$ orthonormal addresses with distinct
labels are classified correctly for every allowed perturbation,
$\operatorname{rank}(M)>2(n-1)\epsilon^2$.

*Proof.* Project into the column space of $M$ with orthogonal projector
$P$. Every pair of projected centers must be more than $2\epsilon$ apart.
Otherwise each can move to the same midpoint in that subspace using a
feasible perturbation. Subsequent normalization scales each score vector
by a positive factor, so both classifications are identical. But

$$
\sum_{i<j}\lVert P(u_i-u_j)\rVert^2
=n\sum_i\lVert Pu_i\rVert^2-\left\lVert P\sum_i u_i\right\rVert^2
\le n\operatorname{rank}(M).
$$

Comparing with the strict lower bound on all pairwise distances proves
the claim. For one-hot addresses and labels, centering the identity by
subtracting the all-ones matrix divided by $n$ gives rank $n-1$ and
works for every $\epsilon<1/\sqrt{2}$. ∎

For an incoming rank $r$ the current read uses $M=AS+kv^\top$, which
can have rank $r+1$. The proposition applies to this expanded matrix.
It requires orthonormal addresses and distinct labels. The general
measurements below use the actual vocabulary and addresses.

### An exact separation on a clustered dictionary

The following construction separates the effect of rank, the update
rule and the coordinate system. Take eight heads of width 64 and the
same resource limits as for the primary stream. Write 64 unit keys with
distinct labels in each head, then ask one uniformly selected question
with no simultaneous write. An address is safe if its answer is correct
for every perturbation of norm at most $1/5$ before normalization. Count
the safe addresses among all 512 head-address pairs at this fixed state.

Let $h_i$ be the rows of a normalized Sylvester Hadamard matrix $H$ of
order 64, written as column vectors with first coordinate $1/8$. Set

$$
a=2/7,\qquad b=\sqrt{1-63(a/8)^2}-a/8,\qquad
k_i=a h_i+b e_1 .
$$

The first coordinate of every key is $a/8+b$. Its other 63 coordinates
have magnitude $a/8$. Thus the keys have unit norm and distinct keys
have inner product $c=1-a^2=45/49$. Take the values $v_i$ to be any
permutation of the Hadamard rows. The vocabulary consists of these 64
vectors. A policy sees the numerical writes. It must commit its state
before learning the address or perturbation.

**Corollary to Proposition 7.** Across linear reads of rank at most
48 per head with a total of at most 255, exactly 263 safe addresses
are attainable in real arithmetic.

*Upper bound.* At a head with rank $r$, consider any $m\ge 2$ safe
addresses. Apply the proof of Proposition 7 to this subset, using
$k_i-k_j=a(h_i-h_j)$. It gives

$$
r>2(m-1)(\epsilon/a)^2=\tfrac{49}{50}(m-1).
$$

For integer $r\le 48$ this implies $m\le r+1$. The bound also holds
for $m\le 1$. Summing gives $255+8=263$. The same bound holds in
expectation for a randomized state when the adversary sees its realization.

*Attainment.* Give seven heads rank 32 and one rank 31. At rank $r$
select any subset $J$ of $m=r+1$ keys. With $\bar v$ the mean of the
selected values, use the centered map

$$
M_J=\sum_{i\in J}h_i(v_i-\bar v)^\top .
$$

Its rank is $m-1$. The common offset $b e_1$ drops out because all
$h_i$ have the same first coordinate. At a selected address the distance
to the boundary against another selected label is $a/\sqrt{2}$. Against
an unselected label the distance is $a\sqrt{1-1/m}$. Both exceed $1/5$.
This is an oracle over real maps. It pays neither for computing the map
nor for representing its entries with finite precision. ∎

**Two full-rank updates.** The additive state $\sum_i k_i v_i^\top$
gives each correct class a gap of $a^2$ at the center. Each competing
normal has length $a\sqrt{2}$, so all 512 addresses are safe. In contrast,
a dense delta rule with unit rate and no decay returns the last class
throughout every ball. Each earlier coefficient vector is first
projected off the next key, reducing its norm to $\sqrt{1-c^2}$.
Later projections cannot increase this norm. Before query normalization,
every earlier score is at most $(1+\epsilon)\sqrt{1-c^2}$, below the last
class score of at least $c-\epsilon$. Even removing the rank constraint
would therefore leave this particular update with eight safe addresses.

**Two reads of the same sign codes.** In the signed frame the normalized
decoded keys equal $h_i$ and all decoded values are the same positive
multiple of their label vectors. With continuous queries, softmax
preserves the ordering of dot products. Orthogonality of the values
makes the class scores proportional to those weights. The minimum
pre-normalization gap between the matching key and any rival is at least
$a-\sqrt{2}\epsilon>0$. The softmax cache protects all 512 addresses.

Hamming distance on the same signs answers every center correctly.
Every rival differs at exactly 32 of the small coordinates. Multiply
17 of the differing coordinates by $-1/4$, moving a distance
$5\sqrt{17}/112<1/5$. The rival is now 15 sign flips away, closer
than the original at 17. No address is safe.

**Changing coordinates.** Multiply the key and query columns by $H$,
leaving the value space unchanged. Now $k_i'=a e_i+(b/8)\mathbf{1}$,
which is positive in every coordinate. All pairwise distances and
the real linear optimum are unchanged. Both caches replace exact code
matches. Only the last value survives and both have eight safe addresses.
This construction depends on the frame and the vocabulary. It gives
no distributional ordering of the methods.

In this example, four-bit factors use $8\cdot4+255\cdot72=18{,}392$
bytes. Each sign cache allocates $8(4+143\cdot16)=18{,}336$ bytes.
The respective product envelopes are 388,704 and 464,128, below the
common limit of 524,288. The [finite evaluation](bench/geometry.py)
computes the oracle maps, rebuilds each native state independently
for every query and replays one perturbation per address. The exact
claims above concern the real-valued formulas and the discrete codes.

### When random noise leaves sign lookup nearly perfect

Consider the [routing experiment](bench/routing.py) in real arithmetic.
Draw all distinct key vectors, vocabulary vectors and noise directions
independently and uniformly on the unit sphere in $d=64$ dimensions.
Draw the schedule, address indices and labels independently of these
vectors as in the generator. The two routes share every draw. Add noise
of norm $1/5$ before normalizing each query.

**Isotropic routing bound.** With 143 sign pairs per head, the error
probability of Hamming lookup on any scored query in either route is
below $5.94\cdot10^{-8}$. The probability of answering *every* query in
both routes correctly on 1,536 independent streams exceeds $0.71495$.
The second statement allows dependence among the probes of a stream.
Both are model calculations for spherical draws. They omit
floating-point rounding and impose no constraints on adversarial noise.

*Proof.* A query concerns an earlier write in the same 128-step phase.
There are fewer intervening writes than slots. The cache moves a
duplicate code to the end and otherwise discards the oldest entry when
full. A missing or overwritten target code therefore requires a collision
with another address. Count all such collisions and all distance ties as
possible errors, including ties with the current write.

**Competing addresses.** Let $F$ be the number of signs changed when
moving from the target $X$ to $X+Y/5$ for independent unit vectors $X,Y$.
A given unrelated key has Hamming distance distributed as
$\mathrm{Binomial}(d,1/2)$ conditional on $X,Y$. Count all competing
addresses through the current phase, regardless of cache membership.
This avoids conditioning on the survival of a competing code.

For a prescribed set of $k\le d-2$ coordinates, the density of the
projection of $X$ onto those coordinates is proportional to
$(1-\|x\|^2)^{(d-k-2)/2}$ on the unit ball. Its maximum is
$\Gamma(d/2)/(\pi^{k/2}\Gamma((d-k)/2))$. Conditional on $Y$, a sign
change on each coordinate restricts $X$ to a box with side lengths
$|Y_i|/5$. The squares of the coordinates of $Y$ have the Dirichlet law
with parameters $1/2$, by normalizing independent squared Gaussians.
Thus $\mathbb E\prod_{i=1}^k|Y_i|=\Gamma(d/2)/(\pi^{k/2}\Gamma((d+k)/2))$.
Multiplying the maximum density by the mean volume gives

$$
\Pr[\text{all prescribed signs flip}]\le b_k=
\frac{\Gamma(d/2)^2(5\pi)^{-k}}
{\Gamma((d-k)/2)\Gamma((d+k)/2)}.
$$

For larger $k$ use $b_{d-2}$ by dropping constraints. In particular
$\mathbb E\binom Fk\le\binom dk b_k$ without independence of the sign
changes. Write $G(j)=2^{-d}\sum_{i=0}^j\binom di$ and let $\Delta$ be
the forward difference. Expanding the shift operator
$(I+\Delta)^F$ and dropping negative terms gives the per-competitor bound

$$
\mathbb E G(F)\le\sum_{k=0}^d
\max(0,\Delta^kG(0))\binom dk b_k < p=3.336\cdot10^{-10}.
$$

**Decoding a value.** For a stored unit word $V$, the decoded vector
is a positive multiple of its sign vector. The correct score after
normalization is $S=\|V\|_1/\sqrt d$. An independent vocabulary word
beats or ties it with conditional probability at most
$(1-S^2)^{(d-1)/2}/2$. To see this, express the other word as a normalized
Gaussian and align the first axis with the decoded vector. The first
Gaussian must exceed $S/\sqrt{1-S^2}$ times the norm of the remaining
coordinates. Apply $\Pr[Z\ge x]\le e^{-x^2/2}/2$ for a standard normal
and $x\ge0$ by translating the tail integral. Average over the remaining
squared norm using its chi-square Laplace transform.

The logarithm of this cap bound is concave in $S$. Its tangent at $2/3$
has slope $-t$ for $t=378/5$. For a standard Gaussian vector $W=RV$
with independent radius and direction, $\mathbb E R\le\sqrt d$ and
$\mathbb E R^2=d$. Jensen's inequality conditional on $V$ gives

$$
e^{-tS}\le
\mathbb E\left[\exp\left(-b\|W\|_1+\tfrac25(R^2-d)\right)\mid V\right],
\qquad b=t/d=189/160.
$$

Put $a=1/5$ and $I_j=\int_0^\infty x^j e^{-ax^2/2-bx}\,dx$.
Integration by parts gives
$0<a^3 I_3=b^2+2a-(b^3+3ab)I_0$.
Using independence of Gaussian coordinates, the probability of error
from this particular competing word is at most

$$
\tfrac12(5/9)^{63/2}e^{2t/3-2d/5}
\left[\sqrt{2/\pi}\,\frac{b^2+2a}{b^3+3ab}\right]^d
< q=4\cdot10^{-12}.
$$

**Counting the two routes.** Each head receives 176 distinct addresses
over four phases in either route. A union bound gives $175p+255q$
for a single probe. For a joint count, take the union of addresses seen
by the target row and column up to and including the current phase.
Each phase with that row busy contributes at most $80+44-40=84$
addresses, and each quiet phase at most $8+44-4=48$. The row alternates.
Each phase has equally many probes on busy and quiet rows. Subtracting
the target leaves at most 65, 131, 197 and 263 competitors on average
in successive phases. The first phase scores 896 probes after warm-up.
Each later phase scores 1,008 after the first visit to each cell.
An address common to both routes has the same score in both.

There are only $256\cdot255$ possible ordered vocabulary confusions
per stream, regardless of the number of queries. The chance of any
error on one paired stream is therefore smaller than

$$
u=[896\cdot65+1008(131+197+263)]p+256\cdot255q=0.0002184248448.
$$

Independence across streams gives the lower bound $(1-u)^{1536}$.
The [rational calculation](bench/isotropic.py) uses $\pi>3.14159$,
$e<2.71829$ and $e^{0.4}>1.48$. ∎

### A per-query bound and a replayable perturbation

The [robustness evaluation](bench/robustness.py) takes the same sampled
address and gold class as the original stream. It changes only the
query. Every included policy carries the same state for any sequence
of query changes, since its writes and admissions are query independent.
The evaluator may inspect the correct label. The policy receives only the
resulting numeric query and the usual write inputs.

For the linear read, put $a_c=M(v_y-v_c)$ for the correct class $y$.
The largest open ball of strict correctness at a correctly classified
center has radius

$$
\rho=\min_{c\ne y}\frac{u^\top a_c}{\lVert a_c\rVert}.
$$

A zero normal precludes strict correctness. Cauchy–Schwarz bounds the
change in each score gap by $\epsilon\lVert a_c\rVert$. Moving directly
against the closest normal attains this bound for that competitor.

For the Hamming cache, locate the entry with the center's exact sign
code. It is present because the 143 retained writes per head exceed the
longest probe lag. Upserts keep the latest code, and the new write
participates before eviction. If its decoded label is incorrect, the
center already fails. Otherwise, a wrong entry at Hamming distance $d$
must overtake the match to cause an error. Flipping one differing bit
closes two units of distance. A newer entry needs $\lceil d/2\rceil$
flips, an older one needs $\lfloor d/2\rfloor+1$. The infimum squared
cost is the sum of the corresponding smallest $u_j^2$ on differing
coordinates. A distance to a sign boundary is an infimum because zero
is assigned a particular sign. Take the cheapest such challenge. It
may still lose to another correct label, giving a conservative bound.

For continuous softmax reads on the same sign codes, let $k_i$ be the
unit keys, $w_i$ the decoded values and $a$ the matching entry. The new
write uses its full input values. Put
$m_i=\min_{c\ne y} w_i^\top(v_y-v_c)$ and $b_i=\max(0,-m_i)$.
A sufficient condition for strict correctness over the whole ball is

$$
m_a>\sum_{i\ne a} b_i \exp(24 H_\epsilon(k_i-k_a)).
$$

Divide the score difference by the positive attention weight of $a$.
Each other term is bounded below by the negative of its worst possible
contribution on the right. Here $H_\epsilon(v)$ is the maximum inner
product with $v$ over unit queries at angle at most $\arcsin\epsilon$
from $u$. With $t=u^\top v$ and $s=\sqrt{1-\epsilon^2}$, this is
$\lVert v\rVert$ if $t\geq s\lVert v\rVert$, and
$st+\epsilon\lVert v-tu\rVert$ otherwise. This follows by resolving
the maximizing vector into axial and perpendicular components. Try the
maximizing direction for the largest adverse term.

The tables give sufficient counts at radii 0.10 and 0.20 in the real
arithmetic model of the decoded arrays. The check leaves a slack of
$10^{-6}$ in distance or softmax score margin. These counts do not
certify floating-point operations. A separate native execution counts
cases that survive both the center and one feasible perturbation of
size at most 0.20. This is an empirical upper bound on accuracy against
the worst allowable query for that execution. Finite precision, exact
ties and additional correct entries can separate the two counts.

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

### Separating the sources of residual error

The supplementary [pricing replay](bench/pricing.py) starts from those
same INT8 states. For each sampled decision it materializes the residual
target $M_h$ and freezes the forecast metric $\widehat C_h$, including
the fitted quota multiplier. Its diagnostic quantities are as follows.

| Quantity | Feasible choices |
| --- | --- |
| `spectral` | Global SVD optimum with floor, cap and total rank |
| `limited` | SVD optimum at each width permitted by this write, then exact allocation |
| `menu` | Best allocation over the actual plane choices before encoding |
| `unrounded` | Plane allocator's selected action before encoding |
| `forecast_plane` | Same action after encoding |
| `forecast_packet` | Exact allocation over the encoded alternatives |
| `forecast_stay` | Encoded state with incoming widths unchanged |

All seven losses use the same quadratic forecast. The two SVD references
operate on $\widehat C_h^{1/2}M_h$ itself. This allows a previously rounded
basis to have nonorthogonal columns. Orthogonality is unnecessary for these
two lower bounds. By feasible set inclusion,

$$
L_{\rm spectral}\le L_{\rm limited}\le L_{\rm menu}
\le L_{\rm unrounded},\qquad
L_{\rm limited}\le L_{\rm forecast\_packet}
\le \min(L_{\rm forecast\_plane},L_{\rm forecast\_stay}).
$$

The signed difference `forecast_plane − unrounded` isolates rounding at
the selected action. The difference `forecast_plane − forecast_packet`
measures the avoidable cost of using the pre-encoding prices while keeping
the same menu. It can be small even if rounding is expensive.

The independent replay uses a dynamic program over explicitly decoded
alternatives for this calculation. For the `unanchored` intervention it
divides out the quota multiplier before minimization. All choices are
computed before evaluating the subsequent sixteen probes. The future
losses and hindsight bound share those probes, so their scale can differ
from that of the forecasts. The report checks the common trajectory
against the separate replay, reports each layer and computes paired
differences on article means. Pooling layers in raw loss units can give
one layer much more influence. This is a one-decision intervention on a
fixed trajectory. Only the full-model runs propagate the policy's own
effects to later inputs.

## Attention memory at a block boundary

[NVIDIA Nemotron 3.5 Bolt E2B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)
has a transformer text tower. The allocation problem here is compression of
a **completed global KV prefix**. It is a second application of write-time
pricing. It does not turn the checkpoint into a delta recurrence. The three
global sources at zero-based layers 4, 9 and 14 serve seven attention layers
in total. Shared readers all contribute to the metric for source 14.
Observation uses the last 16 prefix queries after rotary embedding and the
causal masks at their original positions. Questions and continuations arrive
after compression.

### The price of one correction

For one query let $p=\operatorname{softmax}(Kq)$ and $y=V^\top p$. Bolt uses
unit logit scaling. For a perturbation $e$ to value row $i$, the squared
read change is $p_i^2\Vert e\Vert^2$. For a perturbation to key row $i$,
write $y_{-i}$ for the read excluding that row. The relative probabilities
of the remaining rows stay fixed. Hence the exact squared change is

$$
\left[\operatorname{sigmoid}(\operatorname{logit}(p_i)+q^\top e)-p_i\right]^2
\Vert v_i-y_{-i}\Vert^2.
$$

The row-based control stores a low-bit base plus selected rank-one
corrections $e_i r_i^\top$ at unit cost, including the row index and scale.
It ranks the reduction in these single-row losses summed over observations.
The approach treats different errors as additive. They can interact in a
shared softmax, so this is a proxy for a whole block.

### Simultaneous errors in keys and values

The single-row calculation does not control the interaction of several
writes. For a fixed query and unchanged mask, let $z$ be the original
attention logits on the visible rows and $d$ their perturbation. Write
$p=\operatorname{softmax}(z)$, $p'=\operatorname{softmax}(z+d)$,
$y=V^\top p$ and $y'=(V+E)^\top p'$. Let $D_V$ and $D_E$ be the
Euclidean diameters of the rows of $V$ and $E$. The linearized change is

$$
g=E^\top p+\sum_i p_i d_i(v_i-y).
$$

**Finite perturbation bound.** Put $h=\max_i d_i-\min_i d_i$,
$K=\mathrm{KL}(p\Vert p')$ and $T=\tfrac12\lVert p-p'\rVert_1$.
For $s=(\exp(h)-1)/h$ with $s(0)=1$,

$$
\begin{aligned}
\lVert y'-y-g\rVert &\le D_V K+D_E T,\\
K &\le \log s-1+1/s\le h^2/8,\qquad T\le\tanh(h/4).
\end{aligned}
$$

Common logit shifts drop out. The bounds on $K$ and $T$ in terms of $h$
are individually sharp for two rows.

*Proof.* Along $p(t)=\operatorname{softmax}(z+td)$ set
$f(t)=\log\sum_i p_i\exp(td_i)$ and $u(t)=V^\top p(t)$.
Then $f''(t)=\operatorname{Var}_{p(t)} d$ and

$$
u''(t)=\sum_i p_i(t)(v_i-u(t))(d_i-f'(t))^2.
$$

Since $u(t)$ is a convex combination, $\lVert u''(t)\rVert\le D_V f''(t)$.
Integrate against $1-t$ on $[0,1]$. The integral of $(1-t)f''(t)$
equals $f(1)-f'(0)=K$. The remaining term $E^\top(p'-p)$ is $T$ times
a difference of two convex combinations of the rows of $E$ and has norm
at most $D_E T$. This proves the first inequality. The coefficient of
$D_V K$ cannot decrease uniformly. With two scalar values zero and one,
$E=0$ and a fixed nonzero logit increase on the second row, the ratio of
the remainder to $K$ tends to one as its original probability tends to zero.
Indeed $u''(t)/f''(t)=1-2p_2(t)$ tends to one uniformly.

Shift $d$ into $[0,h]$. The secant bound $\exp(d_i)\le1+s d_i$ gives
$K\le\log(1+s x)-x$ for $x=\mathbb E_p d$. Its maximum occurs at
$x=1-1/s$. A distribution on zero and $h$ with this mean attains the
bound. Since $f''(t)\le h^2/4$, integration also bounds that maximum
by $h^2/8$. For total variation let $A=\{i:p'_i>p_i\}$ and $a=p(A)$.
The odds of $A$ increase by at most $\exp(h)$. Thus

$$
T=p'(A)-a\le\frac{a\exp(h)}{1-a+a\exp(h)}-a.
$$

The maximum over $a$ occurs at $a=1/(1+\exp(h/2))$ and equals
$\tanh(h/4)$. Put this mass on the logit increased by $h$, with the
remaining mass on an unchanged row, for equality. The case $h=0$
follows directly. ∎

**Consequence for pricing.** With $b=D_V K+D_E T$, replacing the squared
read change by $\lVert g\rVert^2$ incurs an absolute error of at most
$2b\lVert g\rVert+b^2$. An additive price based on separate changes
$g_j$ with $g=\sum_j g_j$ must also allow for
$2|\sum_{i<j}\langle g_i,g_j\rangle|$. Even with no key error, equal
probabilities and opposite value errors can cancel exactly. These
statements apply to one read at a fixed query. They do not control changes
to later queries, an eviction that changes the mask, or the calibration
of the prices.

### Output fidelity and token loss

Apply the same logit notation to the **output vocabulary**. At a fixed
teacher-forced history, let $c$ be the observed token. The difference in
negative log likelihood satisfies the exact identity

$$
-\log p'_c+\log p_c
=\mathrm{KL}(p\Vert p')-\left(d_c-\sum_i p_i d_i\right).
$$

Both terms share the same log-normalizer change, which cancels on
subtraction. The parenthesized quantity is the increase in the observed
token's logit relative to the dense distribution's mean logit change.
Equivalently, it is the initial slope of the log probability of $c$
along $z+td$. It vanishes in expectation if $c$ is drawn from $p$
independently of the perturbation at this history. On actual text it can
exceed the divergence. The [language score tables](bench/bolt_eval.py)
give its sum as the compressed KL sum plus the dense loss sum minus the
compressed loss sum, without retaining logits or text. The divergence
in this identity is at the vocabulary output, distinct from $K$ inside
an attention read.

### How the cache comparisons spend the budget

Each comparison uses the same global sources after rotary embedding. The
nominal rate applies to the combined key and value payload, including the
metadata needed to decode it. The methods below adapt the published ideas
to a completed, immutable prefix. All continuation tokens remain exact.
The [encoder](bench/bolt_eval.py) selects the following policies.

* **KIVI.** Use [asymmetric two-bit groups](https://arxiv.org/abs/2402.02750)
  over tokens per key channel and over channels per value token. Each
  group of $g$ elements pays for an FP16 offset and step, giving $2+32/g$
  bits per element. Spend the remaining capacity on a recent BF16 segment
  rounded down to whole groups. At 1,024 tokens and 3.125 bits per
  element, neither the 32 nor 64 setting can afford a complete exact
  group. They use 1,179,648 and 983,040 bytes respectively. The suffix
  denotes group size.
* **Rotated scalars.** The [TurboQuant-MSE](https://arxiv.org/abs/2504.19874)
  comparison uses a seeded Haar rotation and spherical Lloyd–Max levels.
  Each row stores one FP16 norm and packed codes. The centered variant
  replaces the rotation with a signed Hadamard transform after centering
  and scaling each channel. Both channel statistics count. Use spare
  bytes to retain recent rows exactly, or the first rows in the variants
  with `sink` in the name.
* **Mixed precision.** The [RDKV](https://arxiv.org/abs/2605.08317)
  [implementation](wigra/rate.py) prices value rows by attention mass
  smoothed over five positions. It prices key channels by the product of
  key and query column norms. Retained values determine the key rows.
  For each matrix, measure normalized squared reconstruction error at
  2, 4 and 8 bits. Also allow deletion and BF16. Search for a feasible
  Lagrange price, then spend the remainder on upgrades by gain per byte.
  This is a heuristic for the discrete problem. Tags, offsets, scales and
  padding count.
* **Joint rank and precision.** The [KV-COBRA](https://arxiv.org/abs/2609.24298)
  [adaptation](wigra/spectral.py) scores centered training eigenvectors by
  energy, also multiplying key energy by projected query power. Optimize
  keys and values separately by dynamic programming. A matrix retaining
  $r$ directions at $b$ bits receives the sum of its top $r$ weights
  times $1-4^{-b}/12$. Ranks are multiples of eight and widths run from
  two to six. Each matrix retains the first four rows exactly, an FP16
  mean and an FP16 RMS per remaining row. An orthogonal transform spreads
  the coefficients before uniform scalar quantization. A separate page
  reference fits an SVD on each group of 128 rows, paying for both FP16
  factors. Its decomposition cost is outside the compute envelope.
* **Token retention.** [SnapKV](https://arxiv.org/abs/2404.14469) motivates
  retaining the 16 observation positions and ranking earlier positions
  by summed prefix attention with a width-five maximum filter. A control
  omits filtering. The [StreamingLLM](https://arxiv.org/abs/2309.17453)
  variant keeps four initial positions and fills the balance with recent
  positions. Each retained pair costs $4d$ bytes. The keys already encode
  their original positions. Future queries can see all retained pairs,
  so the reader requires no position list.

### Pricing feature directions

Separate the first four rows, which will be kept exactly. Center the remaining
rows of each source matrix $X$ by a stored FP16 mean $m$. Fit a fixed
analysis matrix $E$ and inverse $B$ on training documents. With feature
scatter $S$ and a metric $W$ scaled to unit mean diagonal, take
$LL^\top=0.9W+0.1I$ and let $U$ diagonalize $L^\top S L$. Then
$E=LU$ and $B=E^{-1}$. Use observed query second moments for keys and
output projection Gram matrices for values. Multiplication by $E$ transforms
the smoothed metric to Euclidean loss. Projecting in these coordinates is
related to [attention-guided SVD](https://arxiv.org/abs/2610.06927) and
[KV-COBRA](https://arxiv.org/abs/2609.24298).

Each row of $Z=((X-\mathbf1 m^\top)E)^\top$ contributes one outer product
$Z_j^\top B_j$. Zero the first four positions in $Z$. Allocate
$b_j\in\{0,\dots,6\}$ bits per token to direction $j$. A zero omits it,
the first bit admits a rank unit, and further bits improve precision.
Reported ranks count active directions and exclude the mean and exact rows.
A signed orthonormal Walsh–Hadamard transform along tokens precedes scalar
quantization using spherical Lloyd–Max centroids as in
[TurboQuant](https://arxiv.org/abs/2504.19874). This fast transform is
not Haar-distributed, so the spherical distortion curve is a model.

For the live forecast consider independent, zero-mean coefficient errors
of equal variance across token positions. With $a_j$ the key synthesis row,
first-order sensitivity summed over observed queries $s$ is

$$
I_{K,j}=\sum_s (q_s^\top a_j)^2
\sum_{i\ge4}p_{si}^2(1-p_{si})^2\Vert v_i-y_{s,-i}\Vert^2,
\qquad
I_{V,j}=\sum_s\sum_{i\ge4}p_{si}^2.
$$

The value expression uses the smoothed output metric. The key expression
follows by differentiating the preceding sigmoid. The actual roundoff may
be correlated and the read distribution may shift after the prefix.
A training prior $I_0$ estimates the per-source sensitivity to isotropic
noise over 64 observation positions. For a live window of $w$ positions
use $0.75 I_0 + 0.25(64/w)I_j$. The downstream variant further multiplies
this by $\kappa/I_0$, where $\kappa$ is the training KL caused by quantizing
just that matrix at three bits, divided by the training coefficient energy.
All sources use held-fixed calibration transforms at evaluation.

Let $a_j^*$ be this sensitivity estimate times $\Vert Z_j\Vert^2$.
For a uniform point on the unit sphere in $n$ dimensions, the density
of one coordinate is proportional to $(1-x^2)^{(n-3)/2}$. Integration
over each code interval gives the expected squared vector error $D_b$
with $D_0=1$. At every evaluated length the code checks that
$D_{b-1}-D_b$ is positive and decreasing. Each one-bit upgrade then has
equal cost and decreasing benefit $a_j^*(D_{b-1}-D_b)$. As in Proposition 1,
the largest feasible benefits optimize this separable objective. For a
protected share, first take the best upgrades up to each matrix's floor,
then pool the remainder. This is exact for the proxy and the reserved
metadata. It gives no guarantee for language-model KL.

### Pair codebooks before rotary embedding

The [DEFECT](https://arxiv.org/abs/2612.22714) control has three
global sources with 512 key coordinates each. Coordinates $j$ and
$j+256$ form one rotary pair. For each pair $i$ and candidate width
$b\in\{1,2,4,8\}$ fit $2^b$ centers to 32,768 normalized keys taken
before positional rotation. These are 16 training prefixes of length
2,048. The [CPU fit](wigra_pairs.cpp) uses four seeded greedy k-means++
starts and at most 100 full-batch Lloyd updates per start. Reassign
empty clusters to the farthest samples. Stop when squared center
motion is at most $10^{-8}$ times the sum of squared old center
norms. Retain the smallest mean squared Euclidean error $e_{ib}$
after reassignment.

Let $q_i$ be the training mean of the squared query norm in that plane,
summed over heads in every consuming layer. Each consumer contributes
once, including those that reuse the last global source. A uniform
relative angle between query and reconstruction error gives conditional
squared dot-product error $\lVert q\rVert^2\lVert e\rVert^2/2$.
Use $q_i e_{ib}/2$ as a separable price. This approximation ignores
dependence between magnitudes, directional anisotropy and cross terms.
It does not imply isotropic errors for any given prompt.

With a key rate $r$ in bits per scalar, set $B=\operatorname{round}(1536r)$.
The [width assignment](wigra_pairs.py) minimizes the sum of these prices
subject to using exactly $B$ bits per compressed position. For the
first $i$ pairs and $s$ bits the value is

$$
V_{i,s}=\min_{b\le s}\{V_{i-1,s-b}+q_i e_{ib}/2\}.
$$

Start with $V_{0,0}=0$ and all other entries infinite. Conditioning on
the last width proves optimality by induction. A finite final entry
yields a feasible plan by backtracking. Infeasible sums are rejected.
With $P=768$ pairs the fit needs $O(4PB)$ work for allocation, $O(B)$
value storage and $O(PB)$ one-byte decisions. This cost is shared across
requests.

For prompt length $n$, let $a$ be the total exact end positions,
$m=n-a$ divisible by eight, $D=3\cdot512$ and $g$ the group size for
values. Each scalar value uses two bits, and each group uses two
`float8_e4m3fnuz` numbers for scale and minimum. Labels are determined
before rounding the metadata. The retained payload in bytes is

$$
4Da + m B/8 + mD(1/4+2/g).
$$

Selected centers and their pair indices are shared, with
$8\sum_i2^{b_i}+8P$ bytes. The plan charges
$2m\sum_i2^{b_i}+6mD$ products for nearest-center encoding and value
quantization, and $6mD$ for one reconstruction including the coordinate
rotations. Center lookup, comparisons, trigonometric functions, integer
packing and memory traffic have separate costs in elapsed time. The
encoder needs temporary unrotated keys, released with the dense prompt
after compression.

### Circular codes for feature directions

The [trellis implementation](wigra_trellis) keeps the same definition of
an active direction. It replaces independent scalar codes with overlapping
windows in a bitstream. It uses the ten-bit [CPTC](https://arxiv.org/abs/2611.22019)
map from [SealKV, Appendix F](https://arxiv.org/html/2612.02036v1#A6).
This application runs the code along token positions in each transformed
direction. The [SealKV control](wigra_trellis/seal.py) runs it along
channels within each token.

**A path with no stored endpoints.** Let $c_t$ be the unsigned $b$-bit
symbol at position $t$ in a circular row of length $n$, with the low
bit first. Let $s_t$ be the $10-b$ bits beginning at that position.
For a window of ten bits,

$$
w_t=2^b s_{t+1}+c_t,\qquad
s_t=w_t\bmod 2^{10-b},\qquad s_n=s_0.
$$

The window selects a reconstruction $g(w_t)$. Map it to the sum of
the top six bits of each of $231w_t\bmod1024$ and $312w_t\bmod1024$.
The resulting 127 bins, counted over all windows and symmetrized,
define probability cells for the normal distribution. Round twice the
conditional means to E2M5 and divide by two. There is a single table
for all six positive widths.

**A conditional oracle.** Fix one standardized row $x$ and one width.
Relax the equality of the endpoints. Starting with $F_0(s)=0$, compute

$$
F_{t+1}(u)=\min_{0\le a<2^b}
\left[F_t((2^b u+a)\bmod 2^{10-b})+(x_t-g(2^b u+a))^2\right].
$$

Backtrack from the cheapest final state. Keep the path from $s_m$ to
$s_{n-m}$ and solve the same problem from $s_{n-m}$ to $s_m$ on the
last $m$ positions followed by the first $m$. The bridge exists for
$2mb\ge10-b$ because $2m$ transitions can replace every state bit.
The result is the best circular path **with that middle fixed**.
Every circular solution was feasible in the first pass, hence

$$
\min_u F_n(u)\ \le\ \min_{s_n=s_0}\sum_t(x_t-g(w_t))^2
\ \le\ \sum_t(x_t-g(\widehat w_t))^2 .
$$

Equality of the endpoints of this interval certifies the optimum in
real arithmetic. The implementation uses FP32 sums and $m=16$.
The bound applies at the scale supplied to the search. For a fixed
decoded vector $v$ and original row $z$, the encoder can subsequently
fit the least-squares scale $z^\top v/(v^\top v)$, store it in FP16
and charge two bytes. The open-path cost from the earlier search
does not bound optimization over all possible scales.

**Allocation.** Estimate six marginal gains offline for each row
length, averaging squared errors over 512 Gaussian rows normalized to
unit RMS. Include the fitted scale and its rounding. A missing row
has unit error. Require strictly decreasing positive gains before
using marginal sorting. The static control uses calibrated powers.
The energy control prices a current row by its squared norm times
the squared norm of its synthesis direction. The prior uses the
current row and a calibrated cost. The causal policy adjusts that
cost using the observed prefix queries as above. A direction can
enter or leave the representation when the first bit changes.
Sorting optimizes the separable forecast. Errors along a trellis
are correlated, so realized attention loss need not follow that forecast.

**Costs.** A row uses $\lceil nb/8\rceil$ payload bytes. At a fixed
window width, encoding and decoding are linear in row length. For
each group of $r$ rows at a common width, let $R=16\lceil r/16\rceil$,
$L=R(n+32)$ and $S=2^{10-b}$. The two passes use $127L$ squared-error
products and $1024L$ path additions. They use at most
$(1024-S)L+R(S-1)$ path comparisons. The survivor array for one
16-row batch occupies $2nbS$ bytes and is reused for the bridge.
At $n=1024$ it needs at most 1 MiB. This array, the two cost buffers,
temporary symbols and projection arrays are encoding workspace.
Only the packet persists.

For $f$ matrices of shape $n\times d$ and $Q$ observed query vectors
summed across sources, the encoding allowance counts

$$
fnd^2+Q(4nd+d^2+24n+16d+128)+24fnd+127\sum L
$$

products or divisions. The first term is the frame change. The query
term covers four attention products, the key sensitivity projection
and vector operations. The remaining terms cover row processing and
path costs. For $d>n$, add $fd(d-n)$ for the wider frame.
Reconstruction adds at most
$fnd^2+4fnd$ products before the shared attention computation.
The path counts are separate from the product allowance. Neither
quantity measures machine instructions or elapsed time.

Alternatively, contract queries and probabilities with the decoded
coefficient array before materializing keys and values. With $H$ the
signed rotation of a column of token coefficients, $Z$ the decoded rotated coefficients, $A$ the
synthesis map and $c$ the center, this uses

$$
q(H^\top Z^\top A+\mathbf1c^\top)^\top
=(q A^\top Z)H+(qc)\mathbf1^\top,
\qquad
p(H^\top Z^\top A+\mathbf1c^\top)=(pH^\top Z^\top)A+(p\mathbf1)c^\top.
$$

Each consumer spends $d^2+nd$ matrix products per query per field,
plus vector operations, decoding, rotation, protected positions and
the exact suffix. No reconstructed BF16 cache intervenes. This changes
rounding and may repeat decoding when several layers share a source.

**Per-token control.** For an already complete prefix, keep configurable
leading and recent positions exact. Rotate each remaining row with
balanced signs, code each block mean at four bits with a BF16 scale
and subtract the decoded mean. Scale the residual by its population
standard deviation with a floor of $10^{-12}$, round the normalized
input to FP16 at codebook amplitude two and store the corresponding
BF16 scale. A block can end at the prefix boundary. This CPU adaptation
uses densely packed mean records, the bridge search and ordinary
BF16 attention after inverse rotation. It does not reproduce the
streaming ring, the GPU kernels or their reported throughput.

### Certifying the allocation at fitted scales

The [offline oracle](wigra_trellis/oracle.py) separates a poor choice of
codes from a poor forecast of their downstream effects. Condition on the
completed prefix, transforms, prices and the encoder's FP16 scale $s_{ib}$
for every candidate width $b$ of row $i$. A zero width means omission.
For rotated FP32 rows $x_i$ and nonnegative prices $\lambda_i$, let

$$
J^*=\min_{b_i,w_i}\sum_i \lambda_i
\|x_i-s_{i b_i}g(w_i)\|^2.
$$

Each $w_i$ must be a circular code of width $b_i$. Charge one plane
per bit per direction. Reserve tags, means, leading positions and scale
slots before counting planes. Keep the per-field minima, the global
capacity and the online encoding product allowance. The objective is
evaluated before synthesis, restoration of exact positions and BF16
rounding. It includes errors that may disappear when the sinks are
restored. Its optimum need not minimize attention error or token loss.

**Rounding the path bound outwards.** For a nonzero fitted scale $s$,
rerun the open search on $q=\mathrm{fl}_{32}(x/s)$. Let $\widehat F$
be its returned cost and $F$ the exact open optimum for $q$. Use IEEE
round-to-nearest with gradual underflow, separate multiplication and
addition, $u=2^{-24}$ and $\eta=2^{-149}$. Then

$$
F\ \ge\ L=\max\{0,(1-(n+3)u)\widehat F-2n\eta\}.
$$

Indeed, follow an exact minimizer through the floating recurrence.
The stored minimum at each state is at most the cost obtained by
following this path, since rounded addition is monotone. Each rounded
subtraction enters the square twice. A subnormal difference of two
FP32 numbers is exact. Allow one more relative error for the product,
at most $n$ for the additions and one absolute $\eta$ for each product
and sum. Thus $\widehat F\le (1+u)^{n+3}(F+2n\eta)$.
Use $(1+u)^{-(n+3)}\ge1-(n+3)u$. The reverse triangle inequality
gives a lower bound for every legal circular path at that scale,

$$
\|x-sg(w)\|^2\ge
\big[\max(0, |s|\sqrt L-\|x-sq\|)\big]^2 .
$$

A zero scale gives exactly $\|x\|^2$. The encoder's actual circular
path gives an upper bound. In FP64 a product of one FP16 scale and
one FP32 coordinate is exact. For the squared norm of a difference,
bound the two copies of the rounding error in the subtraction, the
square and up to $n$ additions by enclosing the computed sum in
relative margins $2(n+5)2^{-53}$. This dominates both reciprocal
rounding factors for $n\le8192$. The inputs and prices accepted by
the oracle keep nonzero terms within the normal FP64 range. The
implementation rounds endpoints outwards after multiplication by
prices, square roots, interval operations and each allocation step.

**Joint search.** For either table of priced endpoints $E_i(b)$, use
the exact-count recurrence within each field,

$$
D_i(k)=\min_{0\le b\le\min(6,k)}
\{D_{i-1}(k-b)+E_i(b)\},\quad
D_0(0)=0,\quad D_0(k>0)=+\infty .
$$

Drop counts below the field minimum and combine the remaining tables
by the same min-plus recurrence over surplus planes. Take the minimum
over all totals up to the cap. This allows nonmonotone width errors.
The lower search permits all padding layouts. Backtrack the upper
search to obtain widths for the actual encoder. If their padded work
would exceed the product cap, use the deployed widths for the upper
bound. They are feasible by construction. The witness gives an
existence bound on a packet at those widths. Computing it offline can
be much more expensive than the deployed policy.

For $R$ rows, $f$ fields and capacity $K$, the allocation takes at most
$O(7RK+fK^2)$ work and $O(RK+fK)$ space with backtracking, in addition
to the row searches. Truncating each field to its minimum plus shared
surplus reduces the tables. The bound is causal at the block boundary.
It is conditional on the scale table and does not cover a different
choice of scales or the cost of forecasting future queries.

### Calibrating a directional KL forecast

The [calibration](bench/curvature.py) runs the frozen text tower on
12 WikiText-2 training passages. Each has a 1,024-token prefix and
a 64-token continuation. The fit uses predictions alone. It requires
neither a target token nor a gradient at deployment.

Let $z$ be a vector of logits, $p=\operatorname{softmax}(z)$, and
$J_i$ its Jacobian with respect to the feature vector at prefix
position $i$ in a given source. At the unperturbed logits, the KL
divergence from that prediction to the perturbed prediction has zero
gradient and Hessian

$$
H=\operatorname{diag}(p)-pp^\top .
$$

For a direction $v$ in that source and independent, zero-mean noise
of variance $\sigma^2$ along $v$ at every non-sink position, the
expected second-order loss is

$$
\frac{\sigma^2}{2}v^\top Fv,\qquad
F=\sum_i J_i^\top H J_i .
$$

Sum this expression over predicted positions. For simultaneous
correlated noise, cross terms need not vanish. When multiple heads or
layers consume the same source, their Jacobian contributions add
before the quadratic form. Differentiating through the full suffix
retains those terms.

**Matrix estimate.** Draw independent standard normal vectors $\xi$
at each predicted position. Let $u=\operatorname{diag}(\sqrt p)\xi$
and $a=u-p(\mathbf{1}^\top u)$. Then
$\mathbb E[aa^\top]=H$. The gradient of the sum of the logits dotted
with the fixed vectors $a$ gives one vector $g_i$ for each cached
prefix position. Thus $\sum_i g_i g_i^\top$ is an unbiased estimator
of the summed $F$ in exact arithmetic. Average four draws per
continuation and add across passages, excluding the four exact sink
positions. This estimates a local derivative of a frozen network
using the checkpoint's arithmetic. Quantization can be large, biased
and correlated across positions.

**Prices.** Write $N(M)$ for normalization by the mean diagonal.
For a key field let $P$ be the sum of query outer products in the
last 64 positions, including every consumer. For values use the
[output projection metric](bench/transform.py). Let $\rho$ be the
[calibrated response](bench/response.py) for the field. For synthesis
row $v_j^\top$ use the price

$$
b_j=\sqrt{\rho\,\operatorname{tr}(\widehat F)/d}\,
v_j^\top\left[0.65(0.9N(P)+0.1I)+0.35N(\widehat F)\right]v_j.
$$

The interpolation weights are design choices. They shrink a noisy
directional estimate toward the original calibration. The code
floors the two projected terms at $10^{-9}$ before combining them.
The prior also supplies a scale $R_j$ for comparing live prefix
probes with their training magnitude. For keys multiply the field's
original impact by $\max(0.01,v_j^\top N(P)v_j)$. For values use the
original impact. A fixed precision profile uses the training energy
in each analysis direction. A prefix-dependent profile can replace
that energy with the magnitude of the actual write.

For the C4 cache comparison, `--empirical` selects

$$
b_j^{\rm emp}=\rho^{0.35}
(\operatorname{tr}(\widehat F)/d)^{0.65}
\,v_j^\top\frac{N(P)+N(\widehat F)}{2}\,v_j .
$$

The two projected terms use the same floors. This variant removes
the identity component, increases the coefficient on the empirical
metric and gives its scale more weight in the geometric mean. It
keeps the same training observations, synthesis rows and $R_j$.
Both formulas are positive when the field response and the estimated
trace are positive. They are heuristics for anisotropic noise.

### Trading precision between tokens and directions

The [balanced encoder](wigra_trellis/balance.py) reserves one FP16
gain $g_t$ per source, field and token. A field is either a key or a
value matrix. Multiply the coefficient at position $t$ by $g_t$ before
rotating and encoding its row. Divide by the stored gain after inverse
rotation. The two operations cancel before quantization. The same
change of coordinates works for a direct attention read by scaling
each key score before adding the centering term, or dividing the
attention probabilities by the gains before contracting with values.

**Information at commitment.** Let $j$ index the synthesis rows
$v_j^\top$ and $t$ a prefix position outside the exact sink set.
For a causal prefix query $q$ write $p_t$ for its attention on $t$,
$V_t$ for the corresponding value and $y$ for its weighted mean.
For a unit perturbation along $v_j$, the squared norms of the
attention derivatives with respect to the key and value are

$$
p_t^2 (q^\top v_j)^2\lVert V_t-y\rVert^2,\qquad
p_t^2\lVert v_j\rVert^2 .
$$

For the key field sum the first expression over all consumers and the
last $u$ prefix queries per consumer. For the value field sum $p_t^2$
alone, since the training price already incorporates a directional
output metric. Call the resulting map $L_{jt}$. With training price
$b_j$, reference $R_j$, mixture $m$ and $l$ non-sink positions, set

$$
W_{jt}=b_j\left(\frac{1-m}{l}+m\frac{64}{u}\frac{L_{jt}}{R_j}\right).
$$

Set both coefficient and weight to zero at sinks. Summing a row of
$W$ gives the unbalanced causal price before rounding. The pooled
control replaces the entries on non-sink positions by their mean.
It keeps the directional price while removing information about
which tokens a past query used. The prior control sets $m=0$.

**Surrogate.** Let $A_{jt}$ be the squared unscaled coefficient and
$D_b$ the remaining distortion after $b$ bit planes, starting from
$D_0=1$ and subtracting the calibrated marginal gains. Consider the
following objective, summed across all fields, with $s_t=g_t^2$ and
$1/16\le s_t\le16$.

$$
F(s,\ell)=\sum_j D_{\ell_j}
 \left(\sum_t A_{jt}s_t\right)
 \left(\sum_t W_{jt}/s_t\right).
$$

Under a white error model in rotated coordinates, a row's expected
squared noise is proportional to its scaled energy. Unscaling gives
the second factor. The model ignores correlations and uses the same
proxy at zero bits, where an omitted row in fact has a deterministic
error. It also omits the common factor $1/n$ for a prefix of length
$n$. For fixed gains, selecting the leading upgrades in each reserved
field and then the largest remaining upgrades globally minimizes
$F$ exactly. Rank is the number of rows with positive width.

**Gain update.** For fixed widths, write

$$
B_{tu}=\sum_j D_{\ell_j}A_{jt} W_{ju}s_t/s_u,\qquad
a_t=\sum_u B_{tu},\quad b'_t=\sum_u B_{ut}.
$$

There is no need to construct $B$. Its row and column sums take
four matrix-vector products per field, including the two already used
in pricing. Change $s_t$ to $s_t e^{x_t}$. The resulting objective
is convex in $x$ and satisfies

$$
\sum_{t,u} B_{tu} e^{x_t-x_u}
\le\frac12\sum_t (a_t e^{2x_t}+b'_t e^{-2x_t}).
$$

The inequality follows from the arithmetic and geometric means and
is tight at zero. Minimizing the separable upper bound multiplies
$g_t$ by $(b'_t/a_t)^{1/8}$, clipped to the allowed gain interval.
For numerical stability floor both sums at $10^{-35}$. Round the
gains to FP16, optimize the widths again, and accept only a strict
decrease in the recomputed objective. Thus the stored plans have
nonincreasing surrogate loss, including when the floor is active.
There is no claim of joint optimality or monotone improvement in
measured KL.

**Causal lower bound.** By Cauchy-Schwarz, the product of the two
row sums in $F$ is at least
$(\sum_t\sqrt{A_{jt}W_{jt}})^2$. Calling the same width allocator on
these lower prices gives a lower bound on the optimum with any
feasible gains, including the real-valued optimum. It relaxes the
requirement that many rows share a gain. The returned feasible plan
gives an upper bound. Both estimates use the prefix only. They bound
the stated surrogate in exact arithmetic. The earlier path analysis
addresses a different question about actual trellis reconstruction
with fixed scales.

**Cost.** Each field loses $2n$ bytes of available code space, the
equivalent of 16 bit planes when the payload is divisible. With $d$
directions, $f$ fields, $Q$ observed queries across all consumers
and at most $k$ gain steps, add the following product allowance to
the [trellis charge](wigra_trellis/attention.py).

$$
Q(nd+8d+8n)+f\left[(18+8k)dn+16n(1+k)+(24+16k)d\right].
$$

The query term covers forming the position map instead of just its
row sums. The field term covers scaling, position prices, four
matrix-vector products per alternating step, recomputed costs and
six marginal gains per row. Each width allocation uses stable sorting
of $6fd$ upgrades. For the fixed iteration cap $k\le4$ the extra
work is $O(Qnd+kfdn+(k+1)fd\log(fd))$ and the extra temporary matrices
are $O(fdn)$. Reconstruction adds $fdn$ divisions. Expensive path
search runs once, after the last accepted plan.

### Common work limits for the Bolt comparison

Fix $f=6$ fields, $d=512$ coordinates per field, $n\in\{1024,2048\}$
tokens and $Q=56w$ query vectors for a live observation window of
length $w$. Charge the global sources once each. Later consumers of
the third source share its reconstructed keys and values in a forward
call. The [comparison](bench/bolt_retention.py) reconstructs all
methods and uses the same BF16 attention operator on each result.

**Rank control.** For the balanced representation the capacity in
planes is

$$
B=\left\lfloor
  \frac{1200n-f(13d+2n)}{n/8}
\right\rfloor.
$$

The 13 bytes per coordinate account for four exact BF16 positions,
one width tag, one FP16 center and a reserved FP16 scale. A zero-width
row uses no scale, saving two bytes without increasing $B$. The two
capacities are 9,192 and 9,348. Omitting gains raises each by 96.
In the locked control, compute the widths from training energy times
the fitted metric at that same reduced $B$. Keep them fixed while
optimizing the gains on the actual prefix. In the gain argument
above, a decrease with the old widths suffices for acceptance, so
monotonicity still holds. Add $8fd$ products for forming and pricing
the training terms. Locking fixes active rank as well as widths.
The output factors, norms and gains still depend on the prompt.

**Other codecs.** Use the preceding product and path formulas for
the trellis, balanced, block and pair codecs. For the grouped INT2
controls allow $8fnd$ products or divisions to encode and $4fnd$ to
reconstruct. This covers even the uncompressed positions at the
grouped rate. The group step uses one division per group and label
formation one per entry. Decoding needs one multiplication per entry.

For the scalar direction and rotated scalar controls use

$$
C_{\rm enc}=fnd^2+c fnd+Q[(4+r)nd+d^2+24n+16d+128],
\qquad C_{\rm read}=fnd^2+8fnd.
$$

The dense projection or rotation costs at most $fnd^2$ products.
The second term covers centering, normalization, score construction
and scaling. Use $(c,r)=(32,0)$ for ordinary encoding and $(96,1)$
for refinement. The latter permits two more proposals, each with
an unscaled and a rescaled reconstruction. The additional $Qnd$
covers the matrix of token sensitivities. No live observations are
charged for the prior-only and rotated scalar controls. Guarded
allocation uses 16 observed positions. Under $C_{\rm enc}\le16nd^2$
the largest feasible refined windows are 14 and 15 positions. One
more would cost 101.57% and 102.55% of the allowance, respectively.
The trellis methods use eight observed positions when live. The
ordinary projections and the gain updates use the prices above.

**Path work.** Each active row belongs to one of at most $6f$ groups
by field and positive width. Padding a group to 16 lanes adds at most
15 rows. The number of transitions in the two trellis passes is
bounded by

$$
1024(n+32)(fd+15\cdot6f)\le15nd^2.
$$

For SealKV the row length is $d$, there is one width per field, and
rounding the row count up to 16 gives at most $n$. The corresponding
bound is $1024(d+32)fn\le15nd^2$. Path comparisons are bounded by the
same quantities. These are limits on path search, excluding unrelated
integer comparisons such as sorting, code lookup or clipping.

The product allowances exclude common dense prefill and suffix
attention, fixed query capture during prefill, non-product elementary
functions, packing and memory traffic. The timed implementation pays
for these operations. Constants for the calibrated matrix operations
are specific to this checkpoint and these prefix lengths. The bounds
alone imply neither lower total resource use nor faster inference.

### Testing a prefix price on later attention reads

The [offline audit](bench/forecast_audit.py) collects five choices for
each of six fields. They come from the balanced, locked, prior-only,
pooled and unit-gain encoders. All five use the same synthesis frame
and reserve the same number of bytes for tags, gains and row scales.
Let $b_{s,j,a}$ be the number of planes in choice $a$ for field $j$
of source $s$, with $j=0$ for keys and $j=1$ for values. Every choice
satisfies the field floor. Combining choices is feasible under the
reserved layout when the total is at most $B$. Freed scale bytes are
not traded for planes.

Price each choice under the candidate's live prefix metric $W$, even
for a choice made with different information. Record three losses.

1. The forecast $F$ above evaluated at the stored gains and widths.
   Its continuous relaxation gives the prefix-only lower bound.
2. The realized coefficient distortion $\sum_{j,t} W_{jt}
   (\widehat z_{jt}-z_{jt})^2$, measured after coding, inverse rotation
   and unscaling. This uses the actual coefficients before synthesis,
   without access to a suffix. These two objectives have different
   scales. The forecast models the redistribution of a row's energy.
3. The error on later attention reads. Capture every query after
   positional rotation in the dense suffix, every dense suffix key
   and value, and the causal mask. For query $q$ at suffix position
   $t$ let

$$
Y_{q,t}(K,V)=
\operatorname{softmax}\!\left(
 q[K;K^{+}_{\le t}]^\top\right)
 [V;V^{+}_{\le t}] .
$$

Here the superscript $+$ denotes the corresponding suffix branch.
Use the original BF16 arrays or the reconstructed BF16 arrays, promoted
to FP32 for this intervention. Sum the squared distances between
$Y_{q,t}(\widehat K,\widehat V)$ and $Y_{q,t}(K,V)$ over all positions,
branches and consumers of that source. Sum in FP64. Divide the total
over sources by the corresponding dense squared norm for each document.
These counterfactuals keep the dense queries and suffix tensors fixed.
They measure sensitivity of the attention operation before the output
projection. They omit feedback through later layers.

**Finite library.** For each objective let $c_s(a,b)$ denote the
source loss with key choice $a$ and value choice $b$. The first two
objectives add across the two fields. The third includes their joint
effect on the read. With sources in layer order compute

$$
V_s(r)=\min_{a,b}
\{V_{s-1}(r-b_{s,0,a}-b_{s,1,b})+c_s(a,b)\}.
$$

The empty prefix of sources costs zero at zero planes and infinity
elsewhere. Discard out-of-range states, then minimize over $0\le r\le B$.
Any optimal plan ends with some pair $(a,b)$ and an optimal predecessor
at the remaining cost. This proves exactness by induction. Ties use
lexicographic order of the complete sequence of names. With $S$ sources
and $m$ choices, the dynamic program takes $O(SBm^2)$ scalar relaxations
and $O(SB)$ labels with backpointers. The implementation carries the
short paths in each label, with $S=3$ and $m=5$.

Every intact method is available. Accordingly the hindsight read
minimum lower-bounds each library member's error under this intervention.
It is not a lower bound on all possible codecs. The first two selections
use only the prefix, but require encoding all five alternatives. The
third requires future queries as well. None is an eligible deployment
method. All five caches are fixed before comparing them with future
reads. The ranking against downstream KL and recall remains empirical.

### Future values shared across attention readers

How large could the read error be if we knew the queries and keys
but could only bound the norms of appended values? The partition
mass of the prefix matters even if compression preserves its
normalized output. See He and Yu's [append-observational distortion](https://arxiv.org/html/2612.27765v1#S2),
equations 6–7, for a worst-case read with a choice of suffix mass.
Here we fix the mass and mask for each reader and require **one value
per appended token** across all readers. This constraint can halve the
worst-case sum of squared errors.

For one source, take $R$ reads across positions and consumers on a
single branch. Condition on common queries, appended keys and masks.
Write $y_r,\hat y_r$ for prefix-only outputs and $\alpha_r,\hat\alpha_r$
for prefix probabilities after appending. A hat means the prefix was
decoded from the packet. Write $P_{ri}$ for the conditional attention
probability within the suffix, zero on masked positions. It is the
same for both prefixes. The unknown value at position $i$ is $M_i V_i$,
where $M_i\ge 0$ is fixed and $\|V_i\|\le1$. With $m$ appended tokens
and width $d$, the worst total squared change before projection is

$$
\begin{aligned}
 A_r &= \hat\alpha_r\hat y_r-\alpha_r y_r, &
 B_{ri} &= (\alpha_r-\hat\alpha_r)P_{ri}M_i, \\
 F &= \max_{V\in\mathbb R^{m\times d},\ \|V_i\|\le 1}
       \|A+BV\|_F^2 .
\end{aligned}
$$

This follows by subtracting the two attention mixtures. All nonzero
entries of each row of $B$ have the same sign. We can take every
$V_i$ to be unit length by maximizing a convex function on one ball
at a time. Define

$$
 C=\|A\|_F^2,\quad H=B^\top B,\quad G=B^\top A,\quad
 S=\mathbf1^\top H\mathbf1,\quad T=\sum_i\|G_i\|.
$$

#### The price of ignoring sharing

Let $I$ sum the separate worst cases for each read. Grouping the
linear term by token gives a cheaper alternative to a joint search,

$$
 F \le U=C+S+2T
 \le I=\sum_r\left(\|A_r\|+\sum_i|B_{ri}|\right)^2 \le 2F.
$$

Indeed $H$ is entrywise nonnegative, so
$\langle V,HV\rangle\le S$ and $\langle G,V\rangle\le T$.
Expanding $I$ and applying the triangle inequality to $G_i$ gives
$U\le I$. Taking all $V_i$ equal gives
$F\ge C+S+2\|\sum_i G_i\|$. This is exact for $m=1$, and
$I\le2(C+S)$ proves the last inequality.

**Sharp bounds for the grouped price.** In every dimension
$U\le 3F/2$. If $d\ge m$, then $U\le4F/3$.
To see the first claim, take unit rows $Y_i$ along $G_i$, arbitrary
at zero. Write $P_*=\|BY\|_F^2$. We have
$F\ge C+2T+P_*$ and $T^2\le CP_*$ by Cauchy–Schwarz.
Adding this lower bound once to $C+S$ twice gives
$3F\ge 2U+C-2T+P_*\ge2U$.

For the stronger claim we need a way to realize an extra coordinate
without increasing $d$. Suppose $W$ has rows in the unit ball and
$s_i=\sqrt{1-\|W_i\|^2}$. Define

$$
 f(W)=C+2\langle W,G\rangle+\langle W,HW\rangle+s^\top Hs .
$$

For $d\ge m$, factor $[W,s]=LQ^\top$ by thin QR of its transpose,
with $Q^\top Q=I_m$. Given the thin SVD $L^\top G=D\Sigma E^\top$,
take $V=LDE^\top$. This preserves the row Gram matrix, including
its unit diagonal. Also $\langle V,G\rangle=\mathrm{tr}(\Sigma)
\ge\langle W,G\rangle$ since the first $d$ columns of $Q^\top$
form a contraction. Thus $f(W)$ is achievable or improvable. The
unit-row choices with $s=0$ already include an optimizer, proving
$F=\max_W f(W)$.

In particular $f(tY)=C+S+2tT-(S-P_*)t^2$ for $0\le t\le1$.
At $t=1/2$ this is $3U/4+\|A-BY\|_F^2/4$. The
[implementation](bench/shared_suffix.py) maximizes the quadratic
on the interval and can stop here with a feasible witness.

#### Examples attaining the constants

Take two terminal reads $q_\pm=(1,\pm1)$ with unit suffix radii.
Use one prefix key $(\log Z,0)$ and replace its second coordinate
by $\log((1/2+\delta)/(1/2-\delta))$, where $0<\delta\le1/4$ and
$Z$ is the common suffix partition sum. The prefix probabilities
change from $1/2$ to $1/2\pm\delta$. Set the decoded prefix value
to zero. Let $e$ be any unit value direction.

* With one zero suffix key and original prefix value $2\delta e$,
  the two offsets are equal and the two coefficients opposite.
  Then $I=8\delta^2$ and $F=U=4\delta^2$.
* With two suffix keys $(0,\pm a)$ choose $a$ so that
  $\operatorname{sigmoid}(2a)=(1+1/\sqrt3)/2$. Set the original
  prefix value to $2\delta e/\sqrt3$. Now $C=2\delta^2/3$,
  $H_{11}=H_{22}=C$, $H_{12}=C/2$, and
  $G_1=-G_2=-Ce/2$. Thus $U=6C$. For unit rows and
  $t=\|V_1-V_2\|/2$, the loss divided by $C$ is at most
  $4+2t-2t^2$, with equality when $V_2-V_1=2te$.
  In width at least two, $t=1/2$ gives $F=9C/2$. In width one,
  $t$ can only be zero or one and $F=4C$.

The second example also shows the cost of **selecting** by $U$.
Offer a second packet at equal charge that leaves the key unchanged
and subtracts $(2\sqrt2\delta-\epsilon)e$ from the original value.
Its exact risk and grouped price both approach $4\delta^2=6C$
from below as $\epsilon$ decreases to zero. Minimizing $U$ selects
this packet for small positive $\epsilon$. Its loss approaches
$4/3$ or $3/2$ times the better packet's loss.

#### Refinement and a computable gap

For $d\ge m$ we can tighten both sides monotonically by keeping the
best bounds seen. For positive $z$ and
$\lambda_i\ge(Hz)_i/z_i$, let $K=\operatorname{diag}(\lambda)-H$.
At equality,

$$
 x^\top Kx=\sum_{i<j}H_{ij}z_i z_j(x_i/z_i-x_j/z_j)^2\ge 0 .
$$

Increasing any diagonal preserves this property. Substituting
$H=\operatorname{diag}(\lambda)-K$ in $f$ gives

$$
 f(W)=C+\sum_i\lambda_i+2\langle W,G\rangle-\langle W,KW\rangle
       -s^\top Ks.
$$

Dropping the last term produces a concave upper bound. Its infimum
over positive $z$ with the equality choice recovers $f$ by taking
$z=s+\epsilon\mathbf1$ and letting $\epsilon$ decrease to zero
in the edge sum. Hence $f$ is concave. The tangent of this upper
bound at any $W$, maximized row by row on the balls, gives

$$
 F\le C+\sum_i\lambda_i+\langle W,KW\rangle
       +2\sum_i\|G_i-(KW)_i\|.
$$

To make the updates well defined, maximize $f(W)+2\mu\sum_i s_i$
for $\mu>0$. This objective is strictly concave. In cyclic order set
$(W_i,s_i)$ to the unit vector along

$$
 \left(G_i+\sum_{j\ne i}H_{ij}W_j,\quad
       \mu+\sum_{j\ne i}H_{ij}s_j\right).
$$

The diagonal contributes a constant. Each update is the unique
coordinate maximum and has $s_i$ bounded away from zero because the
first component is bounded and the last is at least $\mu$. The
objective increases to a finite limit. Continuity of a sweep and
strict increase for any changed row make every limit point a fixed
point. It is interior and stationary, so strict concavity yields
convergence to the unique maximum. At this point
$\lambda_i=((Hs)_i+\mu)/s_i$ gives $KW=G$, $Ks=\mu\mathbf1$.
The displayed upper bound then exceeds $f(W)$ by at most $\mu m$.
The solver uses $\mu=\mathrm{rtol}\,U/(4m)$ for positive $U$.
A finite sweep limit need not reach that tolerance. Use the returned
gap. All bounds are in real arithmetic. The code uses binary64
without directed rounding.

After forming $A,B$, $k$ sweeps and one final witness cost
$O(Rmd+Rm^2+(k+1)m^2d)$ arithmetic for $d\ge m$.
The refinement needs $O(m^2+md)$ space beyond the coefficients
and read arrays. The grouped price alone needs $O(Rmd)$ work.

#### From a source price to a plan

For fixed queries and keys, suppose each source has its own unknown
values and the losses add before projection. A deterministic plan's
worst loss is then the sum of the source maxima. Run the preceding
plane-count dynamic program twice, minimizing the lower endpoints
and the upper endpoints separately. If the minima are $l,u$,
the plan selected by upper endpoints has worst loss in $[l,u]$
and the optimal worst loss is also in this interval. Evaluating
the upper endpoints on an optimal plan proves $u\le4F_{\rm opt}/3$
if every $d\ge m$, and $u\le3F_{\rm opt}/2$ in general.
The program compares exact sums of the supplied binary64 endpoints.

A replay scenario built from the prefix can be priced at write time.
Using realized future queries or keys instead gives a hindsight bound.
Neither case models feedback into subsequent queries, restrictions
coupling generated keys to values, or errors after the output projection.
Generating and pricing the menu costs extra work. This calculation
is an offline comparison and is outside the timed codec budgets.

### A hidden read and the limits of separate prices

A poor read after an apparently economical write can have two distinct
causes. The next request may be unknown. Even with that request revealed,
pricing keys and values separately may fail to describe how they interact.
The [finite oracle](bench/price_oracle.py) distinguishes these cases.

Fix one prefix and a finite set $A$ of feasible plans for it. Each plan
chooses a key field and a value field at each source. Every choice has
a nonnegative integer plane count. Keep only plans within the common
cap. A possible later read $u$ has nonnegative loss

$$
L_u(a)=\sum_s c_{us}(a_{sK},a_{sV}).
$$

A source can include several attention consumers, so a field pair is
selected only once for all of them. The two labels in a pair can interact
arbitrarily. Let $U$ be the number of possible reads and
$R_{ua}=L_u(a)-\min_b L_u(b)$. All statements below condition on this
prefix, loss table and library. The oracles may know all possible reads
but must commit before learning which one will be scored.

#### Hiding the request

A single plan incurs at least $G=\min_a\max_u R_{ua}$ worst-case regret.
Randomizing can help if the request is fixed before the draw. The value
of that game is

$$
G_{\rm mix}
 = \min_{p\in\Delta(A)}\max_u (R p)_u
 = \max_{q\in\Delta(U)}\min_a (q^\top R)_a.
$$

This is finite minimax, or LP duality for the first expression with one
upper bound per read. Any distribution over reads gives a lower bound.
Any distribution over plans gives an upper bound. If nature sees the
actual draw first, the best random policy has value $G$ since
$\mathbb E_p\max_u R_{ua}\ge G$. Future-aware choices have regret zero.
The gap concerns this restricted library. In particular, $G$ need not
lower-bound a different codec.

#### Stability to opportunity costs

An allocation rule often compares prospective losses after adding other
costs, such as a penalty for moving a slot. Give a common price $P(a)$ to
every plan before the read is known. After adding the same surcharge
$h(a)$ to both criteria, select $b\in\arg\min_a(P(a)+h(a))$.
Write $\operatorname{osc}(z)=\max_a z_a-\min_a z_a$. Then

$$
\sup_{u,h}
  \left[L_u(b)+h(b)-\min_a(L_u(a)+h(a))\right]
  = \max_u\operatorname{osc}(L_u-P).
$$

For the upper bound subtract the two objectives and use the optimality
of $b$ for the predicted one. For the reverse direction choose a read
and plan attaining the largest residual range and its maximum.
Use $h=-P$ plus $\epsilon$ times the Hamming distance to that plan.
It is the unique minimizer. As $\epsilon$ decreases to zero, the regret
approaches the residual range. A constant shift can make the surcharges
nonnegative. When $P$ is additive over fields this argument uses only
additive surcharges, which can also be shifted field by field.

This equality is a worst-case sensitivity statement. The surcharge
need not occur in the deployed decoder. With a particular price one can
also bound the regret of an approximate optimizer by the residual range
plus its suboptimality in the priced objective.

#### An arbitrary price for each whole plan

Let $J$ be the minimum of this worst-case range over all common $P$.
To achieve width $t$ we need offsets $b_u$ with
$b_u\le L_u(a)-P(a)\le b_u+t$. The intervals for each $P(a)$
intersect exactly when, for every pair of reads,

$$
b_u\ge b_v+d_{vu}-t,\qquad d_{vu}=\max_a(L_u(a)-L_v(a)).
$$

Summing around cycles proves that $t$ must be at least the maximum
directed cycle mean of $d$. Conversely, at that mean every cycle of
weights $d_{vu}-t$ has nonpositive sum. Longest walk distances from
one vertex are finite and satisfy all inequalities. Choosing any
price in each intersection completes the construction. Thus the
maximum cycle mean is exactly $J$. It suffices to check closed walks
of lengths 1 through $U$, because every longer walk decomposes into
cycles of no greater maximum mean.

Subtracting arbitrary row offsets from $L$ leaves cycle weights
unchanged in sum. The implementation uses $R$. Two reads give
$J=\operatorname{osc}(L_1-L_2)/2$. Pairs can miss the obstruction.
For the three rows $(0,0,0),(0,0,1),(0,1,1)$ all pair bounds are
$1/2$, while the three-edge cycle has mean $2/3$.

#### A price for each individual field

Let $X_a$ contain the indicators for the chosen labels, omitting
a cheapest reference label in each field. This fixes an irrelevant
constant. With $P(a)=X_a x$ a single common vector of prices gives

$$
D=\min_x \max_u\operatorname{osc}(L_u-Xx).
$$

The optimum has an exact dual. Let $p,q$ be probability measures on
read and plan pairs with the same read marginal and the same marginal
for each field label **averaged over reads**. Then

$$
D=\max_{p,q}\big(\mathbb E_p L-\mathbb E_q L\big).
$$

Indeed impose $L_u(a)-X_a x-b_u\le t$ and
$X_a x+b_u-L_u(a)\le0$ for every pair. Multiply the upper inequalities
by $p_{ua}$ and the lower ones by $q_{ua}$. The offsets and field prices
cancel under exactly the stated marginal constraints, and the coefficient
of $t$ is one. Conversely these constraints are the full dual of the LP
minimizing $t$ over free $x,b,t$. It is feasible and bounded, so the
values coincide. For a single read, two distributions on plans can
have identical individual labels in distribution yet different loss
because the key and value labels co-occur differently.

In particular consider four feasible plans agreeing outside one
source. Write $c_{ij}$ for their losses with two key and two value
choices. The uniform distributions on opposite diagonals give

$$
D\ge |c_{00}+c_{11}-c_{01}-c_{10}|/2.
$$

If these are the only four plans and the only read, equality holds.
Subtract one fourth of the signed mixed difference on one diagonal
and add it on the other. The resulting table has zero mixed difference
and hence is additive. The residual has precisely the claimed range.

The values satisfy $0\le G_{\rm mix}\le G\le J\le D$.
The middle inequality follows by setting $h=0$ and taking a minimizer
of the common price. Allowing a different additive vector for every
revealed read gives another lower bound on $D$, namely the maximum of
the single-read optima. No sum of the two lower bounds is implied.
For a single read with unit off-diagonal loss and zero diagonal loss,
$G=J=0$ but $D=1$. With two opposite preferences for a binary key
and no value effect, each single-read optimum is zero while
$G_{\rm mix}=1/2$ and $G=J=D=1$.

#### Numerical certificates

The program lists feasible plans in lexicographic order. If each of
$S$ sources has $m$ labels per field, enumeration visits $m^{2S}$
plans. For $N$ feasible plans, the unrestricted oracle uses
$O(U^2N+U^4)$ work with direct closed-walk recurrence. The additive LP
has $2S(m-1)+U+1$ variables. Start with the cheapest plan, each single
label change and the extreme losses. Add each read's extreme residuals
after a solve. In exact arithmetic each iteration either attains the
full optimum or adds a constraint. All these calculations are offline.

The solver proposes prices and dual multipliers. The verifier treats
the supplied binary64 costs as exact rational numbers. It accumulates
the source sums at a common power-of-two denominator. Prices are rounded
in units of the largest within-read range divided by $2^{42}$. Their
maximum residual range on the **entire** library gives an upper bound.
For the lower bound, round the signed multipliers on the same integer
grid. Cancel each read's mass imbalance at its reference plan. Cancel
each remaining feature imbalance with a transfer between the reference
and its single-label change in one read. Such changes are feasible for
every reachable label, since the other fields are cheapest. Normalize
the positive and negative parts by their common total. Zero mass gives
the trivial lower bound. The two mixture distributions for $G_{\rm mix}$
are normalized and checked separately.

The checker accepts an interval only if the exact gap is at most
$5\cdot10^{-8}$ times the largest within-read range. Constant losses
within every read yield zero throughout. This certifies the optimization
of the supplied measurements. It cannot remove error in the model's
floating-point attention or establish representativeness of the sample.

#### Can one common scale repair a forecast?

For a given additive price $Q$ define

$$
D_Q=\min_{\alpha\ge0}\max_{u,a,b}
 \{L_u(a)-L_u(b)+\alpha[Q(b)-Q(a)]\}.
$$

Write $S=\max_u\operatorname{osc}(L_u)$. Then $D\le D_Q\le S$,
where the second inequality uses $\alpha=0$. The scale is fitted
in hindsight for each prefix so even this restricted optimum can
be optimistic about calibration on new documents. It measures the
ability to price alternatives under the same surcharges as above.
Multiplying by a positive scale preserves the ordering of plans
when there are no surcharges.

There is an exact one-dimensional solver. At any scale, find a
supporting line by taking extreme residuals in each row and choosing
the widest row. If the support at zero has nonnegative slope, zero
minimizes the envelope. Otherwise keep the decreasing line as the
left support and the constant zero line as the right support.
Their intersection has nonnegative abscissa. At that abscissa the
larger of the two lines attains its minimum over the half-line,
a lower bound on $D_Q$. If the envelope meets this bound, return
the scale and the value. Otherwise keep the new support in place
of the left line for negative slope or the right line for nonnegative
slope.

To see why this terminates, maintain an interval between the points
where the left and right supports were found. Initially the right
endpoint is infinite and zero is a valid lower bound. A new negative
slope puts the next intersection strictly to the right, since the
new support is above the right line at the current intersection.
If the right endpoint is finite, its line still dominates there.
A new nonnegative slope gives the reverse argument. Thus each failed
query discards its location from all *later* intersections except
possibly as an endpoint. On equality at such an endpoint the algorithm
stops. There are finitely many pairs of supports. Each query uses
$O(U|\mathcal A|)$ integer operations on the scaled loss table and
the unscaled prices. The implementation compares lines by cross
multiplication and returns a rational scale and value.

For a forecast table $q_s(k,v)$ at source $s$ the audit uses
$q_s(k,b)$ for each key and $q_s(b,v)$ for each value, with $b$
the candidate label. For additive costs this adds just a constant
$q_s(b,b)$ to the price of every plan at this source. Taking the
two anchored columns directly keeps the field model exactly additive
even when separate floating-point evaluations differ by rounding.
The same calculation applies to measured coefficient distortion.

### Repricing individual token errors

Allocating bits by direction treats the coefficient error as white over
positions. The [refinement](wigra/shaping.py) keeps the rank and precision
of every direction fixed after allocation. Within each direction, it
lets a token with high estimated interference draw more of the available
accuracy.

Let $x$ be one row of transformed features, indexed by token. Zero the
entries for the exact initial tokens. Before summing the observed costs
over tokens, save the price at token $i$ and direction $j$,

$$
h_{ij}^{K}=\sum_a p_{ai}^2(1-p_{ai})^2
\lVert v_i-y_{a,-i}\rVert^2(q_a^\top b_j)^2,\qquad
h_i^{V}=\sum_a p_{ai}^2.
$$

Here $a$ indexes observed prefix queries and $b_j$ is the synthesis
direction. The value price uses the same whitened output approximation
as the direction allocator. Divide the prices by their mean over the
non-exact tokens, with a denominator floor of $10^{-26}$. Blend one
part of this ratio with three parts of unit weight and cap the result
at two. Set the exact token weights to zero and renormalize to unit mean
over all positions. Write $W$ for the resulting diagonal matrix.

For the signed orthogonal Hadamard transform $T$, take the current
decoded coefficient vector $c$ and $d=T^\top c$. Use the separable
loss $E(c)=(d-x)^\top W(d-x)$.

**Proposition 8.** For fixed scale, an optimal change of code at any one
coordinate $j$ is to take the closest allowed level to
$c_j-[TW(d-x)]_j$.

*Proof.* The squared entries of $T$ are all $1/n$. Every diagonal entry
of $TWT^\top$ is therefore the mean weight, one. A change $u$ at position
$j$ changes the objective by exactly $2u[TW(d-x)]_j+u^2$. Completing
the square gives the stated rule. ∎

Changing every coordinate at once introduces cross terms. Form two
proposals by quantizing

$$
T\bigl[x-\alpha(W-I)(d-x)\bigr],\qquad \alpha\in\{1/2,1\}.
$$

The second uses all the one-coordinate optima simultaneously. The first
shrinks the weight changes halfway toward uniform. For the original
codes and each proposal, also try multiplying the scale by
$d^\top W x/(d^\top Wd)$ using the reconstruction for those codes.
The implementation floors the denominator, clips to the nonnegative
FP16 range, rounds the scale and evaluates the actual decoded vector.
It retains a change only on a strict reduction in measured row loss.
This protects the separable surrogate. Errors in the attention logits,
their cross terms and the loss at the model output can all increase.

The token prices require at most $56\cdot16nd$ additional matrix
products counted as scalar multiplies. This brings the total bound to
4,194,762,752 at length 1,024, below $16nd^2=4{,}294{,}967{,}296$.
The candidate search adds a constant number of scalar quantizations,
scale fits and $O(n\log n)$ transforms per active direction. These
operations are outside the matrix-product count. The timings include
them. Static tables, the number of scale entries, precision tags and
packed code lengths are unchanged.

### Storage and direct reads

For each of the six $n\times d$ matrices reserve $2sd$ bytes for $s$
exact initial tokens, $2d$ for the mean, $d$ precision tags, $2d$ norm
bytes and $n\sum_j b_j/8$ payload bytes. Dropped directions need no
stored norm. Actual array sizes therefore can be slightly smaller than
the reservation. The 12 local windows and exact continuation are shared
costs. A single prompt with at least 511 tokens uses 6,279,168 local bytes.
The cursor reserves another 18,432 bytes per continuation token per
branch. Static model tensors, fitted transforms, codebooks, allocation
metadata of Python objects and temporary tensors are separate.

Let $T$ be the orthogonal token transform, and $C$ the decoded coefficients
in the transformed domain. The centered reconstruction is $T C^\top B$.
Compute scores as $(Q B^\top C)T^\top$ and value reads as
$(P T) C^\top B$. Restore the mean analytically. Replace sink logits with
the exact ones, include the uncompressed suffix in the same softmax,
then separate exact rows before pooling the compressed values. Streaming
the two products with $C$ requires a single decoded coefficient row.
For $m$ query rows, rank $r$ and prefix length $n$, this costs
$O(m[rd+rn+n\log n])$ per matrix. It avoids a full reconstructed KV
matrix. The FP32 accumulation differs from reconstructing BF16 inputs
for standard SDPA, so these two paths are separate measurements.

Dense prefill remains necessary. Encoding has $O(nd^2)$ feature projection,
$O(nd\log n)$ token transforms and $O(db_{\max}\log(db_{\max}))$ sorting
per matrix, plus $O(w h d(n+d))$ for $h$ observed query heads. These costs
amortize over the number of reads of the same prefix. The block method
does not make cache growth independent of context length. For 16 observed
positions and $n\ge1024$, the benchmark caps global matrix products at
$16nd^2$ multiplies to encode, and $6nd^2+2\cdot56m d(n+t+d+6)$ to
read a suffix of length $t$ across $m/t$ branches. The two envelopes
exclude scalar codecs, common checkpoint computations and the page SVD.
Timings cover those operations as well.

### How far can a single code change travel?

Two encodings can have identical ranks and bit widths on every direction
while assigning different indices to a coefficient. Consider the
[index substitution](bench/precision_eval.py) at fixed widths, scales,
codebooks and means. Let $P$ zero the $s$ exact rows. A change $\Delta C$
in decoded coefficients changes the reconstructed matrix by
$E=PT\Delta C^\top B$ before final rounding. Orthogonality gives

$$
\lVert E\rVert_F^2
=\lVert\Delta C^\top B\rVert_F^2
-\lVert(I-P)T\Delta C^\top B\rVert_F^2 .
$$

For a single change of size $\delta$ on direction $j$ at transform
coordinate $k$, this simplifies to

$$
E=\delta(PT e_k)B_j,\qquad
\lVert E\rVert_F=|\delta|\sqrt{1-s/n}\,\lVert B_j\rVert_2 .
$$

Every entry of $T e_k$ has magnitude $1/\sqrt n$. The change has rank
at most one, yet every unprotected row changes if $\delta B_j\ne 0$.
In a value matrix, a fixed attention distribution with mass $p_c$
on compressed rows changes the read by at most
$p_c|\delta|\lVert B_j\rVert_2/\sqrt n$. This follows by summing the
row changes with their attention weights.

In a key matrix, fix a query $q$ that includes the attention scaling.
The logit changes on visible rows lie between
$\pm|\delta B_jq|/\sqrt n$, including zero for exact rows.
The [total variation bound](#simultaneous-errors-in-keys-and-values)
then limits the read change at fixed values to

$$
D_V \tanh\left(\frac{|\delta B_jq|}{2\sqrt n}\right).
$$

Here $D_V$ is the diameter of the visible value rows. Coupling the two
attention distributions matches their common mass at zero cost. The
remaining mass is their total variation and each move costs at most
$D_V$. As a bound using only the diameter and logit range, it is sharp.
Take two visible rows with opposite signs, value distance $D_V$ and
original logits equal to minus half their shifts.

These identities concern exact reconstruction. BF16 rounding can make
small changes vanish or cross a rounding boundary. The measured counts
compare decoded BF16 entries. They do not bound the magnitude of a
perturbation or the number of answers it can change across a stack.

## Reusing a compressed prefix across depth

The [looped readout](wigra/loop.py) separates recurrent depth from
recurrent writes. In this Bolt tower only layers 0–14 append KV. All
subsequent layers consume shared states. Keeping the first 15 layer
calls, their inputs and the prefix fixed therefore fixes the appended KV
by induction over the writers. Repeated visits to layers 20–24 can change
the current logits, but cannot write the resulting hidden state back to
the cache. On a fixed token path this applies again at the next step.
Generated tokens can of course diverge. This distinction also motivates
the [frozen-KV analysis of Xie et al.](https://arxiv.org/abs/2612.12433v1).

**Skipping unscored reads.** For known tokens whose logits are never
requested, stop at the last writer. The inductive argument gives the
same future cache as executing the full tower on the same chunk. The
claim holds for any fixed prefix codec here. It requires unchanged chunk
boundaries and writer arithmetic. It makes no assertion of bitwise
equivalence between different batch sizes or attention kernels.

**Layer and block interpolation.** Write $x$ for a hidden state and $C$
for the shared memory, including the continuation so far. A group of
one or more layers acts by

$$
x_{i+1}=(1-a_i)x_i+a_i F_i(x_i,C),\qquad 0\le a_i\le1 .
$$

Compare the same schedule with a perturbed cache $C'$. Let $d_i$ be
the norm of its state difference. Suppose the map with cache $C'$ is
$L_i$-Lipschitz between the two inputs, and let
$\epsilon_i=\lVert F_i(x_i,C')-F_i(x_i,C)\rVert$.
Adding and subtracting $a_i F_i(x_i,C')$ and applying the triangle
inequality gives $d_{i+1}\le b_i d_i+a_i\epsilon_i$ with
$b_i=1-a_i+a_i L_i$. Iterating yields

$$
d_m\le d_0\prod_{i=0}^{m-1} b_i+
\sum_{i=0}^{m-1} a_i\epsilon_i\prod_{k=i+1}^{m-1} b_k .
$$

Both occurrences of a shared layer may contribute. The inequality is
tight for scalar affine layers of nonnegative slope with aligned
perturbations. Half steps need not contract an expansive layer. The
calculation compares two caches under one loop schedule. It cannot
bound the bias from replacing five distinct trained layers with a second
visit to another five.

**Anchoring.** Let $s$ denote the prelude output, $y$ the output after
the repeated core, and $t$ the output of the original middle stack for
the same $s$. For each tied order fit one diagonal $G$ on training data
to minimize $\sum\lVert s+G(y-s)-t\rVert^2$. In each channel $j$,

$$
G_{jj}=\operatorname{clip}_{[0,1]}
\frac{\sum(y_j-s_j)(t_j-s_j)}{\sum(y_j-s_j)^2}.
$$

This follows by minimizing a scalar quadratic and projecting onto the
interval. Choose zero for a zero denominator. The code floors the
denominator at $10^{-30}$, accumulates in FP64 and stores 1,536 FP32
scalars per order. The mixtures are computed in FP32 and cast back to
BF16. For a fixed gate the cache perturbation after mixing is bounded by
$\lVert I-G\rVert d_0+\lVert G\rVert d_m$ in the Euclidean norm. Training
error on hidden activations need not predict token loss.

**Prices for repeated reads.** The last global source has five groups of
consumer queries in the dense pass, from layers 14, 19, 24, 29 and 34.
For a 35-call fold, replace the observations from layer 29 with a second
copy from layer 24 in the live sensitivity sum. This substitution uses
the same 16 prompt positions, 56 heads in total across the three sources
and the original calibration prior. It estimates a second visit from
the first visit. The true second query can differ, as can the queries of
later layers. No suffix tokens enter the allocator.

Even with exact queries, adding visit sensitivities can misprice a shared
error. For one coefficient perturbation, let $u$ and $v$ be its two
linearized contributions propagated to the same output, including all
subsequent Jacobians. The squared error is
$\lVert u\rVert^2+\lVert v\rVert^2+2\langle u,v\rangle$. It ranges from
$(\lVert u\rVert-\lVert v\rVert)^2$ to $(\lVert u\rVert+\lVert v\rVert)^2$.
Both extremes occur for scalar outputs. Treating two uses as independent
can therefore miss cancellation or underestimate the loss by a factor
of two even with the two correct marginal energies. The visit substitution
is a testable proxy for the live component, without a claim of optimality
for the final logits.

### Limits of selecting a depth schedule

Fix a prefix codec with all nine schedules. Hold the numerical
predictions for a finite set of questions fixed. The selector can choose
one recorded answer per question. It cannot change the codec, combine
logits or request a new forward path. Let $U_d$ be the questions answered
correctly by at least one schedule of at most $d$ layer calls. Thus
$U_{35} \subseteq U_{40}$. Suppose at most $B$ questions can use a
40-call schedule. Then the number of hits is at most

$$
|U_{35}|+\min\{B, |U_{40}\setminus U_{35}|\}.
$$

Each extra pass can rescue at most one previously uncovered question.
A selector with the labels can attain the bound by using cheap successes
first, then choosing distinct additional successes. Every causal selector
in this class satisfies the same inequality, including randomized ones
for every realization of their choices.

Now require all eight questions of one kind on paper $i$ to use the same
schedule. Let $h_{id}$ be the best single-schedule hit count at cap $d$.
If at most $b$ papers can use a 40-call schedule, sort the nonnegative
gains $g_i=h_{i,40}-h_{i,35}$ from largest to smallest. The corresponding
sharp upper bound with the labels available is

$$
\sum_i h_{i,35} + \sum_{j=1}^{b} g_{(j)}.
$$

An exchange of a smaller chosen gain for a larger omitted one improves
the objective, which proves optimality. Evaluate direct and file questions
separately. The [calculation](bench/loop_effects.py) needs one pass over
the masks and a sort over papers. These are empirical bounds on selection
over recorded answers. They have no sampling guarantee. They exclude the
cost of choosing a path and do not assume regrouping a BF16 batch gives
identical outputs.

### When is it enough to recognize an update?

This exploratory bound uses the [recorded two-hop answers](results/paired/pairs.csv).
Fix one codec. On each paper choose four of eight questions for paired
visits and send the rest through ordinary decoding. This assigns
$4\cdot40+4\cdot35=300$ decoder calls to the eight final tokens. Hold
the recorded answers fixed, ignoring the cost of choosing a schedule
and any numerical changes from regrouping.

Let $d_{ij}\in\{-1,0,1\}$ be the paired hit indicator minus the ordinary
one on question $j$ of paper $i$. Use the four updated records as the
reference selection, with $H_0$ hits. A swap takes the extra visits from
one updated record and assigns them to one unchanged record in the same
paper. If $q$ is the number of unchanged records selected in total, the
selection differs from the reference on exactly $2q$ questions.

**Sharp bounds at a fixed number of swaps.** On each paper sort the
four updated gains as $u_{i1}\ge\cdots\ge u_{i4}$ and the unchanged
gains as $s_{i1}\le\cdots\le s_{i4}$. Across $n$ papers, sort the
$M=4n$ differences $s_{ik}-u_{ik}$ in increasing order
$b_1,\ldots,b_M$. Then the
attainable minimum and maximum hit counts are

$$
H_{\min}(q)=H_0+\sum_{j=1}^q b_j,\qquad
H_{\max}(q)=H_0+\sum_{j=1}^q b_{M+1-j}.
$$

*Proof.* For a fixed number of swaps on one paper, removing the largest
updated gains and adding the smallest unchanged ones minimizes hits.
The resulting marginal changes are nondecreasing. The globally smallest
$q$ changes therefore form a feasible set of prefixes, breaking ties in
favor of earlier changes within each paper. This attains the lower bound.
Reversing both lists on each paper gives the reversed marginal changes
and proves the upper bound. Five counters suffice to pool the changes
in linear time. The bounds apply to any selector of these answers.
Attaining an extreme may require the labels. ∎

There are 4,096 questions on 512 papers. A sample gain strictly above
one point over 2,338 ordinary KIVI-32 hits requires 2,379 hits. The
table gives the number of marginal changes of each size.

| Codec | $H_0$ | $-2$ | $-1$ | $0$ | $+1$ | $+2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded | 2,333 | 10 | 167 | 1,779 | 91 | 1 |
| Prior only | 2,335 | 10 | 171 | 1,770 | 97 | 0 |
| KIVI-32 | 2,396 | 21 | 228 | 1,681 | 115 | 3 |

For guarded allocation, even the best 44 swaps give only 2,378 hits.
At least 45 are needed. For KIVI-32, every selection within eight
swaps retains at least 2,380 hits. At nine swaps the range is
2,378 to 2,408 despite agreement with the reference on 4,078 questions.

**Uniform errors within record types.** Suppose every updated record
has the same probability $\epsilon$ of losing its paired visits and
every unchanged record has probability $\epsilon$ of receiving them.
The swap choices can be dependent. Conditional on the recorded answers,
the expected count for KIVI-32 is $2396-(58+91)\epsilon$, by linearity
of expectation. The expected gain clears one point for
$\epsilon<17.04/149$, about 11.44%. If the error probabilities vary
with the individual gains, the same overall error rate can give very
different hit counts, as the nine-swap calculation shows.

These are finite-sample diagnostics chosen after the experiment.
Update status comes from the construction of the questions. A model
would need to infer it without access to their evaluation order. The
calculation establishes neither a working selector nor a population
gain. The [replication decision](results/paired/summary.json) is unchanged.

### Checking the tails without simulation

For the [paired reads](bench/paired_depth.py), resample $n=512$ papers
with equal probability. Every paper-level observation in a contrast
can be written as $r z_i/8$, where $z_i$ is an integer from $-8$ to
$8$. For updated or unchanged records, double the four-question hit
difference. For their interaction, use the difference of those two
undoubled counts and $r=2$. Otherwise $r=1$.

**Exact empirical quantiles.** Let $m=\min_i z_i$ and $a_j$ be the
count of papers with $z_i=m+j$. Put $f(x)=\sum_{j=0}^w a_j x^j$,
where $w=\max_i z_i-m$. In $g=f^n$ the coefficient $b_k$ counts the
ordered resamples with sum $nm+k$ on the integer scale. Differentiating
gives $fg'=nf'g$, so

$$
b_0=a_0^n,\qquad
k a_0 b_k=\sum_{j=1}^{\min(w,k)} ((n+1)j-k)\,a_j b_{k-j}.
$$

The [checker](bench/paired_exact.py) uses exact divisions and retains
at most $w\le16$ previous coefficients. For a tail probability $p$,
take the first $k$ for which $\sum_{\ell=0}^k b_\ell\ge p n^n$.
The corresponding limit for the mean is $r(nm+k)/(8n)$.
Use $p=1/2400$ and $2399/2400$ for the 12 two-sided comparisons.
This computes each marginal empirical bootstrap distribution.
Bonferroni does not require independence between contrasts.

**Checking the bounded interval.** For sign $s\in\{-1,1\}$ and a
rational null $\mu=a/b>-1$ on the normalized scale, the fraction-$j/16$
bet on paper $i$ has factor

$$
1+\frac{j}{16}\frac{s z_i/8-\mu}{1+\mu}
=\frac{128(b+a)+j(s b z_i-8a)}{128(b+a)} .
$$

The average of the 16 products is monotone nonincreasing in $\mu$.
Integer comparisons with 2,400 on either side of each reported inverse
bracket its value to within $10^{-12}$ in original recall units.
For the upper endpoint, negate the observations and the endpoint.
A ratio of one at zero would reach the per-tail rejection threshold.

Exact resampling here concerns the observed empirical distribution.
It removes uncertainty from drawing a finite number of resamples.
It gives no additional population coverage guarantee and does not
replace the specified finite-draw analysis.

### Interleaving two passes

Represent layers 20 through 24 by the letters $a$ through $e$. In a
shuffle of two ordered passes, the number of visits in every prefix
satisfies $2\ge n_a\ge n_b\ge n_c\ge n_d\ge n_e$. Conversely, first
occurrences form one ordered pass and second occurrences form another.
Choosing the positions of the first visits gives a balanced sequence
of five first and five second visits with no prefix deficit. Reflection
at the first deficit leaves $\binom{10}{5}-\binom{10}{4}=42$ distinct
words. The two extremes are $aabbccddee$ and $abcdeabcde$.

**Order effects.** At fixed keys and values let $T_i(x)=x+h f_i(x)$,
where $f_i$ is layer $i$'s output minus its input and $h=1/2$. Assume
$f_i$ and $f_j$ have respective Lipschitz constants $L_i,L_j$ between
the encountered inputs. Subtracting the two compositions cancels
$x+h(f_i(x)+f_j(x))$. The remaining difference satisfies

$$
\lVert T_j(T_i(x))-T_i(T_j(x))\rVert
\le h^2\left(L_j\lVert f_i(x)\rVert+L_i\lVert f_j(x)\rVert\right).
$$

A common suffix with Lipschitz constant $K$ multiplies this bound by
$K$. This local real-arithmetic argument gives no fixed sign for the
change in loss. The empirical comparison includes rounding.

For each $i<j$, the second visit to $i$ crosses the first visit to $j$
once on any shortest sequence of adjacent swaps between the extremes.
The [enumerator](bench/interleave.py) finds 84 directed edges and 768
such sequences. For an edge $u\to v$, multiply the number of sequences
reaching $u$ by the number leaving $v$ for the cyclic order. Divide by
768 to get the probability of that edge under a uniform choice of
shortest sequence. Weight the observed loss increments by these
probabilities and group by crossing. The ten contributions sum to
cyclic loss minus paired loss by telescoping. They depend on the choice
of weighting and include interactions with other layers.

**A bound on selection.** For one paper let $\ell_{t,w}$ be the measured
loss at token $t$ under order $w$. Condition on the same teacher-forced
tokens, chunk boundaries and recorded predictions. The shared cache is
independent of the chosen word. Let $D_{t,k,w}$ be the minimum cumulative
loss through token $t$ ending in $w$ with at most $k$ runs of constant
order. For $k\ge1$, set $D_{1,k,w}=\ell_{1,w}$ and $D_{t,0,w}=+\infty$.
Extending the last run or starting a new one gives

$$
D_{t,k,w}=\ell_{t,w}+
\min\left(D_{t-1,k,w},\ \min_v D_{t-1,k-1,v}\right).
$$

Computing the inner minima once per step costs $O(TK W)$ operations
and $O(KW)$ space for $T$ targets, $W$ words and cap $K$. Every causal
choice of at most $K$ runs, even a randomized one, realizes a trajectory
in this set. Thus $\min_w D_{T,K,w}$ is a lower bound for its loss on
this table. The bound includes choices that require future answers.
For $K=1$ it picks one word per paper. For $K=T$ it reduces to the sum
of per-token minima. The best globally fixed word instead minimizes
the loss summed across papers. A 35-call fallback is allowed only in
the two bounds explicitly including stock. The bounds charge no cost
for choosing the schedule.

## Allocating a fixed number of extra passes

The [depth selector](wigra/route.py) observes a common prelude before
choosing a path for each request. At the outputs of layers 14 and 19,
apply the final normalization, the selected output rows and the model
softcap. Write the two logit vectors as $z^-$ and $z$. Set $d=z-z^-$,
$p=\operatorname{softmax}(z)$ and $p_t=\operatorname{softmax}(z+td)$.
This uses the question and a fixed alphabet, with no target or future
activations. The forecast asks how sensitive the current prediction
would be to continuing its latest displacement.

### Local forecast and a finite-step guarantee

For $D(t)=D_{\mathrm{KL}}(p\Vert p_t)$, the log partition identity gives

$$
D(t)=\log\sum_j p_j e^{td_j}-t\sum_jp_jd_j,
\quad D(0)=D'(0)=0,
\quad D''(t)=\operatorname{Var}_{p_t}(d).
$$

Use the categorical Fisher quadratic $F=D''(0)$. Adding a constant to
either original logit vector has no effect. The unweighted motion
control takes variance under the uniform distribution. The entropy and
margin controls depend only on the later probe.

Let $R=\max_jd_j-\min_jd_j$. For $u\ge 0$, the ratio $p_{u,j}/p_j$
lies between $e^{-uR}$ and $e^{uR}$. Compare the expected square
$(d_j-a)^2$ under these two laws, then minimize over the common
candidate centers $a$. This bounds $D''(u)$ above and below by the
same factors times $F$. Integrating twice, for $t\ge 0$,

$$
t^2 F\,\phi(-tR)\le D(t)\le t^2 F\,\phi(tR),
\qquad \phi(x)=\frac{e^x-1-x}{x^2},\quad \phi(0)=1/2.
$$

For a group of $n$ independent requests in the sense of execution,
give exactly $k$ of them one more visit. The $k$ largest $F_i$ maximize
summed local sensitivity by exchange. If $tR_i\le b$ for every member,
this set collects at least $\phi(-b)/\phi(b)$ times the maximum
summed $D_i(t)$ over sets of size $k$. Apply the lower bound on the
chosen set and the upper bound on the maximizing set. Monotonicity of
$\phi$ follows from $\phi(x)=\int_0^1 (1-s)e^{sx}ds$.
Computing the scores and sorting costs $O(nA+n\log n)$ for $A$
letters after two $O(nAh)$ projections at hidden width $h$.

This statement concerns extrapolated *movement*. The next five physical
layers need not continue in the old direction. A logit change can be
harmful even when the movement forecast is exact.

### Limits on converting movement to recall

For fixed short and long predictions let $s_i,l_i$ be their correctness
indicators. The best allocation with labels visible is the sum of the
$s_i$ plus the $k$ largest differences $l_i-s_i$, even if some of the
selected differences are negative. Uniform selection without replacement
instead adds $(k/n)\sum_i(l_i-s_i)$ in expectation. Both identities
condition on a fixed table of predictions. Changes caused by batching
must be checked separately.

No selector observing only the common prelude can be guaranteed to beat
uniform selection for arbitrary target laws. Fix inputs where the two
predictions differ for every item. Set the target independently to
either prediction with equal probability. Each causal selector gets
$n/2$ expected hits. For a deterministic selector with $n=2k$, assigning
the long answer to exactly the omitted items and the short answer to
the rest gives zero hits, versus $n$ for hindsight and $n/2$ in
expectation for uniform assignment. These are existence examples.

### Predicting the value of a pass

The best use of a ceiling can leave part of it unspent. For the fixed
pair of paths above, write $D_i=l_i-s_i$. Let $X$ contain everything
available before dispatch, including the other requests. A causal
policy chooses $a$ in the set of binary vectors with at most $k$ ones.
If regrouping preserves each prediction, its expected improvement given
$X$ is

$$
a^\top v,\qquad v_i=\mathbb E[D_i\mid X].
$$

This identity uses linearity of expectation and allows arbitrary
dependence within a group. Take the largest positive $v_i$ up to the
cap. Dropping a negative entry and exchanging a lower for a higher
unselected value prove optimality. A predictor $f(X)$ trained on
individual requests can miss useful group information.

Let $a^*$ and $\hat a$ maximize the scores under $v$ and $f$.
Since $(a^*-\hat a)^\top f\le 0$, the regret in expected hits obeys

$$
0\le (a^*-\hat a)^\top v\le
\min\left\{2k\|v-f\|_\infty,\sqrt{2k}\|v-f\|_2\right\}.
$$

The two bounds follow from the support size of the difference.
For example, the second gives expected regret at most
$\sqrt{2k\,\mathbb E\|D-f\|_2^2}$ by Jensen's inequality and the
conditional mean decomposition. This can be loose because prediction
error against $D$ includes outcome noise. The same deterministic bound
with $D$ in place of $v$ applies to hindsight selection by the realized
gains. Hindsight uses the answers and is generally a different policy.

Batch arithmetic can change the output even when the logical path is
unchanged. Let $H(a)$ count the rows whose hit indicator changes after
dispatch relative to the fixed predictions. For two observed masks,
the absolute error of their fixed-path hit contrast is at most
$H(a)+H(b)$ by the triangle inequality. Counting hidden-state changes
instead gives a weaker bound with a common deterministic output head.
Neither check controls untried batch assignments.

### When every paper ties

The [fitted selector](results/benefit/summary.json) and ordinary decoding
had identical two-hop hit indicators on each of 847 papers. Resampling
those papers can only return zero differences. The bounded part of the
[planned interval](bench/inference.py) still allows unseen differences.
Let $n$ be the paper count, $m$ the number of comparisons and $\alpha$
the family error probability. With all observed differences zero, the
betting statistic for the upper limit at $0<w<1$ reduces to

$$
M_n(w) = \frac1{16}\sum_{j=1}^{16}
\left(1+\frac{jw}{16(1-w)}\right)^n.
$$

The limit solves $M_n(w)=2m/\alpha$. At $m=15$ and $\alpha=0.01$,
the threshold is 3,000. For a one-point gain, $M_{847}(0.01)=755.99$,
$M_{996}(0.01)=2998.66$ and $M_{997}(0.01)=3026.77$. The expression
increases with $n$. A run of ties therefore requires at least 997
papers to exclude one point with this rule. The observed half-width
is 1.175 percentage points.

**Sensitivity to the choice of interval.** Consider an alternative rule
chosen after observing these ties. For independent differences
$D_i\in[-1,1]$, put $p_i=\Pr(D_i\ne0)$ and
$\mu=n^{-1}\sum_i\mathbb E D_i$. Then $|\mu|\le \bar p$ and

$$
\Pr(D_1=\cdots=D_n=0)
=\prod_i(1-p_i)\le (1-\bar p)^n\le(1-|\mu|)^n.
$$

The first inequality follows from the arithmetic and geometric means.
This gives a two-sided rule with half-width $1-(\alpha/m)^{1/n}$ on
an all-tie sample and the full interval $[-1,1]$ otherwise. If the
rule is fixed in advance, failure requires the single event of an
all-tie sample and has probability at most $\alpha/m$ per comparison.
The bound is sharp for independent draws taking only zero and one,
with the same probability of one on every draw.

For 847 papers this alternative gives 0.860 percentage points. It
returns no information as soon as one paper differs. This calculation
illustrates the tradeoff in interval design. It leaves the planned
decision **unresolved**. Both calculations use papers as units because
the eight queries share a prefix.

### Regrouping without copying the prefix

The shared attention tensors concatenate a common prefix with one
private suffix per row. A permutation of the batch therefore only needs
to permute the suffix. Apply it to one temporary key or value view at a
time, evaluate the two contiguous groups with the corresponding hidden
states and per-layer features, then undo it. The persistent cursor is
untouched during this step. For a suffix of length $q$, the largest KV
permutation buffer is $nq\max_j d_j$ elements, independent of prefix
length. Here $d_j$ denotes a stored KV width. Direct gathers of complete
rows require the sum over sources of the prefix and suffix sizes times
the group size. This comparison excludes the original attention tensors
and model workspace, which are needed by both paths.

## Projection order in a packed recurrence

Let $U=[u_1,\ldots,u_r]$ contain the decoded value directions of a
head and let $v$ denote the incoming value in the complement. Packing
normalizes each column but can destroy mutual orthogonality. The first
pass uses $p=U^\top v$ and $a=v-Up$. The [NumPy implementation](bench/replica.py)
supports two second passes.

* Simultaneous correction sets $w=(I-UU^\top)a$ and adds $U^\top a$ to $p$.
* Ordered correction starts at $w=a$. For $j=1,\ldots,r$ compute
  $b_j=u_j^\top w$, add it to $p_j$ and replace $w$ by $w-u_jb_j$.
  The [native recurrence](cpp/rank.h) uses this order.

In both cases the final coefficients $c$ obey $v=Uc+w$. The update
adds $kc^\top$ to the resident key factors and offers the remaining
outer product $kw^\top$. The complete write is identical before
reduction, in exact arithmetic. Dropping a direction or rounding the
result can separate the two trajectories. Each pass requires $2rd$
individual multiplications at
complement width $d$. The ordered second pass introduces a dependency
between successive columns, so actual times can differ.

Let $\lambda=\lambda_{\max}(U^\top U)$, zero when $r=0$, and
$B=\max(1,\lambda-1)$. The spectral theorem gives
$\|I-UU^\top\|_2\le B$. For simultaneous correction the residual is
$(I-UU^\top)^2v$, so its norm is at most $B^2\|v\|$. For ordered
correction, one step starting at $z$ obeys

$$
\|z-u_j u_j^\top z\|^2 =
\|z\|^2 - (2-\|u_j\|^2)(u_j^\top z)^2.
$$

As long as each squared column norm is at most two, every correction
is nonexpansive. Hence $\|w\|\le\|a\|\le B\|v\|$. These bounds apply
to exact operations on decoded vectors. Neither proves that the
whole recurrent system is stable.

For $r$ identical unit columns and $v$ along their common axis, the
simultaneous residual norm is $(r-1)^2\|v\|$. One ordered correction
removes the entire residual. This case attains the quadratic bound
for $r\ge 2$. If the columns are orthonormal, the second correction
in either implementation is zero. An increase in the residual is a
warning about cancellation and possible truncation error. It does not
measure downstream loss.
