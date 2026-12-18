# Theory notes, third instalment: limits and sharper statements

These results complement `notes/theory_v2.md` (same notation: `n` i.i.d.
instances, a class of `m` hypotheses scored on the same instances, binary
scores unless stated, `theta(c) = E phi(c; Z)`; for two hypotheses the
discordance `d` and the gap `Delta`). They were proposed by the design panel
and are written out here with complete proofs so that they can be checked
before they enter the paper. Several are short. None should be called a
theorem in the paper unless the check confirms that it is not a restatement of
a published result; the sources to compare against are named in each item.

---

## G. A budget inequality for certificates after search (Kraft form)

**Setting.** A *certifying procedure* is a pair `(chat, L)`: a selected
hypothesis and a lower bound, both functions of the `n x m` score matrix (and
possibly of independent randomness), such that
`P( L > theta(chat) ) <= alpha` under **every** joint law of the score vector
on `{0,1}^m`.

**G.1.** Fix `t = (t_1, ..., t_m)` in `(0,1)^m`. Let `Q_t` be the law under
which the `m` columns are independent Bernoulli(`t_c`), and `P_c` the law under
which column `c` is identically 1 and the other columns are independent
Bernoulli(`t_c'`). Then

    sum_c  t_c^n * P_c( chat = c,  L > t_c )   <=   alpha .

*Proof.* Under `Q_t`, `theta(c) = t_c` for every `c`, so validity gives
`alpha >= Q_t(L > t_chat) = sum_c Q_t(chat = c, L > t_c)`. The event "column
`c` is all ones" has `Q_t`-probability `t_c^n`, and conditionally on it the
other columns are still independent Bernoulli(`t_c'`), i.e. the conditional law
is `P_c`. Hence `Q_t(chat = c, L > t_c) >= t_c^n P_c(chat = c, L > t_c)`. QED.

**G.2 (consequences).**

1. *Budget.* If, for every `c`, the procedure selects `c` and certifies more
   than `t_c` with probability at least `1 - beta` when `c` is perfect and the
   others are as above (`P_c(chat = c, L > t_c) >= 1 - beta`), then
   `sum_c t_c^n <= alpha / (1 - beta)`.
2. *Uniform search.* With `t_c = t` for all `c`:
   `t <= (alpha / (m (1 - beta)))^{1/n}`, i.e. a shortfall of at least about
   `log(m (1-beta) / alpha) / n` below 1: "the rule of three plus log m".
3. *Attainment.* The prior-weighted Clopper-Pearson bound of Theorem B
   certifies exactly `(alpha pi(c))^{1/n}` for a column that is perfect on the
   sample, whatever the other columns are, and `sum_c alpha pi(c) = alpha`. So
   every `t` with `sum_c t_c^n <= alpha` is attained (take
   `pi(c) = t_c^n / alpha`): no valid procedure can do better on all needles
   at once, and the choice of a prior is the choice of how to spend one budget.
   Pre-registration (`pi` a point mass), a uniform search (`pi = 1/m`) and a
   size-stratified prior are three such choices.
4. *When to hold out.* A held-out fraction `f` of the instances certifies
   `alpha^{1/(f n)}` for a hypothesis that is perfect on it; the same-data
   bound certifies `(alpha pi(c))^{1/n}`. Holding out certifies more exactly
   when `f > log(1/alpha) / log(1/(alpha pi(c)))`. For a uniform search over
   `m = 840` hypotheses at `alpha = 0.05` the threshold is `0.31`; for all
   subsets of 144 heads of size 10 it is `0.07`; for 1,000 of 37,008 units it
   is `0.0007`.

*Compare with:* the Occam bound of Blumer et al. (1987) and Langford (2005)
(upper bounds only); the "test-set bound is tight" discussion in Langford
(2005); lower bounds for selective inference. The claim to check is whether the
converse G.1 and the complete-class statement G.2(3) appear in that literature.

---

## H. What a normal-theory interval cannot do near the boundary

**H.1.** Let `L` be any lower bound for the faithfulness of a hypothesis *fixed
in advance* that returns 1 whenever all `n` scores equal 1 (the Wald and `t`
intervals do, because the sample variance is then 0). If `theta < 1` its
coverage is at most `1 - theta^n`.

*Proof.* With probability `theta^n` all scores are 1 and `L = 1 > theta`. QED.

At `theta = 0.9978` and `n = 250` this is `0.42`; at `n = 1000`, `0.89`. No
search is involved. An exact bound returns `alpha^{1/n}` on the same data.

---

## I. Sharper statements for the confidence set of Theorem D

Notation as in Theorem D. For a rival `c` of a best hypothesis `cstar` let
`d = p_{cstar > c} + p_{c > cstar}` and `r = (p_{cstar > c} - p_{c > cstar}) / d`,
so that `Delta = r d` and a discordant instance is won by `cstar` with
probability `(1 + r)/2`. Define the *discordance information*

    I(c) = d * kl( (1 + r)/2  ||  1/2 )      (nats per instance).

For small `r`, `I ~ d r^2 / 2 = Delta^2 / (2 d)`; under dominance (`r = 1`: the
rival never wins a disagreement) `I = d log 2 = Delta log 2`.

**I.1 (the core is controlled jointly at a price in the number of components).**
Let hypotheses be subsets of `N` components, `M*` the set of maximisers of
`theta`, `K* = intersection of M*` (the components in every best circuit), and
`Khat` the intersection of the members of the set
`Chat = { a : p(a, b) > alpha / (N (m - 1)) for all b != a }`. Then
`P( Khat subset of K* ) >= 1 - alpha`.

*Proof.* If `Khat` is not inside `K*` there is `j` in `Khat` with `j` not in
`K*`. Since `j` is not in `K*` some maximiser lacks `j`; fix one, `c_j`, for
each such `j` (at most `N` hypotheses in total, chosen without looking at the
data). Since `j` is in every member of `Chat`, `c_j` is not in `Chat`. By the
argument of Theorem D.1 a fixed maximiser is excluded with probability at most
`(m - 1) * alpha / (N (m - 1)) = alpha / N`. A union bound over the at most `N`
hypotheses `c_j` gives the claim. QED.

The same argument with "no member of `Chat` contains `j`" shows that the
components declared absent from every member are absent from at least one
maximiser... (**to check**: the correct dual statement is that a component in
*no* member of `Chat` is in *no* covered maximiser; state precisely what is
certified about excluded components under each threshold.)

**I.2 (resolution law).** Let `D` be the number of discordant instances between
`c` and `cstar` and `W` the number of those won by `cstar`. Then

    exp( - D kl(W/D || 1/2) ) / (D + 1)  <=  P( Bin(D, 1/2) >= W )  <=  exp( - D kl(W/D || 1/2) )     for W >= D/2,

so `c` is excluded from `Chat` (threshold `alpha/(m-1)`) whenever
`D kl(W/D || 1/2) >= log((m-1)/alpha)` and is not excluded *by cstar* whenever
`D kl(W/D || 1/2) < log((m-1)/alpha) - log(D + 1)`. Since `D/n -> d` and
`W/D -> (1+r)/2`, the rival leaves the set at

    n*  =  log((m - 1)/alpha) / I(c)  (1 + o(1)) :

`2 d log((m-1)/alpha) / Delta^2` for small `r`, and
`1.44 log((m-1)/alpha) / Delta` under dominance. Theorem D.2 is an explicit
non-asymptotic upper bound of the same form.

*Proof.* The upper bound is the Chernoff bound for the binomial; the lower bound
is the method-of-types bound `P(Bin(D,1/2) = W) >= exp(-D kl(W/D || 1/2))/(D+1)`
(Cover and Thomas, Thm. 11.1.4). The rest is the law of large numbers. QED.
(**To check:** in which asymptotic regime the `(1 + o(1))` statement holds, and
give a clean non-asymptotic two-sided version.)

**I.3 (a test that needs no enumeration).** Let `A` be any class of hypotheses,
possibly far too large to enumerate (for example all circuits of at most `k`
components). Split the instances into two independent parts. Let `R` be any
procedure that, given a hypothesis `a` and the first part, returns a rival
`shat = R(a, part one)` in `A` -- for instance a discovery algorithm run on the
first part with `a`'s size budget. Let `p` be the exact paired p-value of
Theorem D for `H0: theta(a) >= theta(shat)` computed on the second part. If
`a` is optimal in `A` (`theta(a) >= theta(c)` for all `c` in `A`), then
`P(p <= u) <= u` for every `u`.

*Proof.* Conditionally on the first part `shat` is a fixed element of `A`, so
`theta(a) >= theta(shat)`, and the second part is an i.i.d. sample independent
of `shat`; Theorem D.1's argument gives `P(p <= u | part one) <= u`. QED.

Consequences. (i) A rejection is a certificate that `a` is not optimal in `A`,
with `shat` as a witness; a weak rival finder costs power, never validity.
(ii) Testing each of several candidates this way, the candidates that are not
rejected form a set that contains each optimal candidate with probability at
least `1 - alpha`, with **no** multiplicity correction and no enumeration of
`A`. (iii) With a margin: testing `H0: theta(a) >= theta(shat) - eps` with a
finite-sample test for paired differences certifies that `a` is not even
`eps`-optimal. *Compare with:* the dimension-agnostic split construction of Kim
and Ramdas (2025) (asymptotic, for an enumerated class); here the class need
not be enumerated and the test is exact for binary scores.

---

## J. Necessity is relative; replaceability is absolute

Fix a component `j`, a size budget `k`, a tolerance `delta >= 0` and a reference
circuit `c0` containing `j`. Let `A_j` be the set of circuits of size at most
`k` that avoid `j`, `M = |A_j| = sum_{i <= k} binom(N - 1, i)`.

* `j` is *replaceable* if some `c` in `A_j` has `theta(c) >= theta(c0) - delta`.
* `j` is *necessary* if every `c` in `A_j` has `theta(c) < theta(c0) - delta`.

**J.1 (witness).** If a circuit `c` avoiding `j` is certified, by any valid
level-`alpha` test fixed independently of the test data, to satisfy
`theta(c) > theta(c0) - delta`, then `j` is replaceable with probability at
least `1 - alpha`, whatever search produced `c`.

*Proof.* Immediate: the claim is existential and `c` is a witness. QED.

**J.2 (query lower bound).** Consider procedures that adaptively choose which
circuits to evaluate and observe the *exact* value `theta(c)` of each evaluated
circuit (no sampling noise). Suppose a procedure declares "necessary" with
probability at least `1 - alpha` on every instance where `j` is necessary, and
with probability at most `alpha` on every instance where `j` is replaceable.
Then on some instance where `j` is necessary it evaluates at least
`(1 - 2 alpha) M` circuits of `A_j` in expectation.

*Proof.* Let instance `W0` have `theta(c0) = 1` and `theta(c) = 0` for all `c`
in `A_j` (necessary). For each `c'` in `A_j` let `W_{c'}` be equal to `W0`
except `theta(c') = 1` (replaceable). Run the procedure on `W0`, with its
internal randomness; let `E` be the set of circuits of `A_j` it evaluates and
`q = E|E|` its expected size. On `W_{c'}` the procedure behaves exactly as on
`W0` unless it evaluates `c'`, so
`P_{W_{c'}}(declare necessary) >= P_{W0}(declare necessary and c' not in E)
>= 1 - alpha - P_{W0}(c' in E)`. The left side is at most `alpha`, so
`P_{W0}(c' in E) >= 1 - 2 alpha` for every `c'`; summing over the `M` circuits
of `A_j` gives `q >= (1 - 2 alpha) M`. QED.

**J.3 (when one evaluation suffices).** If `theta` is monotone under inclusion
(`c subset of c'` implies `theta(c) <= theta(c')`) and there is no size budget,
the best circuit avoiding `j` is the full model without `j`, so necessity is
decided by a single comparison. Monotonicity fails in practice whenever a
component can hurt (in the cached IOI lattice, adding a group lowers
faithfulness for a non-trivial share of the inclusion pairs), which is why the
rival class has to be declared.

*Compare with:* Adolfi et al. (2025) (computational hardness of circuit
queries, no sampling or query model); FACE (certificates relative to a declared
family).

---

## K. Templates: limits that no method can beat

Model as in Theorem C: templates i.i.d. from `Pi`, and the estimand is the
faithfulness on a new template, `theta_new`.

**K.1 (a bound cannot be close to the truth with few templates).** Let `L` be a
lower bound that is valid at level `alpha` for every template law. Then for
every template law with value `theta_new = theta` and every `t` in `(0, theta]`,

    P( L > t )  <=  alpha (theta / t)^G .

In particular `P(L > theta - eps) >= 1/2` requires
`G >= log(1/(2 alpha)) / log(theta/(theta - eps))`, about
`theta log(1/(2 alpha)) / eps` templates, however many prompts are drawn per
template.

*Proof.* Mix the given law with hopeless templates: with probability
`1 - t/theta` the template has `mu = 0`, otherwise it is drawn from the given
law. The mixture has value `t`. With probability `(t/theta)^G` none of the `G`
templates is hopeless, and then the data have the distribution they have under
the given law. Validity under the mixture gives
`alpha >= P_mix(L > t) >= (t/theta)^G P(L > t)`. QED.
(The ceiling C.2 is the case `theta = 1`, all-success data.)

**K.2 (ordering two circuits for new templates).** Let a test of
`H0: theta_new(a) <= theta_new(b)` have level `alpha` for every joint template
law of the two circuits. Under any law in which the per-template difference of
means has expectation `gap > 0`, its power is at most `alpha (1 + gap)^G`.

*Proof.* Mix the given law with templates on which `a` always fails and `b`
always succeeds (difference `-1`), with probability `gap/(1 + gap)`. The
mixture has expected difference `(gap - gap)/(1 + gap) = 0`, so it satisfies
`H0`. With probability `(1 + gap)^{-G}` no such template is drawn and the data
are distributed as under the given law, so
`alpha >= P_mix(reject) >= (1 + gap)^{-G} P(reject)`. QED.

With `alpha = 0.05`, power `0.8` needs `(1 + gap)^G >= 16`: 15 templates cannot
order two circuits that differ by less than `0.20` on new templates; 150
templates, by less than `0.019`. After a Bonferroni correction over `K`
comparisons replace `alpha` by `alpha/K`.

*Compare with:* Bahadur and Savage (1956) (impossibility of nontrivial
distribution-free inference for a mean without tail restrictions); the rule of
three (Hanley and Lippman-Hand 1983).

**K.3 (assumption-indexed version of the ceiling).** If every template is known
to have `mu(T) >= 1 - rho`, then on all-success data no valid procedure can
certify more than `1 - rho (1 - alpha^{1/G})`. (**To check:** proof by mixing
with templates of mean `1 - rho`; with `k` prompts per template the all-success
event then has probability less than one for those templates, so the exact
ceiling depends on `k` -- derive it.)

---

## L. The frontier along a nested path

Let `c_1 subset ... subset c_K` be a nested path fixed independently of the
certification sample. For an instance `z` let `Kplus(z)` be the smallest index
`k` such that `phi(c_k'; z) = 1` for every `k' >= k` (`K + 1` if
`phi(c_K; z) = 0`).

**L.1.** `1{Kplus(z) <= k} <= phi(c_k; z)` for every `k`, with equality when
`phi(c_k; z)` is non-decreasing in `k`. Hence
`theta(c_k) >= H(k) := P(Kplus <= k)`, a distribution function, and by the
one-sided Dvoretzky-Kiefer-Wolfowitz inequality (Massart 1990), with probability
at least `1 - alpha`,

    theta(c_k)  >=  Hhat_n(k) - sqrt( log(1/alpha) / (2 n) )      for all k simultaneously,

whatever the length of the path (including a continuum of thresholds).

**L.2.** Fixed-sequence testing with exact binomial p-values (Theorem E) applied
to the monotonised scores `1{Kplus <= k}` is the distribution-free upper
confidence bound for a quantile of `Kplus` (Wilks 1941, order statistics).

**L.3 (what the usual rule does guarantee).** The usual rule, applied to the
monotonised scores with the threshold raised from `tau` to
`tau + (1 - tau)/n`... (**to check and state exactly**: by conformal risk
control (Angelopoulos, Bates, Fisch, Lei, Schuster 2024) the plug-in rule with a
`1/(n+1)` correction controls the *expected* faithfulness of the selected
circuit at `tau`; it does not control the probability that the selected circuit
falls short, which can approach one half. State the precise rule and both
facts.)

---

## M. Comparing discovery algorithms: the unit is the discovery set

When two discovery algorithms are compared by the held-out faithfulness of the
circuits they return, the independent replicates are the discovery sets (and
seeds), not the evaluation prompts. With `s` paired replicates the smallest
attainable one-sided exact (sign-test) p-value is `2^{-s}`: three replicates
cannot support any claim at `alpha = 0.05`; five is the minimum.

---

## Checks requested for every item

1. Is the statement correct as written, with all constants? Re-derive it.
2. Is it already in the literature named under "Compare with"? If so it is a
   lemma with a citation, not a result.
3. A simulation that would expose an error (for G: a procedure that tries to
   beat the budget; for K: a test that tries to beat the power bound; for I.1:
   an exact-tie design with many maximisers; for J.2: a randomised search).

---

## N. Circuit trials: verdicts, cut sets and anytime-valid sets

These are the guarantees claimed by `src/psf/trials.py` and `src/psf/racing.py`.
Binary scores on `n` shared i.i.d. instances unless stated.

**N.1 (paired bounds with a margin).** For two hypotheses `a, b` let `n10` be
the number of instances where `a` succeeds and `b` fails and `n01` the reverse;
`n10 ~ Bin(n, p10)`, `n01 ~ Bin(n, p01)`, `theta(a) - theta(b) = p10 - p01`.
With Clopper-Pearson bounds at level `alpha/2`,
`Lo = CP_lower(n10) - CP_upper(n01)` satisfies `P(theta(a) - theta(b) < Lo) <= alpha`
and `Hi = CP_upper(n10) - CP_lower(n01)` satisfies
`P(theta(a) - theta(b) > Hi) <= alpha`. Consequently
`p_worse(delta) = inf{alpha : Lo_alpha > delta}` is a valid p-value for
`H0: theta(a) - theta(b) <= delta` and
`p_within(delta) = inf{alpha : Hi_alpha < delta}` for
`H0: theta(a) - theta(b) >= delta`. For `delta = 0` the exact conditional
(McNemar) p-value of Theorem D may be used for the first.

**N.2 (three-way verdicts).** Let `c0` be an incumbent circuit with components
`1..K`, and for each `j` let `R_j` be a non-empty finite set of rival circuits
that avoid `j`; `c0` and all `R_j` are fixed independently of the trial sample.
Fix `delta > 0` and put `g = alpha / (2 K)`. Declare

* `j` **necessary** if `max_{r in R_j} p_worse(c0, r; delta) <= g`;
* otherwise `j` **replaceable by r** if `|R_j| * p_within(c0, r; delta) <= g`
  for the rival `r` minimising `p_within`;
* otherwise **unresolved**.

Call a "necessary" verdict false if some `r` in `R_j` has
`theta(c0) - theta(r) <= delta`, and a "replaceable by r" verdict false if
`theta(c0) - theta(r) >= delta`. Then the probability that at least one of the
`K` verdicts is false is at most `alpha`.

*Proof sketch.* Necessary: if some `r0` in `R_j` has gap `<= delta`, the verdict
requires `p_worse(c0, r0; delta) <= g`, probability at most `g`
(intersection-union). Replaceable: a false verdict requires some `r` with gap
`>= delta` to have `p_within <= g / |R_j|`; union bound over `R_j` gives `g`.
At most one verdict is issued per component, each kind is false with
probability at most `g`, so per component at most `2g`; union over `K`
components gives `alpha`. QED.

**N.3 (cut sets).** Let `Chat` contain every maximiser of `theta` over the class
with probability at least `1 - alpha` (threshold `alpha/(m(m-1))` in Theorem
D). On that event, simultaneously for every set `T` of components that
intersects every member of `Chat`: every maximiser contains at least one
component of `T`. No further correction is needed however many sets `T` are
read off.

**N.4 (a confidence set with no correction over rivals).** Process the
instances in an order that does not depend on the scores, in batches. For a
candidate `r`, before each batch choose from the instances already processed a
rival `s != r` and a number `q` in `[1/2, 1)`; on each instance of the batch
where `r` and `s` disagree multiply `r`'s wealth by `2q` if `s` succeeds and by
`2(1 - q)` if `r` succeeds. If `r` maximises `theta` over the class, the wealth
is a non-negative supermartingale with initial value 1, so
`P(sup wealth >= 1/alpha) <= alpha`. Hence the candidates whose wealth never
reached `1/alpha` contain each maximiser with probability at least `1 - alpha`,
at all sample sizes, without any factor for the number of rivals. Averaging the
final wealths over several orders that are independent of the data gives an
e-value, so comparing the average with `1/alpha` is also valid (at the final
sample size only).

**N.5 (racing).** For an ordered pair `(a, b)` and counts `w` (wins of `b`) and
`l` (wins of `a`) on the instances both have been evaluated on,
`M(w, l) = 2^{w+l+1} B(w+1, l+1) P(Beta(w+1, l+1) > 1/2)` is the uniform mixture
over `pi in (1/2, 1]` of the likelihood ratios `(2 pi)^w (2(1 - pi))^l`; each is
a supermartingale under `H0: theta(a) >= theta(b)`, hence so is `M`. In a race
that stops evaluating a circuit as soon as `M >= (m - 1)/alpha` for some rival,
a fixed maximiser is ever eliminated with probability at most `alpha`, for any
batch schedule and any rule for stopping the race. (**To check:** the closed
form of the mixture; that stopping the pair `(a, b)` when `b` is eliminated
preserves the supermartingale property; whether the bound needs the rival to be
still in the race.)
