# Theory notes, second version (working document for the expanded paper)

These notes add six results to `notes/theory.md`. Each is stated with every
constant explicit and with a complete proof, so that it can be checked line by
line and by simulation before it goes into the paper.

## 0. Setting and notation

Evaluation instances `Z_1, ..., Z_n` are i.i.d. from `P`. The hypothesis class
`C` is finite with `|C| = m`. Every hypothesis `c` has a per-instance score
`phi(c; Z)` in `[0, 1]`, a population faithfulness `theta(c) = E phi(c; Z)` and
an estimate `thetahat(c) = n^{-1} sum_i phi(c; Z_i)`. Write
`D_c = thetahat(c) - theta(c)`. All hypotheses are scored on the **same**
instances; this is what every result below exploits.

For two hypotheses `a, b` with binary scores define

* `p_{a>b} = P(phi(a) = 1, phi(b) = 0)`, the probability that `a` succeeds where `b` fails;
* the **discordance** `d(a, b) = p_{a>b} + p_{b>a} = P(phi(a) != phi(b))`;
* the **gap** `theta(a) - theta(b) = p_{a>b} - p_{b>a}`.

So `|gap| <= d` always, and two circuits that behave identically on almost every
prompt have small discordance whatever their individual accuracies are.

`kl(q || p) = q log(q/p) + (1-q) log((1-q)/(1-p))` is the binary relative entropy.

---

## Theorem A (selection optimism is governed by disagreement)

**A.1 (global form).** Let `c0` be any fixed (non-random) element of `C` and
`v0 = max_c Var( phi(c; Z) - phi(c0; Z) )`. For every selection rule `chat`,

    E[ thetahat(chat) - theta(chat) ]  <=  sqrt( 2 v0 log m / n ) + 2 log m / (3 n).

For binary scores `v0 <= max_c d(c, c0)`.

*Proof.* Put `W_c = D_c - D_{c0}`. Pointwise
`D_chat = D_{c0} + W_chat <= D_{c0} + max_c W_c`, and `E D_{c0} = 0` because
`c0` is fixed. `W_c = n^{-1} sum_i X_i(c)` with
`X_i(c) = [phi(c; Z_i) - phi(c0; Z_i)] - [theta(c) - theta(c0)]`, which is
centred, satisfies `X_i(c) <= 2` and has variance at most `v0`. Bernstein's
moment-generating-function bound for a centred variable bounded above by `b`
is `log E exp(lambda X) <= lambda^2 Var(X) / (2 (1 - lambda b / 3))` for
`0 < lambda < 3/b`. Summing `n` independent copies and replacing `lambda` by
`lambda / n` shows that every `W_c` is sub-gamma on the right tail with variance
factor `v0 / n` and scale `2 / (3 n)` (Boucheron, Lugosi, Massart 2013, Sec. 2.4).
Their maximal inequality (Cor. 2.6), which needs no independence between the
`W_c`, gives `E max_c W_c <= sqrt(2 (v0/n) log m) + (2/(3n)) log m`. For binary
scores `Var(phi(c) - phi(c0)) <= E (phi(c) - phi(c0))^2 = d(c, c0)`. QED.

**A.2 (localised form, for the arg-max).** Let `chat` maximise `thetahat`, let
`cstar` maximise `theta`, `Delta_c = theta(cstar) - theta(c) >= 0` and
`v_c = Var( phi(c; Z) - phi(cstar; Z) )`. For any `t >= 0` put
`N_t = { c : Delta_c <= t }` (the hypotheses within `t` of the best) and
`v_t = max_{c in N_t} v_c`. Then

    E[ thetahat(chat) - theta(chat) ]
        <=  sqrt( 2 v_t log |N_t| / n ) + 2 log |N_t| / (3 n)  +  sum_{c not in N_t} r_n(c),

    r_n(c) = ( Delta_c + (2 v_c + 4 Delta_c / 3) / (n Delta_c) ) * exp( - n Delta_c^2 / (2 v_c + 4 Delta_c / 3) ).

*Proof.* With `W_c = D_c - D_{cstar}` we have
`thetahat(c) - thetahat(cstar) = W_c - Delta_c`, so the arg-max satisfies
`W_chat >= Delta_chat >= 0`, and `E[thetahat(chat) - theta(chat)] = E D_chat = E W_chat`
(again `E D_{cstar} = 0`). If `chat` is in `N_t` then
`W_chat <= max_{c in N_t} W_c`; this maximum is non-negative because
`W_{cstar} = 0`. If `chat` is not in `N_t` then `W_chat` equals one of the
non-negative terms `W_c 1{W_c >= Delta_c}`, `c` not in `N_t`. Hence

    W_chat <= max_{c in N_t} W_c + sum_{c not in N_t} W_c 1{ W_c >= Delta_c }.

The first term is bounded in expectation exactly as in A.1 with `m` replaced by
`|N_t|` (zero if `N_t = {cstar}`). For the second, Bernstein's inequality gives
`P(W_c >= u) <= exp( - n u^2 / (2 (v_c + 2u/3)) )`. The map `u -> u / (v_c + 2u/3)`
is increasing, so for `u >= Delta_c` the exponent is at least `n u kappa` with
`kappa = Delta_c / (2 (v_c + 2 Delta_c / 3))`. Therefore

    E[ W_c 1{W_c >= Delta_c} ] = Delta_c P(W_c >= Delta_c) + int_{Delta_c}^infty P(W_c >= u) du
                              <= ( Delta_c + 1/(n kappa) ) exp( - n kappa Delta_c ),

which is `r_n(c)`. QED.

**Reading.** The classical bound (Prop. 1 of the first version) has the marginal
variance `sigma^2_max` and the full class size `m`. A.2 has the variance of the
*difference* from the best hypothesis and the number of hypotheses that are
*nearly* best. Circuit hypotheses overlap heavily: near-optimal circuits agree
with the best one on almost every prompt, so `v_t` is far below `sigma^2`. This
is why the absolute optimism measured on GPT-2 is tiny (+0.002) -- and why the
naive error bar nevertheless fails: its width is set by the winner's own
variance `theta(1 - theta)/n`, which for a near-perfect circuit is just as tiny.
What decides coverage is the *ratio* of the two, not the size of the bias.

---

## Theorem B (exact simultaneous bounds; fast rate near perfect faithfulness)

Let scores be binary, `pi` a sub-probability on `C` fixed before seeing data
(`sum_c pi(c) <= 1`), `X_c = n thetahat(c)` and `L_CP(x, n; delta)` the
Clopper-Pearson lower bound, i.e. the `delta` quantile of `Beta(x, n - x + 1)`
(and `0` when `x = 0`). Then

    P( for all c in C :  theta(c) >= L_CP(X_c, n; alpha pi(c)) )  >=  1 - alpha,

hence the bound holds at `chat` for every selection rule. Moreover, with
`l_c = log( 1 / (alpha pi(c)) )`,

    L_CP(X_c, n; alpha pi(c))  >=  thetahat(c) - sqrt( 2 (1 - thetahat(c)) l_c / n ) - 2 l_c / n,

and for a hypothesis that is perfect on the sample (`X_c = n`) the bound equals
`(alpha pi(c))^{1/n} >= 1 - l_c / n`. For scores in `[0, 1]` that are not binary
the same statements hold with `L_CP` replaced by the Chernoff-Hoeffding bound
`L_kl = inf { p <= thetahat : n kl(thetahat || p) <= l_c }`.

*Proof.* For fixed `c`, `X_c ~ Binomial(n, theta(c))` and
`P(theta(c) < L_CP(X_c; delta)) <= delta` (Clopper and Pearson 1934). A union
bound over `c` with `delta_c = alpha pi(c)` gives the simultaneous statement.
For the relaxation: Hoeffding (1963, Thm. 1) gives
`P_p(X >= x) <= exp(-n kl(x/n || p))` for `p <= x/n`, valid for sums of
independent `[0,1]`-valued variables with mean `p`. So for `p < L_kl` we have
`n kl(x/n || p) > l_c`, hence `P_p(X >= x) < alpha pi(c)`, hence `p <= L_CP`:
`L_CP >= L_kl`. Finally, writing `r = 1 - theta`, `rhat = 1 - thetahat` (so that
`kl(thetahat || theta) = kl(rhat || r)`), the inequality
`kl(rhat || r) >= (r - rhat)^2 / (2 r)` for `rhat <= r` gives
`r <= rhat + sqrt(2 rhat eps) + 2 eps` whenever `kl(rhat || r) <= eps`; apply it
with `eps = l_c / n`. At `x = n`, `kl(1 || p) = log(1/p)`, so
`L_kl = L_CP = exp(-l_c / n)`. QED.

**Reading.** The price of a search over `m` circuits enters as `log m / n` for a
circuit that is perfect on the sample, and as
`sqrt(2 (1 - theta) log m / n)` in general -- not as `sqrt(log m / n)`. With the
size-stratified prior over subsets of `N` components,
`l_c = log((N+1)/alpha) + log binom(N, |c|)`: a 10-head circuit of GPT-2 small
that is perfect on `n = 2000` interventions is certified at `0.979` and a
72-head one at `0.949`; the empirical-Bernstein Occam bound of the first
version gives about `0.950` and `0.877` for the same two circuits, because of
its additive `7 log(2/delta) / (3(n-1))` term.

---

## Theorem C (what a finite set of templates can certify)

**Model.** Templates `T_1, ..., T_G` are i.i.d. from a distribution `Pi` over
templates. Given `T_g`, `k_g >= 1` prompts are drawn i.i.d. from the template's
fill distribution, and the binary score of a fixed hypothesis on each prompt is
Bernoulli(`mu(T_g)`). The estimand is the faithfulness on a new template,
`theta_new = E_Pi mu(T)`.

**C.1 (finite-sample bound).** The template means `Mbar_g` are i.i.d. in `[0,1]`
with expectation `theta_new`, so `L = inf{p <= Mbar : G kl(Mbar || p) <= log(1/delta)}`,
with `Mbar` the average of the `G` template means, satisfies
`P(theta_new < L) <= delta`. When every template mean is 1, `L = delta^{1/G}`.

*Proof.* `E[Mbar_g] = E[ E[Mbar_g | T_g] ] = E mu(T_g) = theta_new`, the `Mbar_g`
are independent because the templates are, and Hoeffding's theorem applies to
independent `[0,1]`-valued variables with a common mean. QED.

**C.2 (ceiling).** Let `L` be any (possibly randomised) function of the data such
that `P(theta_new < L) <= alpha` for *every* `Pi` and every `mu`. Let `L_1`
denote its value on the data set in which every prompt of every template is a
success. Then for every `tau` in `(0, 1)`,

    P( L_1 > tau )  <=  alpha / tau^G,

where the probability is over the procedure's internal randomness only. In
particular a deterministic procedure has `L_1 <= alpha^{1/G}`. The bound of C.1
attains this value, so it cannot be improved.

*Proof.* Fix `tau` and let `Pi_tau` make a template perfect (`mu = 1`) with
probability `tau` and hopeless (`mu = 0`) otherwise; then `theta_new = tau`.
Under `Pi_tau` the all-success data set occurs with probability exactly `tau^G`
(every template must be perfect, and a perfect template produces only
successes). Validity gives
`alpha >= P(L > tau) >= P(all-success data and L_1 > tau) = tau^G P(L_1 > tau)`.
For a deterministic procedure the left side is 0 or 1, so `L_1 <= tau` whenever
`tau^G > alpha`; let `tau` decrease to `alpha^{1/G}`. QED.

At `alpha = 0.05`, `alpha^{1/G} ~ 1 - 3.0/G`: with the 15 sentence frames of the
standard IOI data set no assumption-free procedure can certify more than `0.82`
for new frames, and certifying `0.95` needs `G >= 59` templates, however many
prompts are generated from each.

**C.3 (ceiling under search).** Suppose `m` hypotheses are scored on the same
`G` templates and the investigator reports one that is perfect on all of them.
There is a distribution under which (i) every hypothesis has
`theta_new = 1 - eps_m`, where `eps_m = 1 - (1 - 2^{-1/m})^{1/G}`, which is at
least `1 - ((log 2)/m)^{1/G}`, and (ii) with probability exactly 1/2 some
hypothesis is perfect on all `G` templates. Consequently any bound that is valid after
selection must, on that event, report at most `1 - eps_m` for the selected
perfect hypothesis except with probability `alpha`; the union bound
`(alpha/m)^{1/G}` is therefore tight up to the constant inside the logarithm.

*Proof.* Let each hypothesis fail completely on a template with probability
`eps`, independently across hypotheses and templates, and be perfect on it
otherwise. A given hypothesis is perfect on all `G` templates with probability
`q = (1 - eps)^G`, independently across hypotheses, so at least one is with
probability `1 - (1 - q)^m`, which equals 1/2 when `q = 1 - 2^{-1/m}`. Since
`1 - 2^{-1/m} = 1 - exp(-(log 2)/m) <= (log 2)/m`, we get
`(1 - eps_m)^G <= (log 2)/m`, i.e. `eps_m >= 1 - ((log 2)/m)^{1/G}`. Post-selection
validity applied to the rule "report a hypothesis that is perfect on every
template if there is one" gives `P(L(chat) > 1 - eps_m) <= alpha`. QED.

So on the same templates, searching costs `log m / G`: with `G = 30` and
`m = 840`, a circuit that is perfect on every template can be certified at only
`(0.05/840)^{1/30} = 0.72`.

**C.4 (design).** With between-template variance `s_B^2`, within-template
variance `s_W^2`, `G` templates and `k` prompts each,
`Var(thetahat) = s_B^2 / G + s_W^2 / (G k)`. Under a budget
`G (c_T + k c_P)` the variance is minimised at
`k* = sqrt( (c_T / c_P) (s_W^2 / s_B^2) ) = sqrt( (c_T / c_P) (1 - rho) / rho )`,
`rho` the intra-template correlation (Cochran 1977, Sec. 10.6).

---

## Theorem D (identifying the best circuit: an exact confidence set and its sample complexity)

Scores are binary. For an ordered pair `(a, b)` let `W_{ab}` be the number of
instances on which `b` succeeds and `a` fails, `D_{ab} = W_{ab} + W_{ba}`, and

    p(a, b) = P( Binomial(D_{ab}, 1/2) >= W_{ab} )     (= 1 if D_{ab} = 0).

Define `Chat = { a : p(a, b) > alpha / (m - 1) for every b != a }`.

**D.1 (validity).** If `theta(cstar) = max_c theta(c)` then
`P(cstar in Chat) >= 1 - alpha`. With threshold `alpha / (m (m - 1))` instead,
`P(every maximiser is in Chat) >= 1 - alpha`. `Chat` is never empty.

*Proof.* Fix `b != cstar`. Each instance independently falls into one of three
cells: `b` wins (probability `p_{b>cstar}`), `cstar` wins (`p_{cstar>b}`), or tie.
Conditionally on the number `D` of non-ties, the number of `b`-wins is
`Binomial(D, pi)` with `pi = p_{b>cstar} / (p_{b>cstar} + p_{cstar>b}) <= 1/2`
because `theta(cstar) >= theta(b)`. A `Binomial(D, pi)` variable with
`pi <= 1/2` is stochastically smaller than a `Binomial(D, 1/2)` variable, so
`P(p(cstar, b) <= u | D) <= u` for all `u`, and therefore unconditionally.
`cstar` is removed only if `p(cstar, b) <= alpha/(m-1)` for some `b`; a union
bound over the `m - 1` values of `b` gives the first claim, and a union bound
over the at most `m (m - 1)` ordered pairs (maximiser, other) the second. The
hypothesis with the largest sample mean has `W_{ab} <= D_{ab}/2` for every `b`,
so its p-values are at least 1/2 and it is never removed. QED.

**D.2 (sample complexity, upper bound).** Let `c` have gap
`Delta = theta(cstar) - theta(c) > 0` and discordance `d = d(c, cstar)`. Put
`l = log((m - 1)/alpha)` and `L = log(2/beta)`. If

    n  >=  (2 d / Delta^2) ( sqrt(l) + sqrt(L) )^2  +  (2 / Delta) ( sqrt(l L) + 2 L / 3 ),

then `P(c in Chat) <= beta`.

*Proof.* Let `T = W_{c,cstar} - W_{cstar,c}` (wins of `cstar` minus wins of `c`)
and `D = W_{c,cstar} + W_{cstar,c}`. By Hoeffding's inequality for
`Binomial(D, 1/2)`, when `T >= 0`,
`p(c, cstar) <= exp(-2 (W_{c,cstar} - D/2)^2 / D) = exp(-T^2 / (2 D))`, so `c` is
removed whenever `T >= sqrt(2 D l)`. Now `T = sum_i xi_i` with `xi_i` in
`{-1, 0, 1}`, `E xi_i = Delta`, `Var xi_i <= E xi_i^2 = d`, and
`Delta - xi_i <= 2`; `D = sum_i |xi_i|` with `|xi_i|` Bernoulli(`d`). Bernstein's
inequality (sub-gamma form) gives, each with probability at least `1 - beta/2`,

    T >= n Delta - sqrt(2 n d L) - 2 L / 3,        D <= n d + sqrt(2 n d L) + L / 3 <= ( sqrt(n d) + sqrt(L/2) )^2 .

On both events `sqrt(2 D l) <= sqrt(2 n d l) + sqrt(l L)`, so removal is implied by

    n Delta >= sqrt(2 n d) ( sqrt(l) + sqrt(L) ) + sqrt(l L) + 2 L / 3 .

This is a quadratic inequality in `x = sqrt(n)`: `Delta x^2 - u x - kappa >= 0`
with `u = sqrt(2 d)(sqrt(l) + sqrt(L))` and `kappa = sqrt(l L) + 2L/3`. It holds
when `x >= (u + sqrt(u^2 + 4 Delta kappa)) / (2 Delta)`, and since
`(u + sqrt(u^2 + w))^2 <= 4 u^2 + 2 w` this is implied by
`n >= u^2 / Delta^2 + 2 kappa / Delta`, which is the stated condition. QED.

**D.3 (lower bound).** Fix `m >= 2`, `0 < d <= 1/2` and `0 < Delta <= d/2`. There
are distributions `P_1, ..., P_m` on `{0,1}^m` such that under `P_j` hypothesis
`j` is the unique best, every other hypothesis has gap exactly `Delta` to it and
discordance exactly `d` with it, and such that any procedure which, for every
`j`, outputs the singleton `{j}` with `P_j`-probability at least `p0` needs

    n  >=  ( d / (5 Delta^2) ) ( p0 log m - log 2 ).

*Proof.* Let `lambda = 2 d` and `eta = Delta / (2 d) <= 1/4`. Under `P_j` an
instance is *easy* with probability `1 - lambda`, in which case every hypothesis
scores 1, and *hard* otherwise, in which case the scores are independent,
Bernoulli(`1/2 + eta`) for `j` and Bernoulli(`1/2`) for the others. Then
`theta(j) - theta(k) = lambda eta = Delta` and
`d(j, k) = lambda [ (1/2 + eta)/2 + (1/2 - eta)/2 ] = lambda / 2 = d`. By joint
convexity of the relative entropy,
`KL(P_j || P_k) <= lambda [ kl(1/2 + eta || 1/2) + kl(1/2 || 1/2 + eta) ]`.
Using `kl(p || q) <= (p - q)^2 / (q (1 - q))`, the bracket is at most
`4 eta^2 + eta^2 / (1/4 - eta^2) <= (28/3) eta^2 <= 10 eta^2`, so
`KL(P_j || P_k) <= 10 lambda eta^2 = 5 Delta^2 / d`. Turn the procedure into an
estimator `jhat` (the element of the output if it is a singleton, arbitrary
otherwise); it is correct with probability at least `p0` under every `P_j`.
Fano's inequality with `n` i.i.d. observations gives
`p0 <= ( n max_{j,k} KL(P_j || P_k) + log 2 ) / log m`. Rearranging gives the
claim. QED.

**Reading.** Up to constants, pinning down the best of `m` circuits takes
`(d / Delta^2) log m` interventions, where `d` is how often a competitor
*disagrees* with the best circuit and `Delta` how much worse it is. Two regimes:
a competitor that disagrees often (`d` of order 1) needs `log m / Delta^2`, the
classical rate; a competitor that disagrees rarely and loses a fixed fraction of
its disagreements (`Delta = rho d`) needs `log m / (rho^2 d)` -- inversely
proportional to the disagreement rate. Circuits that differ on one prompt in a
hundred cannot be told apart with fewer than hundreds of prompts, no matter how
the analysis is done. This is the statistical counterpart of the computational
hardness results for circuit discovery.

---

## Theorem E (risk-controlling choice of a circuit)

Let `c_1, ..., c_K` be candidates in an order fixed independently of the
certification sample (for instance the nested circuits produced by a discovery
method run on other prompts, largest first). Let `p_k` be a valid p-value for
`H_k : theta(c_k) <= tau` computed from the certification sample -- the exact
binomial tail `P(Binomial(n, tau) >= X_k)` for binary scores. Let
`K0 = max{ k : p_1, ..., p_k <= alpha }` (`0` if `p_1 > alpha`) and report
`c_{K0}` if `K0 >= 1`. Then

    P( K0 >= 1  and  theta(c_{K0}) <= tau )  <=  alpha .

*Proof.* If no `H_k` is true there is nothing to prove. Otherwise let `k0` be the
smallest index of a true null. The event in question requires that some true
null be rejected; every rejected index is at most `K0`, and all of
`p_1, ..., p_{K0}` are `<= alpha`, so in particular `p_{k0} <= alpha`, which has
probability at most `alpha`. (Fixed-sequence testing: Maurer, Hothorn and
Lehmacher 1995; used for risk control by Angelopoulos et al., "Learn then
Test".) QED.

No monotonicity of `theta(c_k)` in `k` is assumed and no correction for `K` is
paid. The same holds for a claim about new templates with `p_k` computed from
the template means (Theorem C.1).

By contrast the usual rule -- report the smallest candidate whose *measured*
faithfulness is at least `tau` -- selects a candidate at the boundary; if some
candidate has `theta` just below `tau`, it is reported with probability close to
one half or more.

---

## Theorem F (necessity relative to a class of alternatives)

Let `c` be a circuit and `A` a finite set of alternatives, both fixed
independently of the sample (for example every circuit obtained from `c` by
deleting component `j` and adding at most `r` other components). Let
`p(a, c)` be the exact paired p-value of Theorem D for
`H_a : theta(a) >= theta(c)`. Then `p_A = max_{a in A} p(a, c)` is a valid
p-value for the union null "some alternative is at least as faithful as `c`":

    P( p_A <= u )  <=  u      whenever some a in A has theta(a) >= theta(c).

*Proof.* Under the union null pick `a0` with `theta(a0) >= theta(c)`. Then
`p_A >= p(a0, c)` and `P(p(a0, c) <= u) <= u` by Theorem D.1's argument.
(Intersection-union test; Berger 1982.) QED.

No multiplicity correction is needed however large `A` is. Rejecting says that
*no* admissible substitution preserves faithfulness: `j` is necessary even when
other components may take over. The alternative attaining the maximum is the
best available substitute; when the test does not reject, it names the
component(s) that can stand in for `j`.

---

## Checks to run before any of this goes into the paper

1. A.1/A.2: simulate the easy/hard family and a nested-circuit family; compare
   the measured optimism with both bounds and with Prop. 1.
2. B: Monte-Carlo coverage of the union and Occam versions at the arg-max;
   compare the certified value with empirical Bernstein and the bootstrap band.
3. C: coverage of C.1 under two-stage sampling, including the adversarial
   two-point mixture; verify that no value above `alpha^{1/G}` is returned for
   all-success data; C.3 by direct simulation.
4. D: coverage of the confidence set with ties and without; the probability
   that a competitor survives as a function of `n Delta^2 / d`; the collapse of
   the curves for different `(d, Delta, m)`; the constant in D.2.
5. E: violation rates of the certified rule and of the naive rule on simulated
   and real nested families.
6. F: size of the test under the union null with one exact tie.
