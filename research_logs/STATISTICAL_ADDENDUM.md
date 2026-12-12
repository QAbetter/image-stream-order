# Supplementary diagnostics: paired admission churn

Added after a pilot on earlier digits data suggested measurable decision churn, before any output from the new MNIST/Fashion-MNIST protocol was inspected by this analyst. This does not alter the four primary contrasts in STATISTICAL_PLAN.md. It is explicitly an exploratory measurement, not a fifth hypothesis test.

For identical image–condition pairs, let A_B and A_I be the two acceptance indicators, D = A_B − A_I, and Y the classifier's error (unchanged across schedules). Within each stream tabulate both admitted, blocked-only, interleaved-only, and neither, as well as errors in each cell. Report the flip fraction E[|D|], the signed coverage change E[D], and signed difference in wrong admissions per arrival E[YD]. The identity

    E[YD] = E[Y] E[D] + Cov(Y,D)

uses population moments within each finite paired stream. Average each term over streams only after computing it, **not** the product of macro means. A nonzero covariance describes whether the schedule's differential admissions concentrate errors beyond its net volume effect; it is not a causal claim about image difficulty. Report |E[D]| averaged over streams to check whether small signed differences arise from cross-stream cancellation. The fixed policy must have zero flips. The random control uses quota ranks by position rather than by underlying ID; it can flip without using any confidence history. The within-block top-k reference is noncausal and can flip because membership changes. Do not interpret either as a pure threshold drift effect.

Verify the contingency table, wrong-admission identities, and consistency with both individual-schedule records. Compute checks on the underlying full-precision rates, retaining all orders. Exploratory tables use descriptive fit-level dispersion only.
