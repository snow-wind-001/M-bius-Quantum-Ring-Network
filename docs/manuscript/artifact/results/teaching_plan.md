# Frozen diagnostic protocol for the second generator

This design fixes the streams and analyses before running the new comparison.
It is an internal design record. There is no external preregistration.

- Use seeds 21001 to 21032, in ascending order. Odd seeds take CDACBDBA,
  even seeds DCBDACAB. Each seed randomizes addresses and rule signs independently
  of the order. Arithmetic uses float64, one BLAS thread.
- Use the exact synthesized signs of two unit-retention, zero-offset six-write
  rings. The generator supplies 12 binary coordinates directly. A/B share a
  singleton at a random first-region coordinate. Assign C and D, in random
  order, a signed singleton and a signed product on a common pair of random
  intervention axes. Choose the singleton from either side with equal probability.
  The old pair of varying axes differs from the new pair on both sides.
- For the old pair and for the new pair, independently reserve 128 of the 1024
  ten-bit nuisance contexts without replacement. Form all four interventions on
  each for testing only. No context used to teach a pair appears in that pair's test.
  Cross-pair overlap is allowed. A/B share their test and C/D share theirs.
- All variants receive 128 complete prior A/B labels and 512 teaching labels in
  eight 64-label phases. A/B use complete quartets throughout. On C/D compare
  (i) 16 complete quartets per phase, four per window, (ii) exactly the same 64
  rows, with one random cell of every context per window and each cell used once,
  (iii) IID rows conditional on exclusion of the held-out contexts, with replacement.
  Shuffle each 16-row batch. No learner sees groups, held-out labels or which axis
  is the singleton. There are no monitors, replay or branch-selection decisions.
- Use three fixed readouts. A/B share the first and C,D have their own, with
  heads updated only when addressed. All methods predict each window before
  feedback, default to +1 on a new key, and record a counterfactual that instead
  uses the old head. Predictions do not change teaching. Strictly positive scores
  predict +1 in fitted heads, including the initial A/B head during warmup.
- All linear learners receive 12 singleton features. Add (i) all 36 products,
  (ii) all except the new target, (iii) six products from a random bijection
  containing the target, (iv) the same bijection with the second indices
  cyclically shifted one place, or (v) none. The feature masks are deliberate
  rule-informed interventions. Use the paper's clipped-residual update with
  threshold 2, weight step 0.48, bias step 0.072 and shrinkage 0.48 x 0.32.
  The MLP maps 12 raw coordinates to 16 ReLU units to one output, Kaiming
  normal hidden weights, all biases and output weights initially zero. Use the
  same clipped residual with a single all-layer SGD step of 0.05 per window,
  no shrinkage. A running signed-correlation control selects the first maximally
  correlated feature in the full dictionary, singletons first. No tuning.
- Primary outcome is the lower of the two axis-wise both-correct fractions on
  the held-out product query after its first 16 labels. Primary contrasts are
  full dictionary under complete vs split and complete vs independent teaching,
  plus aligned vs shifted six-product dictionaries under each schedule.
  Record accuracy, both axes, first-window errors, first passage of the 0.8
  criterion within 64 labels (right-censor failures), pre-return and final
  scores, minimum old accuracy across all 33 checkpoints, and conditional joint
  outcomes. Old retention during new-key updates follows by isolation.
- Use paired data seeds as the statistical units. For descriptive 95% percentile
  intervals, resample 16 seeds with replacement in each order stratum and keep
  all matched arms together. Use 10,000 draws, random seed 21473. Report negative
  results and both orders. This is a controlled diagnostic of supervision and
  features. It cannot rank routing schemes or establish a playing-strength gain.
