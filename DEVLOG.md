# DEVLOG

## T3 Routing model fit

- Added `src/search/structured_routing.py` with `RoutingModel`, `fit_routing_model`, `correct_priors`, `check_normalized` and JSON save and load. Added `scripts/fit_routing_model.py`.
- Priors use add-one smoothing over S, O, A and P. Transitions count consecutive non-`none` gold labels within a dialogue, skip `none`, condition on the current speaker and use add-one smoothing. Rows exist for `Doctor` and `Patient` and for prev in START, S, O, A, P. An unknown speaker at decode time gets a uniform transition.
- Ran `.venv/bin/python scripts/fit_routing_model.py` on `train`: 1201 examples, 5427 non-`none` utterances. Label counts: S 5189, A 112, P 66, O 60.
- Priors: S 0.9556, O 0.0112, A 0.0208, P 0.0123. Priors and every transition row sum to 1.
- Self-transitions, Doctor: S 0.9987, O 0.9062, A 0.9400, P 0.8966. Patient: S 0.9984, O 0.4000, A 0.8571, P 0.8421.
- Of 4407 consecutive non-`none` label pairs in train, 0 change section. This matches the single-section fact in CLAUDE.md. Every off-diagonal transition probability is pure smoothing mass.
- Saved to `results/routing/routing_model.json`.

## T4 Viterbi decoder

- Added `viterbi_route` over states (section, covered subset of O, A, P), 32 states at most. The coverage bonus mu * |C| is added only when choosing the final state. Back-pointers recover the assignment. With `use_transitions=False` the transition term is 0. Added `vote_route`, which assigns every span `argmax_k sum_i log p~(k|s_i)`.
- `tests/test_structured_routing.py`: brute force over all 4^m assignments for m 1 to 6, mu in 0 and 1.5, alpha in 0 and 0.7, transitions on and off, 3 random seeded cases each. Also: uniform transitions with alpha 0 and mu 0 equal greedy for m 1 to 19, vote gives one section to all spans, empty dialogues return [], a hand-counted fit example and a JSON round trip.
- `pytest`: 75 passed. Of those, 56 are in the new file.
