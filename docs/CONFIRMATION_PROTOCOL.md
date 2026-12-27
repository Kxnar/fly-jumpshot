# Locked hoop-v2 confirmation

Fixed before any confirmation training. The first 45 development runs missed the criterion. Another 18 on seeds 5–7 selected the following recipes. The primary network is the matched MLP because it alone met the development criterion on all three seeds in each method.

## Methods and order

- Use revision `088ae54b23f1c10d1522044a4a7240b52e39c558` for simulation and round-two training settings. The sole extension to the imitation trainer is admitting training seeds 41–50. Record the actual launcher revision, simulator SHA-256 and graph SHA-256 before evaluation. The graph must be `3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0`.
- Pair all ten seeds 41 through 50 across MaleCNS, shuffled (shuffle seed equals training seed) and matched MLP. Complete the 30 primary C runs first. C is PPO from scratch. Secondary D starts from the B1 solver-supervised actor, then uses the same PPO. D uses 128 demonstrations and 11 batches of 24 student episodes labelled by the analytic solver, from training stream index 51,200. Select its initial actor as in round two. D must always be identified as solver-supervised.
- Keep the same 26 observations, five actions, ordinary reward, ordinary starts, 1,600 PPO iterations × 32 episodes, four epochs, batch 256, learning rate 0.003 decaying toward 0.0003, and unchanged round-two defaults. Validate deterministically at initialization and every 20 iterations on 100 starts from 4242. Select most makes, then highest mean return, then earliest. No reselection, reruns or exclusions. Only interrupted jobs may restart identically.
- Run at nice 19 with up to six workers, pausing on benchmark lock contention or low memory. If D is incomplete at 09:00 UK on 27 December 2026, omit D in full before opening the bank. Never evaluate partial arms or replace seeds.

## One evaluation

Freeze the complete set of selected checkpoints with hashes and commit the manifest before opening the bank. Materialize the same 500 starts from 1847362051 once. Evaluate each frozen checkpoint and the deterministic analytic controller once each. Count every assigned start, including failed pickups. Do not tune or reopen this bank. Keep 900001 closed. For independent checks, retain the first ten initial states and replay those saved states separately for C seed 41 in each network, checking decisions and outcomes against the original evaluation without regenerating starts.

## Reporting

- Report every raw count, the arithmetic mean of all ten rates, and how many training seeds reach at least 400/500. Primary endpoint is the proportion of C matched MLP runs reaching that threshold. Report a two-sided 95% Clopper–Pearson interval over ten training seeds, conditional on the common bank.
- The single wiring test is the exact two-sided paired sign-flip test of MaleCNS minus shuffled makes under C. Count all 1,024 sign assignments with absolute mean difference at least as extreme as observed. Report the mean paired difference in percentage points and the untruncated approximate 95% paired Student t interval over training seeds (9 df). Interpret only in this task, at this budget. Describe MaleCNS versus matched MLP without a significance test. Distinguish their parameter counts and architectural constraints.
- The demo uses the lower median of the ten primary C matched MLP checkpoints, sorting by increasing held-out makes and then increasing seed. Show the first successful development start from 4343. It is illustrative and excluded from evaluation.
