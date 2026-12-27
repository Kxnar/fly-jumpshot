# The fly on the court

The selected fly made **456 baskets in 500 fresh starts (91.2%)**. [Every outcome](score.json) is recorded in start order. This is one chosen controller. Other training runs varied widely.

We shortlisted the six MaleCNS runs with at least 80 makes on the original 100 validation starts. On a separate 500 practice starts from 2921081792, C-50 led with 459. This actor learned from scratch with PPO. Its retained checkpoint came from iteration 1,440 (46,080 training episodes).

We tried three ways to adjust that checkpoint. Each of 800 rounds compared the current controller and a small random change on the same 32 new starts. A miss cost 0.4 plus squared distance, a make just squared distance. We used the final crossing offset when available and otherwise the release estimate or a 2 m fallback, capping distance at 2 m. Trial one changed single gains or biases. Trials two and three also tried smaller and larger changes across the network. The wiring stayed fixed. All [practice counts](selection.json) include missed pickups.

The highest practice count across the parent and all 24 snapshots won, with ties going to the first in file order. Trial three at round 300 made 465/500. The four earlier stages in [fly.json](../../web/fly.json) come from reproducing C-50 through iteration 180, checking against the original validation curve every 20 iterations. The viewer uses practice start 12 to illustrate the stages on the same shot.

## Reproduction

Run `node tools/practice.mjs MODE DIRECTORY` in order with modes `screen`, `early`, `polish` (once each with 1, 2 and 3 after the directory), then `select`, using an empty output directory. Use Node v26.14.0 for the original arithmetic.

[Score verification](../../tools/score_fly.mjs) checks the frozen input files and the selected controller hash offline. Only the original scoring invocation used `--score-once`. Count every one of the 500 ordinary hoop-v2 starts, even if the fly never gets the ball.

Multiplying seeds by 3696798301 modulo 2³² gives draw positions because this is the inverse of the generator increment. Six draws per reset put the final bank from 2417760064 at [4289000000, 4289003000). All earlier ranges checked in the verifier end by 4286027296, including the extra 76,800 practice starts from 1908860800, the development set and the reserved ranges. No wraparound or overlap.
