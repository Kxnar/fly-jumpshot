# Corrected carry physics

`--rule hoop-v2` is a separate simulator version. The published results use `hoop`. Keep that setting for historical weights. Neither the vertical `legacy` task nor the archived `hoop` task uses the new constraints.

## What failed

`node tools/hoop_diagnosis.mjs` replays all fifteen archived networks on the first 100 development starts from 4343. The [measurements](../results/grounded/archive-diagnosis.json) include every policy. Of the six that scored zero in the original experiment, two never picked up the ball in these replays. Four picked it up but every first shot fell short of rim height before the first bounce or re-grab.

| Policy | Pickups | First releases | Mean fly height at release | Mean push command after clamping |
|---|---:|---:|---:|---:|
| MaleCNS 25 | 0 | 0 | — | — |
| Shuffled 23 | 100 | 100 | 0.64 m | 0.068 |
| Matched MLP 21 | 99 | 99 | 1.88 m | 0.000 |
| Matched MLP 22 | 100 | 100 | 2.08 m | 0.785 |
| Matched MLP 23 | 99 | 97 | 0.18 m | 0.000 |
| Matched MLP 24 | 0 | 0 | — | — |

Shuffled 23 and MLP 23 spent 47% and 59% of their pre-release carrying decisions below 0.6 m. MLP 22 pushed hard but averaged an apex of 2.70 m. A single floor-skimming explanation misses most failures.

## Physics audit

I inspected broadcast replay frames around pickup, release and flight on development start 4343 for the highest-scoring archived policy of each kind. MaleCNS 24 carried along the floor and missed on that start. Shuffled 25 and matched MLP 25 rose above the rim and dropped the ball in. Over the 100 starts, all first releases by MaleCNS 24 began with the ball centre below ground. Its mean push was 0.992. The floor exploit occurred in successful policies too.

Across all 1,500 episodes the largest instantaneous catch displacement was 0.920 m. The largest jump in ball kinetic plus gravitational potential energy at pickup was 2.18 J per kg of fly mass, using the existing recoil coefficient of 0.06 as the mass ratio. The old grip snapped the ball to an offset and copied the fly's velocity without slowing the fly down. Maximum observed fly and ball speeds were 11.49 and 14.99 m/s respectively, including the release velocity for the ball. These are sampled speeds in a scaled simulation. The audit found 35 upward crossings with the centre inside the rim radius. One was followed by a make on the same possession (shuffled 22).

## Changes and checks

1. Catch at the actual offset within grab range. At pickup the two velocities become their mass-weighted average, conserving linear momentum and dissipating relative kinetic energy. The grip holds that world-space offset through turns. A rotating rigid body or articulated legs would require a different model.
2. During all six fly substeps the floor supports the pair. At contact, stop downward motion. Free flight also clamps height before storing a coordinate. The release starts at the current ball centre with current carrier velocity plus the existing impulse. This removes the old one-decision lag. The fly's thrust and drag model is unchanged and does not include an extra load while carrying.
3. Mark a possession ineligible if the centre crosses up inside the ring radius during carry or flight. A new pickup resets eligibility. A valid make still requires a downward crossing with centre offset below 0.53 m. The rim and board have no collision response, so this rule prevents scoring through the underside without physically blocking the ball.

`node --test test/grounded.test.mjs` checks every ball height write across 600 episodes. Those include 350 ordinary starts and 250 forced pickup cases to exercise otherwise untrained controllers. It covers all four network kinds, random actions and the analytic controller. The test also checks catch energy, launch velocity, floor contact and the archived rule.

`node tools/analytic_baseline.mjs --rule hoop-v2 --seed 4343 --episodes 500` made **500/500** on development starts with the original controller gains, one release per start. The analytic solver checks the same upward restriction in its planned free flight. It does not observe the simulator's possession history.
