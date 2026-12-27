// Counterfactuals for round one's trained policies on their original validation starts.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { makeEnv, makeRng, observe, reset, step } from '../src/sim.js';
import { makeBrain, brainOptions } from '../src/factory.js';
import { ACT, BALL_R, HOOP, EPISODE_STEPS } from '../src/config.js';
import { loadBrainJSON, brainSha256 } from './brainfile.mjs';
import { startSeed } from './evalkit.mjs';
import { decodeObs, makeAnalyticPolicy, releaseVelocity, impulseFromShot, rolloutBall, solveReleaseImpulse } from './analytic_baseline.mjs';

const graph = loadBrainJSON(), rule = 'hoop-v2', options = {rule};
const bank = 4242, n = 100;
const modes = ['base', 'flight', 'timing', 'push', 'timingPush', 'flightTiming', 'teacher'];
const rows = [];
for (const setting of ['A0', 'aggregate']) for (const kind of ['cns','cns-shuffled','mlp-matched']) {
  for (const seed of [2,3,4]) {
    const w = JSON.parse(readFileSync(join(process.argv[2], `${setting}-${seed}-${kind}.json`)));
    assert.equal(w.kind,kind);
    assert.equal(w.seed,seed);
    assert.equal(w.rule,rule);
    assert.equal(w.brainSha256,brainSha256());
    const brain = makeBrain(kind,graph,brainOptions(w));
    const fn = brain.bindParams(Float64Array.from(w.params));
    const env = makeEnv(makeRng(0),rule), a = new Float64Array(ACT), b = new Float64Array(ACT);
    const row = { setting, kind, seed, curve: w.curve.map(p=>p.makes), saturation: [0,0,0,0,0], actions: 0,
      first: 0, firstMade: 0, below: 0, short: 0, long: 0, lateral: 0, speedFix: 0, headingFix: 0,
      speedSum: 0, headingErrorSum: 0, minPush: 0, maxPush: 0, tests: {} };
    const base = [];
    for (const mode of modes) {
      const teacher = makeAnalyticPolicy(options);
      const test = { makes: 0, rescued: 0, lost: 0, releases: 0, pickups: 0 };
      for (let i=0; i<n; i++) {
        reset(env,makeRng(startSeed(bank,i)));
        for (;;) {
          if (env.k < EPISODE_STEPS) {
            const obs = observe(env);
            fn(obs,a);
            if (mode === 'flight' || mode === 'flightTiming' || mode === 'teacher') {
              teacher(obs,b);
              a.set(b.subarray(0,3));
              if (mode === 'teacher') a.set(b);
              else if (mode === 'flightTiming' && env.holding) a[3] = b[3];
            }
            if (env.holding && mode === 'timing') {
              // Release on the first viable decision at the actor's current push.
              const s = decodeObs(obs);
              const v = releaseVelocity(s.flyV,s.f,s.u,impulseFromShot(a[4]));
              a[3] = !env.fromBelow && rolloutBall(s.ball,v,options).scored ? -1 : 1;
            }
            if (env.holding && (mode === 'timingPush' || (mode === 'push' && a[3] < 0))) {
              const s = decodeObs(obs);
              // Don't search distant steps for the joint intervention.
              if (mode === 'timingPush' && obs[3] > 0.7) a[3] = 1;
              else {
                const plan = solveReleaseImpulse(s.ball,s.flyV,s.f,s.u,options);
                if (mode === 'timingPush') a[3] = !env.fromBelow && plan.scored ? -1 : 1;
                if (plan.scored) a[4] = plan.shot;
              }
            }
            if (mode === 'base' && !env.shots) {
              row.actions++;
              for (let j=0;j<ACT;j++) {
                const x = brain.brain && (j===2 || j===4) ? 2*a[j]-1 : a[j];
                if (Math.abs(x)>=0.98) row.saturation[j]++;
              }
            }
          }
          const count = env.shots;
          const done = step(env,a);
          if (mode === 'base' && !count && env.shots) {
            const {position:p,velocity:v,speed} = env.release;
            const dx = HOOP.x-p[0], dz = HOOP.z-p[2], range = Math.hypot(dx,dz);
            const h = Math.hypot(v[0],v[2]);
            const cross = rolloutBall(p,v,options);
            row.first++;
            row.speedSum += speed;
            row.headingErrorSum += Math.abs(Math.atan2(dx*v[2]-dz*v[0],dx*v[0]+dz*v[2]))*180/Math.PI;
            if (a[4]<=0.01) row.minPush++;
            if (a[4]>=0.99) row.maxPush++;
            if (cross.scored && !env.fromBelow) row.firstMade++;
            else {
              if (cross.apex<=HOOP.y) row.below++;
              else if (cross.crossed) {
                const x = cross.cross[0]-HOOP.x, z = cross.cross[2]-HOOP.z;
                if (Math.abs(x*dz-z*dx)/range >= HOOP.r-BALL_R) row.lateral++;
                else if (x*dx+z*dz < 0) row.short++;
                else row.long++;
              }
              // Diagnostic only: rotate or rescale net velocity, no actuator constraints.
              if (!env.fromBelow && rolloutBall(p,[h*dx/range,v[1],h*dz/range],options).scored) row.headingFix++;
              for (let t=25; !env.fromBelow && t<=200; t++) {
                if (rolloutBall(p,v.map(x=>x*t/100),options).scored) { row.speedFix++; break; }
              }
            }
          }
          if (done) break;
        }
        if (mode==='base') base.push(env.scored);
        test.makes += +env.scored;
        test.pickups += +env.pickup;
        test.releases += +(env.shots>0);
        test.rescued += +(!base[i] && env.scored);
        test.lost += +(base[i] && !env.scored);
      }
      row.tests[mode] = test;
    }
    assert.equal(row.tests.base.makes,w.validation.makes);
    assert.equal(row.tests.teacher.makes,n);
    rows.push(row);
    console.error(setting,kind,seed,...modes.map(m=>row.tests[m].makes));
  }
}
console.log(JSON.stringify({bank,n,rows},null,2));
