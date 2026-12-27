import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { makeBrain } from '../src/factory.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import { startSeed } from '../tools/evalkit.mjs';
import { attempt } from '../web/play.js';
import { findChromium, launchHeadlessChrome, startStaticServer } from '../tools/capture_demo.mjs';

const fly = JSON.parse(readFileSync('web/fly.json'));

test('the same practice start shows five stages of the actual fly controller', () => {
  const seed = startSeed(fly.dev,12);
  assert.equal(seed,1649834152);
  const brain = makeBrain('cns',loadBrainJSON());
  const tapped = makeBrain('cns',loadBrainJSON());
  tapped.attachTap();
  for (const [i,s] of fly.stages.entries()) {
    const env = makeEnv(null,'hoop-v2');
    const r = runEpisode(env,brain.bindParams(s.params),makeRng(seed));
    const frames = attempt(tapped,s.params,seed);
    assert.deepEqual([r.pickup,r.shots,r.scored],[i>0,Number(i>=2),i>=3]);
    assert.deepEqual(frames[0].signals.map(x=>x.length),[26,256,512,5]);
    assert.notDeepEqual(frames[0].signals[1],frames[10].signals[1]);
    assert.equal(frames.length,env.k+1);
    assert.equal(frames.at(-1).made,r.scored);
    assert.deepEqual(frames.at(-1).ball,r.scored ? env.crossing.point : env.ball.p);
    assert.deepEqual(frames.at(-1).body.p,env.fly.p);
  }
});

test('the shipped make count and source hashes verify offline', async () => {
  await import('../tools/score_fly.mjs');
});

test('phone viewer pauses for reduced motion, replays without recounting and accepts a touch', {
  skip: !findChromium() && 'Chromium unavailable',
},async t => {
  const server = await startStaticServer();
  t.after(()=>server.close());
  const browser = await launchHeadlessChrome({width:390,height:844});
  t.after(()=>browser.cleanup());
  const c = browser.cdp;
  await c.send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
  await c.send('Emulation.setTouchEmulationEnabled',{enabled:true});
  // Drive the page clock, leaving all simulation code untouched.
  await c.send('Page.addScriptToEvaluateOnNewDocument',{source:`
    let callback;
    window.requestAnimationFrame = f => { callback=f; return 1; };
    window.tick = n => {
      const start = performance.now();
      for (let i=1;i<=n;i++) {
        const f=callback;
        callback=null;
        f?.(start+i*50);
      }
    };
  `});
  await c.send('Page.navigate',{url:server.baseUrl});
  await c.waitForCondition("document.querySelector('#phase')?.textContent==='Free play'");
  const read = expr => c.evalValue(expr);
  assert.equal(await read("pause.getAttribute('aria-label')"),'Play');
  assert.equal(await read('document.body.scrollWidth'),390);
  assert.deepEqual(await read("pause.click(); tick(70); [made.textContent,shots.textContent,phase.textContent]"),['1','1','Swish!']);
  assert.match(await read('replay.click(); phase.textContent'),/Replay/);
  assert.deepEqual(await read("tick(160); [made.textContent,shots.textContent,replay.disabled]"),['1','1',false]);
  assert.equal(await read('learn.click(); stages.children.length'),5);
  assert.equal(await read('stages.children[1].click(); tick(39); action.textContent'),'Carrying');
  assert.equal(await read('stages.children[2].click(); tick(70); action.textContent'),'Shot away');
  assert.equal(await read('stages.children[3].click(); tick(80); phase.textContent'),'Swish!');
  const touch = (type,x) => c.send('Input.dispatchTouchEvent',{type,touchPoints:x ? [{x,y:284}] : []});
  await touch('touchStart',100);
  await touch('touchMove',75);
  assert.equal(await read('phase.textContent'),'Set the ball down');
  await touch('touchEnd');
  assert.deepEqual(await read('[phase.textContent,timeline.hidden]'),['Free play',true]);
  assert.deepEqual(browser.consoleErrors,[]);
  assert.deepEqual(browser.pageErrors,[]);
});
