import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, readFileSync, rmSync, symlinkSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { makeBrain } from '../src/factory.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import { startSeed } from '../tools/evalkit.mjs';
import { attempt } from '../web/play.js';
import { REPO_ROOT, findChromium, launchHeadlessChrome, startStaticServer } from '../tools/capture_demo.mjs';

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

test('the paper runs under a subfolder with reduced motion, touch, keyboard and replay', {
  skip: !findChromium() && 'Chromium unavailable',
},async t => {
  // No resources at the origin root, so absolute requests would fail.
  const root = mkdtempSync(join(homedir(),'.cache','fly-paper-test-'));
  t.after(()=>rmSync(root,{recursive:true,force:true}));
  symlinkSync(REPO_ROOT,join(root,'fly-jumpshot'),'junction');
  const server = await startStaticServer(root,{'/fly-jumpshot/':join(REPO_ROOT,'index.html')});
  t.after(()=>server.close());
  const browser = await launchHeadlessChrome({width:390,height:844});
  t.after(()=>browser.cleanup());
  const c = browser.cdp;
  await c.send('Emulation.setDeviceMetricsOverride',{width:390,height:844,mobile:true,deviceScaleFactor:1});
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
  await c.send('Page.navigate',{url:server.baseUrl+'/fly-jumpshot/'});
  await c.waitForCondition("document.querySelector('#phase')?.textContent==='Stage (e).'");
  const read = expr => c.evalValue(expr);
  assert.equal(await read("pause.textContent"),'Resume');
  assert.equal(await read('document.body.scrollWidth'),390);
  assert.equal(await read("document.fonts.check('16px LM')"),true);
  assert.equal(await read("document.querySelectorAll('figure').length"),3);
  assert.deepEqual(await read("Array.from(stages.children,b=>b.textContent)"),
    ['(a) 0%','(b) 0%','(c) 0%','(d) 18.6%','(e) 93%']);
  const initialPlot = await read('neurons.toDataURL()');
  assert.deepEqual(await read("pause.click(); tick(70); [made.textContent,shots.textContent,phase.textContent]"),['1','1','Basket.']);
  assert.notEqual(await read('neurons.toDataURL()'),initialPlot);
  assert.match(await read('replay.click(); phase.textContent'),/Reproduction/);
  assert.deepEqual(await read("tick(160); [made.textContent,shots.textContent,replay.disabled]"),['1','1',false]);
  assert.equal(await read("learn.click(); tick(56); phase.textContent"),'Stage (b).');
  assert.equal(await read('stages.children[1].click(); tick(141); phase.textContent'),'No release.');
  assert.equal(await read('stages.children[2].click(); tick(130); phase.textContent'),'Miss.');
  assert.equal(await read('stages.children[3].click(); tick(80); phase.textContent'),'Basket.');
  assert.deepEqual(await read('[shots.textContent,made.textContent]'),['5','2']);
  const [x,y] = await read('(() => {const r=court.getBoundingClientRect(); return [r.left+95,r.bottom-55]})()');
  const touch = (type,px) => c.send('Input.dispatchTouchEvent',{type,touchPoints:px ? [{x:px,y}] : []});
  await touch('touchStart',x);
  await touch('touchMove',x+14);
  await c.waitForCondition("phase.textContent==='Positioning the ball.'");
  await touch('touchEnd');
  await c.waitForCondition("phase.textContent==='Stage (e).'");
  const placed = await read('court.focus(); court.toDataURL()');
  await c.send('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowLeft',code:'ArrowLeft'});
  assert.notEqual(await read('court.toDataURL()'),placed);
  assert.deepEqual(browser.consoleErrors,[]);
  assert.deepEqual(browser.pageErrors,[]);
});
