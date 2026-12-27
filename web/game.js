import { makeBrain } from '../src/factory.js';
import { CONTROL_DT } from '../src/config.js';
import { attempt } from './play.js';
import { activity } from './activity.js';
import { court, drawPanel } from './court.js';

const $ = id => document.getElementById(id);
const example = 1649834152; // practice start 12, shared across the learning sequence

async function json(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Cannot load '+path);
  return response.json();
}

async function boot() {
  const [raw,fly] = await Promise.all([
    json('brain.json'),json('web/fly.json'),document.fonts.load('16px LM'),
  ]);
  const brain = makeBrain('cns',raw);
  brain.attachTap();
  const canvas = $('court'), scene = court(canvas), plot = activity($('neurons'));
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const final = fly.stages.length-1;
  const examples = fly.stages.map(s => attempt(brain,s.params,example));
  let paused = motion.matches, sequence = false;
  let frames, activeClip, index, elapsed, trail, hold;
  let makes = 0, attempts = 0, replay = null, last = null, placing = null;
  let previous = performance.now(), request = 0;
  // Cycle through the 500 development starts, six reset draws apiece.
  let playIndex = 12;
  function nextSeed() {
    playIndex = (playIndex+1)%500;
    return (fly.dev+Math.imul(playIndex*6,0x6d2b79f5))>>>0;
  }
  function text(id,value) {
    if ($(id).textContent!==String(value)) $(id).textContent = value;
  }

  function status() {
    const f = frames[index];
    const stage = examples.indexOf(frames);
    if (frames!==activeClip) {
      panels.forEach((btn,j) => btn.setAttribute('aria-pressed',String((stage<0 ? final : stage)===j)));
      activeClip = frames;
    }
    const outcome = f.made ? 'Basket.' : f.shots ? 'Miss.' : 'No release.';
    text('phase',placing ? 'Positioning the ball.' : replay ? 'Reproduction at half speed.' :
      hold ? outcome : stage>=0 ? 'Stage ('+'abcde'[stage]+').' : 'Stage (e).');
    text('made',makes);
    text('shots',attempts);
    text('learn',sequence ? 'Return to (e)' : 'Observe training');
    text('pause',paused ? 'Resume' : 'Pause');
    $('replay').disabled = !last || !!placing || !!replay;
    plot.draw(frames,index);
  }

  function show(clip) {
    frames = clip;
    index = elapsed = hold = 0;
    trail = [clip[0].ball];
    const stage = examples.indexOf(clip);
    status();
  }

  function advance() {
    if (hold) {
      if (--hold) return;
      if (replay) {
        ({frames,index,elapsed,trail,hold,paused} = replay);
        replay = null;
        status();
      } else if (sequence && frames!==examples[final]) {
        show(examples[examples.indexOf(frames)+1]);
      } else {
        sequence = false;
        show(attempt(brain,fly.stages[final].params,nextSeed()));
      }
      return;
    }
    const f = frames[++index];
    trail.push(f.ball);
    if (index===frames.length-1) {
      hold = replay ? 10 : 18;
      if (!replay) {
        attempts++;
        if (f.made) makes++;
        if (f.shots) last = frames;
      }
    }
    status();
  }

  function draw() {
    const a = frames[index], b = frames[index+1];
    const ink = motion.matches ? 0 : Math.floor(index/2);
    if (placing) scene.draw({...frames[0],ball:placing},[],0,true);
    else if (!b || paused || motion.matches) scene.draw(a,trail,ink);
    else {
      const mix = (p,q) => p.map((x,j)=>x+(q[j]-x)*elapsed);
      const body = {...a.body,p:mix(a.body.p,b.body.p)};
      scene.draw({...a,body,ball:mix(a.ball,b.ball)},trail,ink);
    }
  }

  function loop(now) {
    request = 0;
    const dt = Math.max(0,Math.min(0.1,(now-previous)/1000));
    previous = now;
    if (!paused && !placing) {
      elapsed += dt/CONTROL_DT * (replay ? 0.5 : 1);
      while (elapsed>=1) {
        elapsed--;
        advance();
      }
      draw();
      schedule();
    }
  }
  function schedule() {
    if (!request && !paused && !placing) request = requestAnimationFrame(loop);
  }
  function play(on) {
    paused = !on;
    previous = performance.now();
    status();
    draw();
    schedule();
  }
  function start(clip,all=false) {
    replay = placing = null;
    sequence = all;
    show(clip);
    play(true);
  }

  const panels = fly.stages.map(({makes,count},i) => {
    const button = document.createElement('button');
    const image = document.createElement('canvas');
    image.setAttribute('aria-hidden','true');
    const rate = document.createElement('span');
    rate.textContent = '('+'abcde'[i]+') '+(100*makes/count)+'%';
    button.append(image,rate);
    button.onclick = () => {
      start(examples[i]);
      $('apparatus').scrollIntoView({block:'nearest'});
      canvas.focus({preventScroll:true});
    };
    $('stages').append(button);
    return button;
  });
  $('learn').disabled = $('pause').disabled = false;
  $('learn').onclick = () => start(examples[sequence ? final : 0],!sequence);
  $('pause').onclick = () => play(paused);
  motion.onchange = () => { if (motion.matches) play(false); };
  $('replay').onclick = () => {
    replay = {frames,index,elapsed,trail,hold,paused};
    show(last);
    play(true);
  };

  function place(e) {
    const rect = canvas.getBoundingClientRect();
    placing = scene.spot(e.clientX-rect.left,e.clientY-rect.top);
    draw();
    status();
  }
  function trySpot(p) {
    start(attempt(brain,fly.stages[final].params,example,p));
  }
  canvas.onpointerdown = e => {
    if (!e.isPrimary || e.button!==0) return;
    canvas.setPointerCapture(e.pointerId);
    place(e);
  };
  canvas.onpointermove = e => { if (placing && e.isPrimary) place(e); };
  canvas.onpointerup = e => { if (placing && e.isPrimary) trySpot(placing); };
  canvas.onpointercancel = () => { placing = null; play(!paused); };
  canvas.onkeydown = e => {
    const [x,,z] = frames[0].ball;
    if (!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    const dx = Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp');
    const dz = Number(e.key==='ArrowLeft')-Number(e.key==='ArrowRight');
    trySpot([Math.max(-2.6,Math.min(2.6,x+dx*0.4)),frames[0].ball[1],Math.max(1.2,Math.min(4,z+dz*0.4))]);
  };

  show(examples[final]);
  play(!paused);
  const observer = new ResizeObserver(() => {
    scene.fit();
    plot.fit();
    panels.forEach((btn,i) => drawPanel(btn.firstChild,examples[i],i));
    draw();
    status();
  });
  for (const view of [canvas,$('neurons'),$('stages')]) observer.observe(view);
  document.addEventListener('visibilitychange',() => { previous = performance.now(); });
}

boot().catch(error => {
  $('phase').textContent = 'Could not load observations.';
  console.error(error);
});
