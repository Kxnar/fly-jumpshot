import { makeBrain } from '../src/factory.js';
import { CONTROL_DT } from '../src/config.js';
import { attempt } from './play.js';
import { activity } from './activity.js';
import { court } from './court.js';

const $ = id => document.getElementById(id);
const example = 1649834152; // practice start 12, shared across the learning sequence
const lessons = [
  ['Flail','First flight. The fly has no idea where the ball is.'],
  ['Grab','It can pick up the ball. Now it has to let go.'],
  ['Throw','There’s the throw! A little work on the aim, though.'],
  ['Score','It can sink a basket, but it still misses most of the time.'],
  ['Today','Same fly, same shot, a lot more practice.'],
];

async function json(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Cannot load '+path);
  return response.json();
}

async function boot() {
  const [raw,fly] = await Promise.all([json('brain.json'),json('web/fly.json')]);
  const brain = makeBrain('cns',raw);
  brain.attachTap();
  const canvas = $('court'), scene = court(canvas), lights = activity($('neurons'),brain.brain);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const final = fly.stages.length-1;
  let stage = final, learning = false, paused = motion.matches;
  let frames, index, elapsed, trail, hold, beat = 0;
  let makes = 0, shots = 0, replay = null, last = null, placing = null;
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
    const action = f.made ? 'Basket!' : f.body.holding ? 'Carrying' :
      f.shots ? 'Shot away' : 'Flying';
    text('phase',placing ? 'Set the ball down' : replay ? 'Replay · ½ speed' :
      hold ? (f.made ? 'Swish!' : f.shots ? 'Missed!' : 'No shot') :
      learning ? lessons[stage][0] : 'Free play');
    $('phase').toggleAttribute('data-made',f.made);
    text('action',action);
    text('made',makes);
    text('shots',shots);
    text('basketsLabel',makes===1 ? 'basket' : 'baskets');
    text('shotsLabel',shots===1 ? 'shot' : 'shots');
    $('replay').disabled = !last || !!placing || !!replay;
    $('pause').setAttribute('aria-label',paused ? 'Play' : 'Pause');
    $('pause').querySelector('path').setAttribute('d',paused ? 'M5 2v16l13-8z' : 'M4 3h4v14H4zm8 0h4v14h-4z');
    lights.draw(f.signals);
  }

  function show(clip) {
    frames = clip;
    index = elapsed = hold = 0;
    trail = [];
    status();
  }

  function start(i,seed,spot) {
    replay = null;
    placing = null;
    stage = i;
    $('lesson').textContent = lessons[i][1];
    [...$('stages').children].forEach((btn,j) => btn.setAttribute('aria-pressed',String(i===j)));
    const clip = attempt(brain,fly.stages[i].params,seed,spot);
    // Stop the early examples before the fly leaves the frame or the
    // missed ball rolls off court. Scores always use the full episode.
    const end = [22,62,88][i] ?? clip.length;
    show(clip.slice(0,end));
  }

  function advance() {
    if (hold) {
      if (--hold) return;
      if (replay) {
        ({frames,index,elapsed,trail,hold,paused,beat} = replay);
        replay = null;
        status();
      } else if (learning && stage<final) start(stage+1,example);
      else {
        if (learning) toggleLesson(false);
        start(final,nextSeed());
      }
      return;
    }
    const before = frames[index], f = frames[++index];
    if (f.shots > before.shots) {
      trail = [];
      if (!replay) shots++;
    }
    if (f.shots && !f.body.holding) trail.push(f.ball);
    if (index===frames.length-1) {
      hold = replay ? 10 : 18;
      if (!replay) {
        if (f.made) makes++;
        if (f.shots) last = frames;
      }
    }
    status();
  }

  function draw() {
    const a = frames[index], b = frames[index+1];
    if (!b || paused || placing || motion.matches) {
      scene.draw(a,trail,beat,placing);
    } else {
      const mix = (p,q) => p.map((x,j)=>x+(q[j]-x)*elapsed);
      const body = {...a.body,p:mix(a.body.p,b.body.p)};
      scene.draw({...a,body,ball:mix(a.ball,b.ball)},trail,beat,false);
    }
  }

  function loop(now) {
    request = 0;
    const dt = Math.min(0.1,(now-previous)/1000);
    previous = now;
    if (!paused && !placing) {
      const ticks = dt/CONTROL_DT * (replay ? 0.5 : 1);
      if (!motion.matches) beat += ticks*1.3;
      elapsed += ticks;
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
  function toggleLesson(on) {
    learning = on;
    $('timeline').hidden = !on;
    $('learn').setAttribute('aria-expanded',String(on));
    $('learn').querySelector('span').textContent = on ? 'Free play' : 'Watch it learn';
  }

  lessons.forEach(([name],i) => {
    const button = document.createElement('button');
    const {makes,count} = fly.stages[i];
    button.textContent = name;
    const rate = document.createElement('b');
    rate.textContent = (100*makes/count)+'%';
    button.append(rate);
    button.onclick = () => { start(i,example); play(true); };
    $('stages').append(button);
  });
  $('learn').onclick = () => {
    toggleLesson(!learning);
    start(learning ? 0 : final,example);
    play(true);
  };
  $('pause').onclick = () => play(paused);
  motion.onchange = () => { if (motion.matches) play(false); };
  $('replay').onclick = () => {
    replay = {frames,index,elapsed,trail,hold,paused,beat};
    show(last);
    play(true);
  };

  function place(e) {
    const rect = canvas.getBoundingClientRect();
    const p = scene.spot(e.clientX-rect.left,e.clientY-rect.top);
    placing = p;
    scene.draw({...frames[0],ball:p},[],0,true);
    status();
  }
  function trySpot(p) {
    toggleLesson(false);
    start(final,example,p);
    play(true);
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

  start(final,example);
  play(!paused);
  const observer = new ResizeObserver(() => { scene.fit(); lights.fit(); draw(); status(); });
  observer.observe(canvas);
  observer.observe($('neurons'));
  document.addEventListener('visibilitychange',() => { previous = performance.now(); });
}

boot().catch(error => {
  $('phase').textContent = 'Couldn’t load the fly. Reload to retry.';
  console.error(error);
});
