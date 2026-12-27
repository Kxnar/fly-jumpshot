import { CONTROL_DT, EPISODE_STEPS } from '../src/config.js';
import { resize } from './court.js';

// One source pixel per signal per decision. Cache the whole trial.
// The vertical cursor follows playback, including during reproduction.
const names = ['Senses','Relays','Descending','Muscles'];
function raster(frames,k) {
  const c = document.createElement('canvas');
  // Passive flight after the buzzer has no further neural observations.
  c.width = Math.min(EPISODE_STEPS,frames.length-1);
  c.height = frames[0].signals[k].length;
  const ctx = c.getContext('2d');
  const pixels = ctx.createImageData(c.width,c.height);
  for (let i=0;i<c.width;i++) {
    const data = frames[i+1].signals[k];
    for (let j=0;j<data.length;j++) {
      const offset = 4*(j*c.width+i);
      const shade = 255*(1-Math.sqrt(Math.abs(data[j])));
      pixels.data.fill(shade,offset,offset+3);
      pixels.data[offset+3] = 255;
    }
  }
  ctx.putImageData(pixels,0,0);
  return c;
}

export function activity(canvas) {
  let g,w,h,source,layers;
  function fit() {
    g = resize(canvas);
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    source = null;
  }
  function draw(frames,index) {
    if (frames!==source) {
      layers = names.map((_,i) => raster(frames,i));
      source = frames;
    }
    const left = 83, width = w-left-9;
    const bottom = h-32, top = 4;
    const bands = [0,0.16,0.46,0.88,1];
    const duration = Math.ceil((frames.length-1)*CONTROL_DT);
    const scale = width/duration;
    const progress = index*CONTROL_DT*scale;
    g.clearRect(0,0,w,h);
    g.font='13px LM, serif';
    g.textAlign='right';
    layers.forEach((layer,i) => {
      const y = top+(bottom-top)*bands[i];
      const height = (bottom-top)*(bands[i+1]-bands[i])-3;
      g.fillText(names[i],left-6,y+height/2+4);
      g.fillStyle='#f4f4f4';
      g.fillRect(left,y,width,height);
      g.fillStyle='black';
      g.drawImage(layer,left,y,layer.width*CONTROL_DT*scale,height);
    });
    g.fillStyle = 'white';
    g.fillRect(left+progress-1,top,4,bottom-top);
    g.fillStyle = 'black';
    g.fillRect(left+progress,top,2,bottom-top);
    g.fillRect(left,bottom,width,1);
    g.textAlign='center';
    for (let t=0;t<=duration;t++) {
      g.fillRect(left+scale*t,bottom,1,4);
      g.fillText(t,left+scale*t,bottom+15);
    }
    g.fillText('Time (s)',left+width/2,h-1);
  }
  fit();
  return {fit,draw};
}
