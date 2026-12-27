import { resize } from './court.js';

// Each light represents one recorded value. Only the connecting lines are
// sampled, from actual sensory, relay and actuator edges.
export function activity(canvas, brain) {
  let g,w,h,groups,links;
  const colors = ['#6ae4fb','#a6f4bc','#ffbe74','#ff8c88'];
  function fit() {
    g = resize(canvas);
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    const compact = w<640;
    const grid = (centre,count,cols,width) => {
      const rows = Math.ceil(count/cols);
      const d = Math.min(w*width/cols,(h-4)/rows);
      return Array.from({length:count},(_,i) => [
        centre*w+(i%cols-(cols-1)*0.5)*d, h/2+(Math.floor(i/cols)-(rows-1)*0.5)*d,
        Math.min(5,d*0.4),
      ]);
    };
    groups = [grid(0.09,26,compact ? 4 : 6,0.15),grid(0.325,256,compact ? 16 : 32,0.235),
      grid(0.645,512,compact ? 26 : 43,0.30),grid(0.91,5,1,0.13)];
    links = [[],[],[]];
    for (let j=0;j<brain.k1;j++) {
      if (brain.wsPtr[j]<brain.wsPtr[j+1]) links[0].push([brain.wsIdx[brain.wsPtr[j]],j]);
      if (brain.ePtr[j]<brain.ePtr[j+1]) links[1].push([j,brain.eJ[brain.ePtr[j]]]);
    }
    brain.acts.forEach((a,k) => a.js.forEach(j => links[2].push([j,k])));
    // Thin out the drawing, keeping all activation values.
    links = links.map(edges => edges.filter((_,i)=>i%Math.ceil(edges.length/36)===0));
  }
  function draw(values) {
    g.clearRect(0,0,w,h);
    links.forEach((edges,k) => {
      g.strokeStyle = colors[k];
      for (const [i,j] of edges) {
        const [x,y] = groups[k][i], [u,v] = groups[k+1][j];
        g.globalAlpha = 0.025+0.19*Math.abs(values[k][i]);
        g.beginPath();
        g.moveTo(x,y);
        g.bezierCurveTo((x+u)/2,y,(x+u)/2,v,u,v);
        g.stroke();
      }
    });
    groups.forEach((cells,k) => {
      g.fillStyle = colors[k];
      cells.forEach(([x,y,r],i) => {
        const level = Math.sqrt(Math.abs(values[k][i]));
        g.globalAlpha = 0.17+0.83*level;
        g.beginPath();
        g.arc(x,y,r*(0.7+0.3*level),0,2*Math.PI);
        g.fill();
      });
    });
    g.globalAlpha = 1;
  }
  fit();
  return {fit,draw};
}
