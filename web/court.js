import { BALL_R, HOOP } from '../src/config.js';

export function resize(canvas) {
  const d = Math.min(3,window.devicePixelRatio);
  canvas.width = Math.round(canvas.clientWidth*d);
  canvas.height = Math.round(canvas.clientHeight*d);
  const g = canvas.getContext('2d');
  g.setTransform(d,0,0,d,0,0);
  return g;
}

function line(g,points,width=1) {
  g.beginPath();
  for (const [x,y] of points) g.lineTo(x,y);
  g.lineWidth = width;
  g.stroke();
}

// Pen noise is local to the drawing. Nothing here advances the reset stream.
function pen(g,frame) {
  let n = 19+frame;
  const wobble = () => {
    n = (Math.imul(1664525,n)+1013904223)>>>0;
    return n/2147483648-1;
  };
  function stroke(points,width=1.6,shake=1,fill=false) {
    g.beginPath();
    for (const [x,y] of points) g.lineTo(x+wobble()*shake,y+wobble()*shake);
    if (fill) {
      g.fillStyle = 'white';
      g.fill();
      g.fillStyle = 'black';
    }
    g.lineWidth = width;
    g.stroke();
  }
  function loop(x,y,a,b,width,shake=0.7,fill=true) {
    const points = [];
    for (let t=0;t<7;t+=0.29) points.push([x+a*Math.cos(t),y+b*Math.sin(t)]);
    stroke(points,width,shake,fill);
  }
  return {stroke,loop,wobble};
}

function fly(g,x,y,u,frame,pose) {
  g.save();
  g.translate(x,y);
  const scale = u/40;
  g.scale(Math.cos(pose.yaw)>0 ? -scale : scale,scale);
  g.rotate(-pose.pitch*0.23);
  g.lineCap = 'round';
  g.lineJoin = 'round';
  const {stroke,loop,wobble} = pen(g,frame);
  // The legs were drawn individually.
  for (const leg of [
    [[-21,3],[-39,8],[-34,22],[-43,19]],
    [[-14,6],[-24,24],[-17,32],[-25,31]],
    [[-7,9],[-8,17],[-12,28]],
    [[0,9],[7,19],[2,28],[11,29]],
    [[6,6],[23,12],[20,23],[31,17]],
    [[7,1],[33,4],[39,15]],
  ]) stroke(leg,1.7,1.9);
  const flap = 6*Math.sin(frame*2.1);
  stroke([[-7,-7],[-19,-33],[-31,-41+flap],[-41,-39+flap],[-42,-31],[-35,-24],[-13,-10]],1.5,1.5);
  stroke([[-10,-8],[-4,-34-flap],[3,-44-flap],[6,-42-flap],[10,-30],[4,-14],[-2,-6]],1.7,1.5);
  stroke([[-29,-32],[-11,-11],[-23,-18]],0.9);
  stroke([[-30,-3],[-19,-12],[-9,-10],[1,-14],[16,-9],[17,3],[8,11],
    [-3,8],[-18,12],[-29,7],[-33,1],[-29,-5]],2.1,1.6,true);
  for (let i=0;i<10;i++) {
    const a = -28+i*3;
    stroke([[a,4],[a+5+wobble()*2,-8],[a+2,6]],1.2,2.7);
  }
  stroke([[10,-15],[5,-31],[10,-34]],1.4,1.5);
  stroke([[16,-13],[27,-28],[34,-22]],1.6,1.3);
  loop(17,-3,11,12,1.8,1.4);
  loop(12,-10,9.4,12.5,1.6);
  loop(26,-5,5.7,6.5,1.5);
  stroke([[8,-15],[8.3,-15.5]],3.4,0.2);
  stroke([[28,-2],[28.3,-2]],2.7,0.2);
  stroke([[19,3],[32,9],[31,13]],1.6);
  g.restore();
}

function ball(g,x,y,r,frame) {
  const {loop,stroke} = pen(g,frame+52);
  loop(x,y,r,r*0.96,1.6,r*0.085);
  loop(x+0.4,y-0.6,r*0.93,r*1.04,0.85,r*0.1,false);
  stroke([[x-r,y+1],[x,y-r*0.2],[x+r,y]],1.2,0.55);
  stroke([[x-2,y-r],[x+0.23*r,y-0.45*r],[x+0.29*r,y+r*0.37],[x-1,y+r]],1.2,0.65);
}

function ring(g,x,y,r) {
  const {loop,stroke} = pen(g,47);
  loop(x,y,r,0.12*r,1.45,0.85,false);
  stroke([[x+r*0.9,y],[x+r*1.23,y-2],[x+r*1.26,y-r*1.31]],1.6);
  stroke([[x+r*1.24,y-r*0.9],[x+r*1.22,y+0.49*r]],1.4);
  for (let i=-2;i<=2;i++) {
    stroke([[x+r*i*0.42,y+3],[x+r*(i*0.37+0.12),y+r*0.48],[x+r*i*0.33,y+r*0.8]],0.85);
  }
  stroke([[x-r*0.73,y+r*0.42],[x,y+r*0.5],[x+r*0.7,y+r*0.47]],0.85);
}

// The lateral view drops depth. s = 8 - z puts the hoop at 20 m.
function projection(g,mini) {
  const w = g.canvas.clientWidth, h = g.canvas.clientHeight;
  const narrow = w<480;
  const left = mini ? 3 : narrow ? 34 : 46;
  const bottom = h-(mini ? 6 : 39);
  const dx = (w-left-6)/26, dy = (bottom-(mini ? 6 : 14))/6;
  const x = s => left+s*dx, y = height => bottom-height*dy;
  const point = ([,height,z]) => [x(8-z),y(height)];
  const size = mini ? Math.min(w*0.094,15) : Math.min(50,w*0.084);
  const radius = Math.max(mini ? 3.5 : 8,BALL_R*dx);
  const hoop = [x(8-HOOP.z),y(HOOP.y)];
  function axes() {
    g.font = (narrow ? 12 : 14)+'px LM, serif';
    line(g,[[left,y(6)],[left,bottom],[x(26),bottom]]);
    g.textAlign = 'center';
    for (let i=0;i<=24;i+=narrow ? 4 : 2) {
      line(g,[[x(i),bottom],[x(i),bottom+4]]);
      g.fillText(i,x(i),bottom+17);
    }
    g.fillText('Longitudinal position (m)',x(13),h-2);
    g.save();
    g.translate(narrow ? 10 : 13,y(3));
    g.rotate(-Math.PI/2);
    g.fillText('Height (m)',0,0);
    g.restore();
    g.textAlign = 'right';
    for (let i=0;i<=6;i++) {
      line(g,[[left-4,y(i)],[left,y(i)]]);
      g.fillText(i,left-7,y(i)+4);
    }
  }
  function label(name,px,py,ox,oy) {
    const sign = Math.sign(ox);
    g.textAlign = sign===1 ? 'left' : 'right';
    g.font = (narrow ? 13 : 16)+'px LM, serif';
    g.fillText(name,px+ox,py+oy+4);
    line(g,[[px+ox-3*sign,py+oy],[px,py]],0.75);
  }
  function paint(f,trail,ink,placing) {
    const [bx,by] = point(f.ball), [fx,fy] = point(f.body.p);
    const [hx,hy] = hoop;
    g.fillStyle='white';
    g.fillRect(0,0,w,h);
    g.fillStyle='black';
    if (mini) line(g,[[left,bottom],[w-1,bottom]],0.7);
    else axes();
    g.save();
    g.beginPath();
    g.rect(left+1,0,w-left-1,bottom+1);
    g.clip();
    if (placing) {
      g.fillStyle='#eee';
      g.fillRect(x(4),y(1),dx*2.8,dy);
      g.fillStyle='black';
    }
    g.setLineDash(mini ? [2,2] : [5,4]);
    if (trail.length) line(g,[...trail.map(point),[bx,by]],mini ? 0.8 : 1.25);
    g.setLineDash([]);
    if (mini) {
      line(g,[[hx-6,hy],[hx+6,hy],[hx+6,hy-7]],1);
      line(g,[[hx-5,hy],[hx-3,hy+5],[hx+3,hy+5],[hx+5,hy]],0.75);
    } else ring(g,hx,hy,Math.max(15,dx*HOOP.r));
    // The model has no individual leg coordinates. Place the end of the
    // sketch at the simulated position so the legs clear the floor.
    const bodyY = fy-0.78*size;
    fly(g,fx,bodyY,size,ink,f.body);
    ball(g,bx,by,radius,ink);
    g.restore();
    if (mini) return;
    const lead = narrow ? 23 : 45;
    const direction = fx < x(10) ? 1 : -1;
    const together = Math.abs(bx-fx)<size*1.65 && Math.abs(by-bodyY)<size*1.7;
    if (fx>left+2 && fx<w-6 && !together) {
      const side = f.shots && fy>y(1) && fx<x(21) ? 1 : direction;
      label('fly',fx+size*side,bodyY-size*0.22,side*lead,-lead*0.46);
    }
    if (bx>left && bx<w-3) {
      const side = bx>x(13) ? -1 : 1;
      const name = placing ? 'depth '+f.ball[0].toFixed(1)+' m' : f.made ? 'ball (basket)' : together ? 'fly and ball' : 'ball';
      if (together && !placing) label(name,fx+size*side,bodyY,side*lead,-lead*0.8);
      else label(name,bx+side*radius*0.78,by-radius*0.87,side*lead,-lead);
    }
    label('hoop',hx+dx*0.4,hy-7,narrow ? 6 : 12,-lead*1.14);
    const ground = fx<x(10) ? 13 : 1;
    label('ground',x(ground),bottom-2,lead*0.4,-lead*1.4);
  }
  function spot(px,py) {
    return [Math.max(-2.6,Math.min(2.6,(py-y(BALL_R))*5/h)), BALL_R,
      Math.max(1.2,Math.min(4,8-(px-left)/dx))];
  }
  return {paint,spot};
}

export function drawPanel(canvas,clip,i) {
  const k = [9,40,72,74,68][i];
  projection(resize(canvas),true).paint(clip[k],clip.slice(0,k).map(f=>f.ball),0,false);
}

export function court(canvas) {
  let plot;
  function fit() { plot = projection(resize(canvas),false); }
  fit();
  return {fit,draw:(...args)=>plot.paint(...args),spot:(...args)=>plot.spot(...args)};
}
