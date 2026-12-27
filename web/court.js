import { HOOP, BALL_R } from '../src/config.js';

const ink = '#202442';
const turn = Math.PI * 2;
const clamp = (x,a,b) => Math.max(a,Math.min(x,b));

export function resize(canvas) {
  const d = Math.min(2,devicePixelRatio);
  canvas.width = Math.round(canvas.clientWidth*d);
  canvas.height = Math.round(canvas.clientHeight*d);
  const g = canvas.getContext('2d');
  g.setTransform(d,0,0,d,0,0);
  return g;
}

function paint(g, fill, stroke, width) {
  if (fill) { g.fillStyle = fill; g.fill(); }
  if (stroke) { g.strokeStyle = stroke; g.lineWidth = width; g.stroke(); }
}
function oval(g,x,y,rx,ry,fill,stroke,width=2,angle=0) {
  g.beginPath();
  g.ellipse(x,y,rx,ry,angle,0,turn);
  paint(g,fill,stroke,width);
}
function path(g,points,color,width=2,fill) {
  g.beginPath();
  for (const [x,y] of points) g.lineTo(x,y);
  if (fill) g.closePath();
  paint(g,fill,color,width);
}

function park(g,w,h) {
  const sky = g.createLinearGradient(0,0,0,h*0.65);
  sky.addColorStop(0,'#7bd5f2');
  sky.addColorStop(1,'#f9f5c8');
  g.fillStyle = sky;
  g.fillRect(0,0,w,h);
  const unit = Math.min(w/800,h/370);
  oval(g,w*0.72,h*0.21,39*unit,39*unit,'#ffe889');
  for (const [x,y,s] of [[0.1,0.22,1],[0.44,0.13,0.7],[0.65,0.29,0.65],[0.98,0.18,1.2]]) {
    for (const [dx,dy,r] of [[-35,0,18],[-6,-10,30],[23,0,21],[41,6,12]]) {
      oval(g,w*x+dx*s*unit,h*y+dy*s*unit,r*s*unit,r*s*unit,'#fffbea');
    }
  }
  // Fixed skyline and park silhouettes. Cache this layer between resizes.
  for (let j=0; j<2; j++) {
    const size = 54*unit;
    for (let i=0; i<w/size+1; i++) {
      const x = size*(i-j*0.65);
      const y = h*(0.29+j*0.09+0.12*Math.sin(i*17+j*3)**2);
      g.fillStyle = j ? '#76b6c0' : '#95cad1';
      g.fillRect(x,y,size-2,h-y);
      g.fillRect(x+size*0.16,y-size*0.13,size*0.4,size*0.15);
      g.fillStyle = '#d8eedb80';
      for (let col=1; col<5; col++) for (let row=1; row<=4; row++) {
        g.fillRect(x+size*col/5-3,y+size*row/5,size*0.1,size*0.1);
      }
    }
  }
  for (let i=0; i<20; i++) {
    const x = i*w/18, y = h*(0.5+0.044*Math.cos(i*17)), r = w/20*(1+0.18*Math.sin(i*19.7));
    oval(g,x,y,r,r*0.98,'#408f79');
    oval(g,x-r*0.15,y-r*0.18,r*0.9,r*0.8,i%2 ? '#67bb82' : '#91cb74');
    path(g,[[x,h*0.7],[x,y],[x-r*0.3,y-r*0.22]],'#33736d',3*unit);
  }
  const edge = h*0.59;
  g.fillStyle = '#368578';
  g.fillRect(0,edge-h*0.052,w,h);
  for (let i=0; i<=8; i++) path(g,[[i*w/8,edge],[i*w/8,h*0.455]],'#2a5c66',3*unit);
  for (const y of [0.46,0.54]) path(g,[[0,h*y],[w,h*y]],'#2a5c66',2*unit);
  for (let i=-1; i<80; i++) for (const dir of [-1,1]) {
    path(g,[[w*i/76,h*0.46],[w*(i/76+dir*0.025),h*0.54]],'#29575e50',1);
  }
  g.fillStyle = '#f3ac70';
  g.fillRect(0,edge,w,h-edge);
  g.fillStyle = '#ce6351';
  g.fillRect(0,edge,w,h*0.023);
  for (let i=0;i<16;i++) {
    path(g,[[i*w/15-w*0.05,edge],[i*w/15+w*0.05,h]],'#de8e5b',1);
  }
  const white = '#fff1cd';
  path(g,[[w*0.98,h*0.92],[w*0.90,h*0.615],[0,h*0.615]],white,3);
  path(g,[[0,h*0.92],[w,h*0.92]],white,3);
  path(g,[[w*0.624,h*0.68],[w*0.917,h*0.68],[w*0.958,h*0.836],[w*0.66,h*0.836]],white,3,'#e77e5d');
  oval(g,w*0.642,h*0.758,w*0.064,h*0.078,null,white,3,-0.07);
  g.beginPath();
  g.ellipse(w*0.85,h*0.76,w*0.39,h*0.138,0,1.65,4.64);
  paint(g,null,white,3);
  oval(g,-0.1*w,h*0.75,w*0.27,h*0.145,'#de7960',white,3);
}

function hoop(g,x,y,u,ground,front,made) {
  const r = 0.95*u;
  const post = x+1.98*u;
  if (!front) {
    oval(g,post,ground,0.9*u,0.18*u,'#7c463957');
    const arm = [[post,ground],[post,y+0.7*u],[x+r,y-0.3*u]];
    path(g,arm,ink,0.34*u);
    path(g,arm,'#516194',0.18*u);
    path(g,[[post,ground],[post,ground-1.7*u]],ink,0.59*u);
    path(g,[[post,ground],[post,ground-1.7*u]],'#4d77c8',0.44*u);
    const board = [[x+0.73*u,y-2.46*u],[x+1.77*u,y-2.13*u],[x+1.77*u,y+0.54*u],[x+0.73*u,y+0.2*u]];
    path(g,board,ink,0.11*u,'#fffbeb');
    path(g,[[x+1.05*u,y-0.97*u],[x+1.46*u,y-0.83*u],[x+1.46*u,y+0.06*u],[x+1.05*u,y-0.08*u]],'#df5334',0.07*u,'#fffbeb');
    oval(g,x,y,r,r*0.21,'#72393565',ink,0.19*u);
    oval(g,x,y,r,r*0.21,null,'#ff6936',0.1*u);
  } else {
    const net = Math.max(1,u*0.048);
    for (let i=-4; i<=4; i++) {
      for (const d of [-1,1]) {
        path(g,[[x+i*r/4,y],[x+(i*0.16+d*0.18)*r,y+0.48*u],[x+i*0.14*r,y+u]],'#fff9db',net);
      }
    }
    g.beginPath();
    g.ellipse(x,y,r,r*0.21,0,0,Math.PI);
    paint(g,null,ink,0.19*u);
    paint(g,null,made ? '#ffeb63' : '#ff6936',0.11*u);
  }
}

function basketball(g,x,y,r,angle) {
  g.save();
  g.translate(x,y);
  g.rotate(angle);
  const line = Math.max(1.4,r*0.105);
  oval(g,0,0,r,r,'#ff772c',ink,line*1.6);
  oval(g,0,0,r*0.48,r,null,ink,line);
  path(g,[[-r,0],[r,0]],ink,line);
  oval(g,-r*0.5,-r*0.44,r*0.17,r*0.26,'#ffd99d',null,0,0.5);
  g.restore();
}

function fly(g,x,y,size,state,beat) {
  g.save();
  g.translate(x,y);
  g.scale(size,size);
  if (Math.cos(state.yaw)>0) g.scale(-1,1);
  g.rotate(-state.pitch*0.45);
  for (let i=-1; i<=1; i++) {
    const l = state.holding ? 0.93 : 0.62;
    path(g,[[i*0.16,0.04],[i*0.31,0.37],[0.09+i*0.45,l],[0.21+i*0.45,l]],ink,0.069);
  }
  oval(g,-0.32,0,0.45,0.29,'#ec9b47',ink,0.076,0.13);
  for (const x of [-0.54,-0.34]) path(g,[[x+0.05,-0.24],[x-0.02,0.21]],ink,0.085);
  for (const s of [-1,1]) {
    g.save();
    g.rotate(0.86+s*0.26+Math.sin(beat)*0.29);
    oval(g,-0.52,0,0.63,0.215,'#e4ffffdf',ink,0.055);
    path(g,[[-0.94,0],[-0.18,0]],'#78b7c6',0.045);
    g.restore();
  }
  oval(g,0,0,0.34,0.37,ink);
  oval(g,0.32,-0.07,0.39,0.39,'#ffd372',ink,0.07);
  path(g,[[0.32,-0.36],[0.42,-0.61],[0.53,-0.66]],ink,0.06);
  oval(g,0.51,-0.11,0.25,0.31,'#fa554d',ink,0.063);
  oval(g,0.56,-0.15,0.12,0.18,ink);
  oval(g,0.595,-0.22,0.053,0.064,'white');
  g.restore();
}

export function court(canvas) {
  const layer = document.createElement('canvas');
  let g,w,h,s,u,vertical;
  function fit() {
    g = resize(canvas);
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    s = w/23.5;
    u = Math.min(h*0.103,s*1.34);
    vertical = Math.min(h*0.096,s*1.74);
    layer.width = canvas.width;
    layer.height = canvas.height;
    const bg = layer.getContext('2d');
    bg.scale(layer.width/w,layer.height/h);
    park(bg,w,h);
    g.lineCap = g.lineJoin = 'round';
  }
  function at([x,y,z]) {
    return [(8-z+0.24*x)*s,h*0.76+x*h*0.044-y*vertical];
  }
  function spot(px,py) {
    const x = clamp((py-h*0.76+BALL_R*vertical)/(h*0.044),-2.6,2.6);
    return [x,BALL_R,clamp(8+0.24*x-px/s,1.2,4)];
  }
  function draw(frame,trail,beat,placing) {
    const {ball,body,made} = frame;
    g.drawImage(layer,0,0,w,h);
    const [hx,hy] = at([HOOP.x,HOOP.y,HOOP.z]);
    hoop(g,hx,hy,u,h*0.76,false,made);
    for (const [x,,z] of [body.p,ball]) {
      oval(g,...at([x,0,z]),u*0.68,u*0.15,'#70363059');
    }
    if (placing) {
      path(g,[[2.6,4],[-2.6,4],[-2.6,1.2],[2.6,1.2]].map(([x,z])=>at([x,0,z])),ink,2,'#fff5ab88');
    }
    for (let i=0;i<trail.length;i++) {
      if (i%2===0) oval(g,...at(trail[i]),Math.max(2.6,u*0.09),Math.max(2.6,u*0.09),'#fff9d4',ink,1);
    }
    fly(g,...at(body.p),Math.max(19,u*0.95),body,beat);
    basketball(g,...at(ball),Math.max(10,u*BALL_R),frame.shots ? frame.k*0.22 : 0.52);
    hoop(g,hx,hy,u,h*0.76,true,made);
    if (made) {
      for (const [dx,dy] of [[-1.2,-0.7],[-0.45,-1.4],[0.3,-0.9]]) {
        const x = hx+dx*u, y = hy+dy*u;
        path(g,[[x,y],[x+dx*u*0.45,y+dy*u*0.45]],ink,u*0.18);
        path(g,[[x,y],[x+dx*u*0.45,y+dy*u*0.45]],'#ffe46a',u*0.1);
      }
    }
  }
  fit();
  return {fit,draw,spot};
}
