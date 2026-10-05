// Minimal perspective renderer on a 2D canvas. No dependencies: the page has
// to stay a static file load, and a fly plus a hoop is not a scene that needs a
// WebGL engine.
//
// World axes match src/sim.js: +x right, +y up, -z toward the hoop.

export function makeCamera() {
  return { ex: [1, 0, 0], ey: [0, 1, 0], ez: [0, 0, 1], pos: [0, 0, 0], f: 1, cx: 0, cy: 0, w: 1, h: 1 };
}

// Chase camera: sits behind and above the fly, looking at a point that leads
// toward whatever the fly is aiming at.
export function chase(cam, fly, yaw, target, w, h) {
  const back = 7.5, up = 2.6;
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  cam.pos[0] = fly[0] - sy * back;
  cam.pos[1] = fly[1] + up;
  cam.pos[2] = fly[2] - cy * back;

  const lx = target[0], ly = target[1], lz = target[2];
  let fx = lx - cam.pos[0], fy = ly - cam.pos[1], fz = lz - cam.pos[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  // right = normalize(cross(worldUp, forward))
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; rz /= rl;
  // up = cross(forward, right)
  const ux = fy * rz - fz * ry;
  const uy = fz * rx - fx * rz;
  const uz = fx * ry - fy * rx;

  cam.ex[0] = rx; cam.ex[1] = ry; cam.ex[2] = rz;
  cam.ey[0] = ux; cam.ey[1] = uy; cam.ey[2] = uz;
  cam.ez[0] = fx; cam.ez[1] = fy; cam.ez[2] = fz;
  cam.w = w; cam.h = h;
  cam.f = 0.9 * h;
  cam.cx = w / 2; cam.cy = h / 2;
}

// Fixed camera from the sideline, for the "watch the whole play" view.
// Wide fixed view from the sideline, framing the hoop at -z together with
// wherever the fly currently is.
export function sideline(cam, focus, w, h) {
  const look = [focus[0] * 0.4, 3.0, (focus[2] - 4) * 0.5];
  cam.pos[0] = 13; cam.pos[1] = 8.0; cam.pos[2] = 3;

  let fz = look[0] - cam.pos[0], fy = look[1] - cam.pos[1], fx = look[2] - cam.pos[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  // right = normalize(cross(worldUp, forward)), worldUp = +Y
  let rx = fz, rz = -fx;
  const rl = Math.hypot(rx, rz) || 1;
  rx /= rl; rz /= rl;

  // up = cross(forward, right)
  const ux = fy * rz - fz * 0;
  const uy = fz * rx - fx * rz;
  const uz = fx * 0 - fy * rx;

  cam.ex[0] = rx; cam.ex[1] = 0; cam.ex[2] = rz;
  cam.ey[0] = ux; cam.ey[1] = uy; cam.ey[2] = uz;
  cam.ez[0] = fx; cam.ez[1] = fy; cam.ez[2] = fz;
  cam.w = w; cam.h = h; cam.f = 0.8 * h; cam.cx = w / 2; cam.cy = h / 2;
}

export function project(cam, p) {
  const dx = p[0] - cam.pos[0], dy = p[1] - cam.pos[1], dz = p[2] - cam.pos[2];
  const z = dx * cam.ez[0] + dy * cam.ez[1] + dz * cam.ez[2];
  if (z < 0.12) return null;
  const x = dx * cam.ex[0] + dy * cam.ex[1] + dz * cam.ex[2];
  const y = dx * cam.ey[0] + dy * cam.ey[1] + dz * cam.ey[2];
  const s = cam.f / z;
  return { x: cam.cx + x * s, y: cam.cy - y * s, z, s };
}

export function line(ctx, cam, a, b, colour, width = 1, dash = null) {
  const pa = project(cam, a), pb = project(cam, b);
  if (!pa || !pb) return;
  ctx.save();
  if (dash) ctx.setLineDash(dash);
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  ctx.lineTo(pb.x, pb.y);
  ctx.stroke();
  ctx.restore();
}

export function circle(ctx, cam, p, r, fill, stroke = null, width = 1.5) {
  const pr = project(cam, p);
  if (!pr) return;
  ctx.beginPath();
  ctx.arc(pr.x, pr.y, Math.max(0.5, r * pr.s), 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

export function polygon(ctx, cam, pts, fill, stroke = null, width = 1.5) {
  const pr = pts.map((p) => project(cam, p));
  if (pr.some((p) => !p)) return;
  ctx.beginPath();
  ctx.moveTo(pr[0].x, pr[0].y);
  for (let i = 1; i < pr.length; i++) ctx.lineTo(pr[i].x, pr[i].y);
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

export function text3d(ctx, cam, p, s, colour = '#cbd5e1', px = 12) {
  const pr = project(cam, p);
  if (!pr) return;
  ctx.fillStyle = colour;
  ctx.font = `${px}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.fillText(s, pr.x, pr.y);
}

// --- scene pieces ------------------------------------------------------------

export function drawGround(ctx, cam, cfg) {
  const g = 26, step = 4;
  ctx.lineWidth = 1;
  for (let x = -g; x <= g; x += step) {
    const c = x === 0 ? 'rgba(120,200,255,0.20)' : 'rgba(148,163,184,0.10)';
    line(ctx, cam, [x, 0, -g], [x, 0, g], c);
  }
  for (let z = -g; z <= g; z += step) {
    const c = z === cfg.HOOP.z ? 'rgba(120,200,255,0.20)' : 'rgba(148,163,184,0.10)';
    line(ctx, cam, [-g, 0, z], [g, 0, z], c);
  }
}

export function drawHoop(ctx, cam, cfg, flash) {
  const h = cfg.HOOP;
  const seg = 40;
  const rim = [];
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2;
    rim.push([h.x + Math.cos(a) * h.r, h.y, h.z + Math.sin(a) * h.r]);
  }
  const rimCol = flash ? '#fbbf24' : '#f97316';
  ctx.save();
  ctx.globalAlpha = 0.85;
  for (let i = 0; i < seg; i++) line(ctx, cam, rim[i], rim[i + 1], rimCol, 3);
  ctx.restore();

  // net
  ctx.save();
  ctx.globalAlpha = 0.28;
  for (let i = 0; i < seg; i += 2) {
    const a = rim[i], b = rim[i + 1];
    line(ctx, cam, a, [a[0] * 0.62, h.y - 0.7, h.z + (a[2] - h.z) * 0.62], 'rgba(226,232,240,0.5)', 1);
    line(ctx, cam, b, [b[0] * 0.62, h.y - 0.7, h.z + (b[2] - h.z) * 0.62], 'rgba(226,232,240,0.5)', 1);
  }
  ctx.restore();

  // backboard
  const bw = h.boardW, bh = h.boardH, bz = h.boardZ;
  polygon(ctx, cam,
    [[h.x - bw, h.y + 0.3, bz], [h.x + bw, h.y + 0.3, bz],
     [h.x + bw, h.y + 0.3 + bh, bz], [h.x - bw, h.y + 0.3 + bh, bz]],
    'rgba(226,232,240,0.13)', 'rgba(226,232,240,0.55)', 2);
  const r = h.r;
  polygon(ctx, cam,
    [[h.x - r, h.y - 0.3, bz - 0.01], [h.x + r, h.y - 0.3, bz - 0.01],
     [h.x + r, h.y + 0.3, bz - 0.01], [h.x - r, h.y + 0.3, bz - 0.01]],
    null, '#ef4444', 2);
  line(ctx, cam, [h.x, 0, bz], [h.x, h.y, bz], 'rgba(226,232,240,0.4)', 2);
}

export function drawBall(ctx, cam, p, spin) {
  circle(ctx, cam, p, 0.42, '#f59e0b', '#fde68a', 2);
  const a = spin;
  const ca = Math.cos(a), sa = Math.sin(a);
  // seam, rotating so the spin is visible
  ctx.save();
  const pr = project(cam, p);
  if (pr) {
    ctx.beginPath();
    ctx.ellipse(pr.x, pr.y, 0.42 * pr.s * Math.abs(ca), 0.42 * pr.s, 0, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(120,53,15,0.65)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.restore();
  void sa;
}

// The fly: body along its own axes, with wings whose beat amplitude tracks the
// current thrust command.
export function drawFly(ctx, cam, fly, yaw, pitch, thrust, holding, t) {
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  const f = [sy * cp, sp, cy * cp];
  const u = [-sy * sp, cp, -cy * sp];
  const rgt = [cy, 0, -sy];

  const nose = [fly[0] + f[0] * 0.34, fly[1] + f[1] * 0.34, fly[2] + f[2] * 0.34];
  const tail = [fly[0] - f[0] * 0.42, fly[1] - f[1] * 0.42, fly[2] - f[2] * 0.42];

  const bodyCol = holding ? '#34d399' : '#e2e8f0';
  line(ctx, cam, tail, nose, bodyCol, 5);
  circle(ctx, cam, nose, 0.09, '#94a3b8');

  // legs, reaching forward/down toward the ball
  const legTip = [fly[0] + f[0] * 0.42, fly[1] - 0.32, fly[2] + f[2] * 0.42];
  line(ctx, cam, [fly[0], fly[1] - 0.05, fly[2]], legTip, holding ? '#34d399' : '#64748b', 2);

  // wings: beat faster and wider the harder the fly is pushing
  const beat = t * (26 + 46 * thrust);
  const amp = 0.22 + 0.5 * thrust;
  for (const s of [-1, 1]) {
    const a = Math.sin(beat) * amp * s;
    const tip = [
      fly[0] + rgt[0] * (0.1 + 0.42 * Math.abs(Math.cos(beat))) * 1.9 + f[0] * 0.05,
      fly[1] + u[1] * (0.1 + a),
      fly[2] + rgt[2] * (0.1 + 0.42 * Math.abs(Math.cos(beat))) * 1.9 + f[2] * 0.05,
    ];
    line(ctx, cam, [fly[0], fly[1], fly[2]], tip, 'rgba(148,197,255,0.55)', 2);
  }
}