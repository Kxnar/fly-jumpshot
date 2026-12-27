// Minimal perspective renderer on a 2D canvas. No dependencies: the page has
// to stay a static file load, and a fly plus a hoop is not a scene that needs a
// WebGL engine.
//
// World axes match src/sim.js: +x right, +y up, -z toward the hoop.

export function makeCamera() {
  return { ex: [1, 0, 0], ey: [0, 1, 0], ez: [0, 0, 1], pos: [0, 0, 0], f: 1, cx: 0, cy: 0, w: 1, h: 1 };
}

// Orthonormal look-at camera with worldUp = +Y, right-handed screen frame
// (+ex right, +ey up, +ez forward into the scene).
function lookAt(cam, pos, look, w, h, f) {
  cam.pos[0] = pos[0]; cam.pos[1] = pos[1]; cam.pos[2] = pos[2];

  let fx = look[0] - pos[0], fy = look[1] - pos[1], fz = look[2] - pos[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  // right = normalize(cross(forward, worldUp)) = normalize(-fz, 0, fx)
  let rx = -fz, rz = fx;
  const rl = Math.hypot(rx, rz);
  if (rl < 1e-6) { rx = 1; rz = 0; }
  else { rx /= rl; rz /= rl; }

  // up = cross(right, forward) -> guaranteed +Y hemisphere (uy = rz*fx - rx*fz > 0)
  const ux = -rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy;

  cam.ex[0] = rx; cam.ex[1] = 0; cam.ex[2] = rz;
  cam.ey[0] = ux; cam.ey[1] = uy; cam.ey[2] = uz;
  cam.ez[0] = fx; cam.ez[1] = fy; cam.ez[2] = fz;
  cam.w = w; cam.h = h;
  cam.f = f;
  cam.cx = w / 2; cam.cy = h / 2;
}

// Chase camera: sits behind and above the fly, looking toward the active target.
export function chase(cam, fly, yaw, target, w, h) {
  const back = 7.5, up = 2.6;
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const pos = [fly[0] - sy * back, fly[1] + up, fly[2] - cy * back];
  lookAt(cam, pos, target, w, h, Math.min(0.9 * h, 0.68 * w));
}

// Fixed camera from the sideline, for watching the whole horizontal play.
export function sideline(cam, focus, w, h) {
  const pos = [16.5, 6.2, -3.5];
  const look = [focus[0] * 0.25, 3.0, -4.5 + focus[2] * 0.15];
  lookAt(cam, pos, look, w, h, Math.min(0.84 * h, 0.56 * w));
}

// Broadcast / Hero three-quarter court view: frames both the fly at the release
// station AND the full hoop, backboard, and net cleanly without clipping.
export function broadcast(cam, focus, w, h) {
  const pos = [11.6, 5.4, 5.0];
  const look = [focus[0] * 0.22, 3.05, -5.6 + focus[2] * 0.14];
  lookAt(cam, pos, look, w, h, Math.min(0.92 * h, 0.68 * w));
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
  const g = 24, step = 4;
  ctx.lineWidth = 1;
  for (let x = -g; x <= g; x += step) {
    const c = x === 0 ? 'rgba(56,189,248,0.22)' : 'rgba(148,163,184,0.10)';
    line(ctx, cam, [x, 0, -g], [x, 0, g], c);
  }
  for (let z = -g; z <= g; z += step) {
    const c = z === cfg.HOOP.z ? 'rgba(56,189,248,0.22)' : 'rgba(148,163,184,0.10)';
    line(ctx, cam, [-g, 0, z], [g, 0, z], c);
  }

  // Shot-line arc on the court floor marking SHOT_MIN_DIST from the hoop.
  const h = cfg.HOOP;
  const r = cfg.SHOT_MIN_DIST || 4.0;
  const seg = 28;
  for (let i = 0; i < seg; i++) {
    const a0 = (i / seg) * Math.PI;
    const a1 = ((i + 1) / seg) * Math.PI;
    line(
      ctx, cam,
      [h.x + Math.cos(a0) * r, 0.02, h.z + Math.sin(a0) * r],
      [h.x + Math.cos(a1) * r, 0.02, h.z + Math.sin(a1) * r],
      'rgba(251,191,36,0.28)', 1.5, [5, 5],
    );
  }
}

export function drawShadow(ctx, cam, p, r = 0.45) {
  const pr = project(cam, [p[0], 0.02, p[2]]);
  if (!pr) return;
  const hFade = Math.max(0.12, 1 - Math.max(0, p[1]) / 12);
  const rad = Math.max(1.5, r * pr.s * (0.65 + 0.35 * hFade));
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(pr.x, pr.y, rad, rad * 0.45, 0, 0, Math.PI * 2);
  ctx.fillStyle = `rgba(2, 6, 23, ${(0.45 * hFade).toFixed(3)})`;
  ctx.fill();
  ctx.restore();
}

export function drawBallTrail(ctx, cam, trail, swish = 0) {
  if (!trail || trail.length < 2) return;
  const n = trail.length;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Outer warm glow pass
  for (let i = 1; i < n; i++) {
    const pa = project(cam, trail[i - 1]);
    const pb = project(cam, trail[i]);
    if (!pa || !pb) continue;
    const frac = i / (n - 1);
    const alpha = Math.pow(frac, 1.15) * (0.38 + 0.22 * swish);
    ctx.strokeStyle = `rgba(251, 146, 60, ${alpha.toFixed(3)})`;
    ctx.lineWidth = 4 + frac * 8;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }

  // Crisp core orange-amber arc
  for (let i = 1; i < n; i++) {
    const pa = project(cam, trail[i - 1]);
    const pb = project(cam, trail[i]);
    if (!pa || !pb) continue;
    const frac = i / (n - 1);
    const alpha = (0.25 + 0.75 * frac) * (0.9 + 0.1 * swish);
    const g = Math.round(155 + frac * 85);
    const b = Math.round(35 + frac * 80);
    ctx.strokeStyle = `rgba(255, ${g}, ${b}, ${alpha.toFixed(3)})`;
    ctx.lineWidth = 1.6 + frac * 3.2;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }
  ctx.restore();
}

export function drawLegacyTarget(ctx, cam, cfg, flash) {
  const h = cfg.HOOP;
  const r = h.r + 0.3 * cfg.BALL_R;
  const ring = Array.from({ length: 48 }, (_, i) => {
    const a = i * Math.PI / 24;
    return [h.x + r * Math.cos(a), h.y + r * Math.sin(a), h.z];
  });
  polygon(ctx, cam, ring, 'rgba(56,189,248,0.14)', flash ? '#fef08a' : '#38bdf8', 3);
  line(ctx, cam, [h.x, 0, h.z], [h.x, h.y - r, h.z], 'rgba(226,232,240,0.45)', 3);
}

export function drawHoop(ctx, cam, cfg, flash, swish = 0) {
  const h = cfg.HOOP;
  const seg = 40;
  const rim = [];
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2;
    rim.push([h.x + Math.cos(a) * h.r, h.y, h.z + Math.sin(a) * h.r]);
  }

  // Backboard (drawn behind rim)
  const bw = h.boardW, bh = h.boardH, bz = Math.min(h.boardZ, h.z - h.r - 0.08);
  polygon(ctx, cam,
    [[h.x - bw, h.y + 0.3, bz], [h.x + bw, h.y + 0.3, bz],
     [h.x + bw, h.y + 0.3 + bh, bz], [h.x - bw, h.y + 0.3 + bh, bz]],
    'rgba(226,232,240,0.14)', 'rgba(226,232,240,0.62)', 2);
  const r = h.r;
  polygon(ctx, cam,
    [[h.x - r, h.y - 0.3, bz + 0.01], [h.x + r, h.y - 0.3, bz + 0.01],
     [h.x + r, h.y + 0.3, bz + 0.01], [h.x - r, h.y + 0.3, bz + 0.01]],
    null, '#ef4444', 2);
  line(ctx, cam, [h.x, 0, bz], [h.x, h.y + 0.3, bz], 'rgba(226,232,240,0.45)', 3);

  // Net strands + mid ring (brightens on swish)
  const netAlpha = Math.min(0.95, 0.36 + 0.55 * swish);
  const netCol = swish > 0.02
    ? `rgba(253, 230, 138, ${netAlpha.toFixed(3)})`
    : `rgba(226, 232, 240, ${netAlpha.toFixed(3)})`;
  ctx.save();
  for (let i = 0; i < seg; i += 2) {
    const a = rim[i], b = rim[i + 1];
    const botA = [h.x + (a[0] - h.x) * 0.58, h.y - 0.82, h.z + (a[2] - h.z) * 0.58];
    const botB = [h.x + (b[0] - h.x) * 0.58, h.y - 0.82, h.z + (b[2] - h.z) * 0.58];
    line(ctx, cam, a, botA, netCol, swish > 0.02 ? 1.5 : 1);
    line(ctx, cam, b, botB, netCol, swish > 0.02 ? 1.5 : 1);
    const midA = [h.x + (a[0] - h.x) * 0.78, h.y - 0.42, h.z + (a[2] - h.z) * 0.78];
    const midNext = rim[(i + 2) % seg];
    const midB = [h.x + (midNext[0] - h.x) * 0.78, h.y - 0.42, h.z + (midNext[2] - h.z) * 0.78];
    line(ctx, cam, midA, midB, netCol, 1);
  }
  ctx.restore();

  // Golden rim glow + expanding celebratory swish ring
  const glow = Math.max(flash ? 0.65 : 0, swish);
  if (glow > 0.02) {
    ctx.save();
    for (let i = 0; i < seg; i++) {
      line(ctx, cam, rim[i], rim[i + 1], `rgba(253, 224, 71, ${(glow * 0.52).toFixed(3)})`, 9);
    }
    const expand = 1 + (1 - swish) * 1.25;
    const ringAlpha = Math.max(0, swish * 0.9);
    if (ringAlpha > 0.02) {
      const ringPts = [];
      for (let i = 0; i <= seg; i++) {
        const a = (i / seg) * Math.PI * 2;
        ringPts.push([h.x + Math.cos(a) * h.r * expand, h.y + (1 - swish) * 0.2, h.z + Math.sin(a) * h.r * expand]);
      }
      for (let i = 0; i < seg; i++) {
        line(ctx, cam, ringPts[i], ringPts[i + 1], `rgba(254, 240, 138, ${ringAlpha.toFixed(3)})`, 2.5);
      }
    }
    ctx.restore();
  }

  // Rim
  const rimCol = glow > 0.02 ? '#fef08a' : '#f97316';
  ctx.save();
  ctx.globalAlpha = 0.92;
  for (let i = 0; i < seg; i++) line(ctx, cam, rim[i], rim[i + 1], rimCol, glow > 0.02 ? 4 : 3.2);
  ctx.restore();
}

export function drawBall(ctx, cam, p, spin) {
  drawShadow(ctx, cam, p, 0.48);
  circle(ctx, cam, p, 0.42, '#f59e0b', '#fde68a', 2);
  const ca = Math.cos(spin);
  ctx.save();
  const pr = project(cam, p);
  if (pr) {
    ctx.beginPath();
    ctx.ellipse(pr.x, pr.y, Math.max(0.5, 0.42 * pr.s * Math.abs(ca)), Math.max(0.5, 0.42 * pr.s), 0, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(120,53,15,0.68)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.restore();
}

// The fly: body along its own axes, with wings whose beat amplitude tracks the
// current thrust command.
export function drawFly(ctx, cam, fly, yaw, pitch, thrust, holding, t) {
  drawShadow(ctx, cam, fly, 0.42);
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  const f = [sy * cp, sp, cy * cp];
  const u = [-sy * sp, cp, -cy * sp];
  const rgt = [cy, 0, -sy];

  const nose = [fly[0] + f[0] * 0.36, fly[1] + f[1] * 0.36, fly[2] + f[2] * 0.36];
  const tail = [fly[0] - f[0] * 0.44, fly[1] - f[1] * 0.44, fly[2] - f[2] * 0.44];

  const bodyCol = holding ? '#34d399' : '#e2e8f0';
  line(ctx, cam, tail, nose, bodyCol, 5.5);
  circle(ctx, cam, nose, 0.11, '#94a3b8');

  // legs, reaching forward/down toward the ball
  const legTip = [fly[0] + f[0] * 0.44, fly[1] - 0.34, fly[2] + f[2] * 0.44];
  line(ctx, cam, [fly[0], fly[1] - 0.05, fly[2]], legTip, holding ? '#34d399' : '#64748b', 2.2);

  // wings: beat faster and wider the harder the fly is pushing
  const beat = t * (26 + 46 * thrust);
  const amp = 0.22 + 0.5 * thrust;
  for (const s of [-1, 1]) {
    const a = Math.sin(beat) * amp * s;
    const span = (0.1 + 0.42 * Math.abs(Math.cos(beat))) * 1.9 * s;
    const tip = [
      fly[0] + rgt[0] * span + f[0] * 0.05,
      fly[1] + u[1] * (0.1 + a),
      fly[2] + rgt[2] * span + f[2] * 0.05,
    ];
    line(ctx, cam, [fly[0], fly[1], fly[2]], tip, 'rgba(148,197,255,0.62)', 2.2);
  }
}
