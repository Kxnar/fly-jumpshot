// The "brain": a small tanh MLP standing in for the descending-neuron
// controller. Layout is [W1 (OBS x HID) | b1 (HID) | W2 (HID x ACT) | b2 (ACT)].
//
// The hidden width follows from the parameter count, so forward() needs no
// separate size argument: 773 parameters is the original 24-unit network.

import * as C from './config.js';

export const paramCount = (hid) => C.OBS * hid + hid + hid * C.ACT + C.ACT;

export function hiddenSize(nParams) {
  const hid = (nParams - C.ACT) / (C.OBS + 1 + C.ACT);
  if (!Number.isInteger(hid) || hid < 1) throw new Error(`${nParams} parameters is not an OBS x hid x ACT MLP`);
  return hid;
}

// The hidden width whose parameter count is closest to `target`.
export const matchHidden = (target) =>
  Math.max(1, Math.round((target - C.ACT) / (C.OBS + 1 + C.ACT)));

function gauss(rng) {
  // Box-Muller, one sample per call (the second is cheap enough to discard).
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function initParams(rng, hid = C.HID) {
  const p = new Float64Array(paramCount(hid));
  const oW2 = C.OBS * hid + hid;
  const s1 = Math.sqrt(1 / C.OBS);
  const s2 = Math.sqrt(1 / hid);
  for (let i = 0; i < p.length; i++) p[i] = gauss(rng) * (i < oW2 ? s1 : s2);
  return p;
}

let h = new Float64Array(C.HID);

export function forward(params, obs, out) {
  const hid = hiddenSize(params.length);
  const oB1 = C.OBS * hid, oW2 = oB1 + hid, oB2 = oW2 + hid * C.ACT;
  if (h.length < hid) h = new Float64Array(hid);
  for (let j = 0; j < hid; j++) {
    let s = params[oB1 + j];
    const base = j * C.OBS;
    for (let i = 0; i < C.OBS; i++) s += params[base + i] * obs[i];
    h[j] = Math.tanh(s);
  }
  for (let k = 0; k < C.ACT; k++) {
    let s = params[oB2 + k];
    const base = oW2 + k * hid;
    for (let j = 0; j < hid; j++) s += params[base + j] * h[j];
    out[k] = Math.tanh(s);
  }
  return out;
}

export function bindParams(params) {
  return (obs, out) => forward(params, obs, out);
}

export function cloneParams(p) {
  return Float64Array.from(p);
}

export function squash(z, out) {
  for (let k = 0; k < C.ACT; k++) out[k] = Math.tanh(z[k]);
  return out;
}

// Same interface as learner() in brain.js: gradients of the pre-tanh outputs.
export function learner(hid) {
  const oB1 = C.OBS * hid, oW2 = oB1 + hid, oB2 = oW2 + hid * C.ACT;
  const x = new Float64Array(C.OBS), y = new Float64Array(hid), z = new Float64Array(C.ACT);
  const d = new Float64Array(paramCount(hid));
  let p = null;
  return {
    setParams(params) { p = params; },
    forward(obs) {
      x.set(obs);
      for (let j = 0; j < hid; j++) {
        let s = p[oB1 + j];
        for (let i = 0; i < C.OBS; i++) s += p[j * C.OBS + i] * x[i];
        y[j] = Math.tanh(s);
      }
      for (let k = 0; k < C.ACT; k++) {
        let s = p[oB2 + k];
        for (let j = 0; j < hid; j++) s += p[oW2 + k * hid + j] * y[j];
        z[k] = s;
      }
      return z;
    },
    backward(dz) {
      for (let k = 0; k < C.ACT; k++) {
        d[oB2 + k] += dz[k];
        for (let j = 0; j < hid; j++) d[oW2 + k * hid + j] += dz[k] * y[j];
      }
      for (let j = 0; j < hid; j++) {
        let g = 0;
        for (let k = 0; k < C.ACT; k++) g += dz[k] * p[oW2 + k * hid + j];
        g *= 1 - y[j] * y[j];
        d[oB1 + j] += g;
        for (let i = 0; i < C.OBS; i++) d[j * C.OBS + i] += g * x[i];
      }
    },
    grad(_p, g) { g.set(d); d.fill(0); },
  };
}
