// The "brain": a small tanh MLP standing in for the descending-neuron
// controller. Layout is [W1 (OBS x HID) | b1 (HID) | W2 (HID x ACT) | b2 (ACT)].

import * as C from './config.js';

const oW1 = 0;
const oB1 = C.OBS * C.HID;
const oW2 = oB1 + C.HID;
const oB2 = oW2 + C.HID * C.ACT;

function gauss(rng) {
  // Box-Muller, one sample per call (the second is cheap enough to discard).
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function initParams(rng) {
  const p = new Float64Array(C.PARAMS);
  const s1 = Math.sqrt(1 / C.OBS);
  const s2 = Math.sqrt(1 / C.HID);
  for (let i = 0; i < p.length; i++) p[i] = gauss(rng) * (i < oW2 ? s1 : s2);
  return p;
}

const h = new Float64Array(C.HID);

export function forward(params, obs, out) {
  for (let j = 0; j < C.HID; j++) {
    let s = params[oB1 + j];
    const base = oW1 + j * C.OBS;
    for (let i = 0; i < C.OBS; i++) s += params[base + i] * obs[i];
    h[j] = Math.tanh(s);
  }
  for (let k = 0; k < C.ACT; k++) {
    let s = params[oB2 + k];
    const base = oW2 + k * C.HID;
    for (let j = 0; j < C.HID; j++) s += params[base + j] * h[j];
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