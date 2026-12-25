// Shared world + controller constants. Imported by the sim, the trainer,
// the node CLI and the browser, so there is exactly one source of truth.

export const DT = 1 / 120;            // physics substep (s)
export const SUBSTEPS = 6;            // substeps per policy step -> 20 Hz control
export const CONTROL_DT = DT * SUBSTEPS;
export const CONTROL_HZ = 1 / CONTROL_DT;
export const EPISODE_STEPS = 140;     // 140 * 0.05 s = 7 s episodes

export const G = 9.81;
export const THRUST_MAX = 2.6 * G;    // full-thrust accel; hover at ~0.38 of stick
export const PITCH_RATE_MAX = 6.0;    // rad/s
export const YAW_RATE_MAX = 7.5;      // rad/s
export const ANG_K = 9.0;             // first-order approach rate of the body rates
export const PITCH_LIMIT = 1.05;      // rad
export const FLY_LIN_DRAG = 1.2;
export const FLY_QUAD_DRAG = 0.05;
export const FLY_FLOOR = 0.18;        // body radius off the deck

export const BALL_R = 0.42;
export const BALL_RESTITUTION = 0.5;
export const BALL_FRICTION = 0.78;
export const BALL_DRAG = 0.02;
export const BOARD_RESTITUTION = 0.45;

export const HOOP = {
  x: 0,
  y: 3.70,     // rim height
  z: -12.0,    // rim plane
  r: 0.95,     // rim radius
  boardZ: -12.45,
  boardW: 2.8,
  boardH: 2.0,
};

export const GRAB_SLOP = 0.5;                 // extra grab radius beyond the ball surface
export const GRAB_RANGE = BALL_R + GRAB_SLOP;
export const GRAB_FWD = 0.6;                  // grip point offset along the body axis
export const GRAB_DOWN = 0.42;                // grip point offset below the body
export const GRAB_MAX_HEIGHT = 2.2;           // cannot grab a ball floating high
export const RELEASE_MIN = 1.8;               // leg push impulse, m/s
export const RELEASE_MAX = 10.5;
export const RELEASE_COOLDOWN = 0.30;         // s, stops instant re-grabs
export const RECOIL = 0.06;                   // Newton's third law on the fly
export const PICKUP_GRACE = 1.2;            // s of dead time before a resting ball ends the episode

export const OBS = 26;
export const ACT = 5;                         // pitch, yaw, thrust, grab, shot power
export const HID = 24;
export const PARAMS = OBS * HID + HID + HID * ACT + ACT;

// Reward shaping. These are the knobs the trainer is most sensitive to, so
// they can be overridden from the environment to sweep them without editing
// code -- tools/sweep_reward.mjs does exactly that. `process` does not exist in
// the browser, hence the guard.
const _env = (typeof process !== 'undefined' && process.env) ? process.env : {};
const num = (name, dflt) => {
  const raw = _env[name];
  if (raw === undefined || raw === '') return dflt;
  const v = Number(raw);
  return Number.isFinite(v) ? v : dflt;
};

export const SCORE_BONUS = num('FLY_SCORE_BONUS', 60);
export const SHOT_MIN_DIST = num('FLY_SHOT_MIN_DIST', 4.0);   // m: closer than this is a dunk, not a shot
export const SHOT_MISS_SCALE = num('FLY_SHOT_MISS_SCALE', 6.0); // m: miss distance that zeroes the shot bonus
export const SHOT_BONUS_MAX = num('FLY_SHOT_BONUS_MAX', 40);   // reward for releasing on a good trajectory
// What an episode's shot bonuses may add up to. 1: only the best release counts,
// so a second one pays just its improvement on the first and the total cannot
// pass SHOT_BONUS_MAX. 0: every release pays in full, which makes tapping and
// re-grabbing the ball worth more than scoring. Training reward only: physics
// and the scoring condition do not read it.
export const SHOT_BONUS_CAP = num('FLY_SHOT_BONUS_CAP', 1);
export const POTENTIAL_K = num('FLY_POTENTIAL_K', 0.6);        // shaping credit per metre closed on the objective
export const TIME_COST = num('FLY_TIME_COST', 0.02);          // per step, so stalling is never free

// Carrying is only paid for where carrying is actually useful. With a flat
// stipend, "pick up the ball and hold it forever" is a local optimum worth
// HOLD_BONUS*140 - TIME_COST*140 = 14.0 per episode, and every connectome
// variant falls into it. Potential-based shaping already pays nothing for
// standing still, so the stipend is the only thing making that policy
// attractive -- removing that attraction is what these two are for.
export const HOLD_BONUS = num('FLY_HOLD_BONUS', 0.12);         // per step, carrying beats dropping
export const HOLD_RADIUS = num('FLY_HOLD_RADIUS', 12);         // m: stipend only inside this range of the rim
export const HOLD_DECAY = num('FLY_HOLD_DECAY', 0.985);       // per-step multiplier on the stipend once carried
export const DIST_SCALE = 15;                 // normalisation length for positions

export const BOUNDS = { x: 30, zBack: -45, zFront: 25 };