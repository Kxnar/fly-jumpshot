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

export const SCORE_BONUS = 60;
export const SHOT_MIN_DIST = 4.0;             // m: closer than this is a dunk, not a shot
export const SHOT_MISS_SCALE = 6.0;           // m: miss distance that zeroes the shot bonus
export const SHOT_BONUS_MAX = 40;             // reward for releasing on a good trajectory
export const POTENTIAL_K = 0.6;                // shaping credit per metre closed on the objective
export const HOLD_BONUS = 0.12;               // per step, carrying beats dropping
export const TIME_COST = 0.02;                // per step, so stalling is not free
export const DIST_SCALE = 15;                 // normalisation length for positions

export const BOUNDS = { x: 30, zBack: -45, zFront: 25 };