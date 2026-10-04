// node-only loader for brain.json. Kept out of src/ so the browser never has
// to resolve `node:fs`.

import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));

export const BRAIN_PATH = join(HERE, '..', 'brain.json');

export function loadBrainJSON(path = BRAIN_PATH) {
  if (!existsSync(path)) {
    console.error(`\nbrain.json not found at ${path}\n` +
                  `Build it first:  .venv/bin/python tools/build_brain.py\n` +
                  `(needs data/*.feather, ~1.1 GB, from ` +
                  `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/)\n`);
    process.exit(2);
  }
  return JSON.parse(readFileSync(path, 'utf8'));
}