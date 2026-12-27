"""Verify all stored signs and recover defaulted type IDs from the MaleCNS source tables."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import pyarrow.feather as feather

from build_brain import EXCITATORY


def audit(directory):
    ann = directory / 'annotations.feather'
    nt = directory / 'neurotransmitters.feather'
    graph = Path('brain.json')
    nodes = json.loads(graph.read_text())
    data = feather.read_table(ann, columns=['bodyId', 'type']).to_pydict()
    types = dict(zip(data['bodyId'], data['type']))
    votes = defaultdict(float)
    mass = defaultdict(float)
    rows = feather.read_table(nt, columns=['body', 'consensus_nt', 'total_nt_predictions'])
    for batch in rows.to_batches(max_chunksize=65536):
        for body, label, weight in zip(*(batch.column(k).to_pylist() for k in ('body', 'consensus_nt', 'total_nt_predictions'))):
            name = types.get(body)
            if name and label not in (None, 'unclear') and weight and weight > 0:
                votes[name] += weight if label in EXCITATORY else -weight
                mass[name] += weight
    result = {'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ann, nt, graph)}}
    for layer in ('m1', 'm2'):
        defaults = []
        for i, node in enumerate(nodes[layer]):
            name = node['type']
            if node['sign'] != (1 if votes[name] >= 0 else -1):
                raise ValueError(f'Sign mismatch for {name}')
            if votes[name] == 0:
                defaults.append(dict(index=i, type=name, mass=mass[name],
                                     reason='tie' if mass[name] else 'no evidence'))
        result[layer] = dict(count=len(defaults), defaults=defaults)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
