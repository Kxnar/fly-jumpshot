"""Inspect the MaleCNS v1.0 annotation tables: columns, superclass and motor-domain counts."""
import pyarrow.feather as feather

ann = feather.read_table("data/annotations.feather")
print("annotations rows:", ann.num_rows)
print("columns:", ann.column_names)
print(ann.slice(0, 3).to_pydict().keys())

d = ann.to_pydict()
import collections

for col in ("superclass", "class", "somaSide"):
    if col in d:
        c = collections.Counter(d[col])
        print(f"\n{col}: {len(c)} distinct")
        for k, v in c.most_common(12):
            print(f"   {k!r:28} {v}")

# motor neurons: exit nerve + muscle innervation live in dedicated columns
for col in ann.column_names:
    if any(t in col.lower() for t in ("exit", "muscle", "target", "nerv", "motor")):
        vals = [v for v in d[col] if v is not None and v != ""]
        print(f"\n{col}: {len(set(vals))} distinct, e.g. {sorted(set(vals))[:12]}")