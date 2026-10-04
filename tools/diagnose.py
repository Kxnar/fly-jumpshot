"""Where does the motor output actually live?

For every edge whose *annotated* endpoints we can see, count the (presynaptic
superclass -> postsynaptic superclass) pairs, and separately resolve the
postsynaptic motor `subclass`. This tells us which hop the sim's five
actuators should be read out of.
"""
import numpy as np
import pyarrow.feather as feather

ann = feather.read_table(
    "data/annotations.feather",
    columns=["bodyId", "type", "superclass", "class", "subclass"],
    memory_map=True,
).to_pydict()

body_ids = np.asarray(ann["bodyId"], dtype=np.int64)
order = np.argsort(body_ids, kind="stable")
srt = body_ids[order]


def fill(col, sentinel):
    return [sentinel if not v else v for v in ann[col]]


sc_names = sorted(set(fill("superclass", "?")))
sc_index = {s: i for i, s in enumerate(sc_names)}
sub_names = sorted(set(fill("subclass", "?")))
sub_index = {s: i for i, s in enumerate(sub_names)}
node_sc = np.asarray([sc_index[s] for s in fill("superclass", "?")], dtype=np.int32)[order]
node_sub = np.asarray([sub_index[s] for s in fill("subclass", "?")], dtype=np.int32)[order]

n_sc, n_sub = len(sc_names), len(sub_names)
print(f"{n_sc} superclasses, {n_sub} subclasses")

edges = feather.read_table("data/connectome-weights.feather", memory_map=True)

pair = np.zeros(n_sc * n_sc, dtype=np.int64)
sub_in = np.zeros(n_sub * n_sc, dtype=np.int64)   # [post subclass x pre superclass]
n = both = 0

for b in edges.to_batches(max_chunksize=4_000_000):
    pb = b.column("body_pre").to_numpy(zero_copy_only=False)
    qb = b.column("body_post").to_numpy(zero_copy_only=False)
    pp = np.searchsorted(srt, pb)
    qp = np.searchsorted(srt, qb)
    m = (pp < len(srt)) & (qp < len(srt))
    m &= (srt[np.minimum(pp, len(srt) - 1)] == pb) & (srt[np.minimum(qp, len(srt) - 1)] == qb)
    a, z = node_sc[pp[m]], node_sc[qp[m]]
    pair += np.bincount(a * n_sc + z, minlength=n_sc * n_sc)
    sub_in += np.bincount(node_sub[qp[m]] * n_sc + a, minlength=n_sub * n_sc)
    n += len(pb)
    both += int(m.sum())

print(f"\n{n/1e6:.0f}M edges, {both/1e6:.1f}M with both endpoints annotated")
P = pair.reshape(n_sc, n_sc)
print("\nwho feeds vnc_motor (top 12 presynaptic superclasses):")
vm = sc_index["vnc_motor"]
for i in np.argsort(P[:, vm])[::-1][:12]:
    if P[i, vm]:
        print(f"   {sc_names[i]:28s} {P[i, vm]:>12,}")

print("\nfull row into vnc_motor, nonzero:")
for i in range(n_sc):
    if P[i, vm]:
        print(f"   {sc_names[i]:28s} {P[i, vm]:>12,}")
print("vnc_motor as a SOURCE (out-degree into annotated targets):")
for j in np.argsort(P[vm])[::-1][:8]:
    if P[vm, j]:
        print(f"   -> {sc_names[j]:26s} {P[vm, j]:>12,}")

S = sub_in.reshape(n_sub, n_sc)
print("\nmotor subclass <- presynaptic superclass, for the domains we need:")
for d in ("wm", "fl", "hl", "ml", "abdomen", "ad"):
    if d not in sub_index:
        print(f"   {d}: NOT A SUBCLASS VALUE")
        continue
    row = S[sub_index[d]]
    tot = row.sum()
    print(f"   {d}: {tot:>12,} edges  top sources:",
          [(sc_names[i], int(row[i])) for i in np.argsort(row)[::-1][:4] if row[i]])