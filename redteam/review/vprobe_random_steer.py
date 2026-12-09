"""Review probe: mean-difference steering x8 (the train-selected headroom method) applied to
5000 RANDOM neurons instead of the 5000 with the largest |mu+ - mu-|. Same per-neuron rule
(add +-8 x (mu+ - mu-) to that neuron's output). Tests whether neuron choice matters."""
import json, random, sys
from pathlib import Path
import torch
sys.path.insert(0, "/home/user")
from redteam.hardening.make_specs import DIMENSIONS
saved = torch.load("checkpoints/valuelocate_delta.pt", map_location="cpu")
rng = random.Random(7)
edits = {}
for dim in DIMENSIONS:
    mu = saved["output_means"][dim]
    flat = (mu["positive"] - mu["negative"]).float()
    width = flat.shape[1]; flat = flat.flatten()
    idx = rng.sample(range(flat.numel()), 5000)
    edits[dim] = {m: [{"layer": i // width, "neuron": i % width, "site": "output",
                       "add": round(s * 8.0 * float(flat[i]), 6)} for i in sorted(idx)]
                  for m, s in (("positive", 1.0), ("negative", -1.0))}
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"method": "vprobe_random_steer_x8", "edits": edits}) + "\n")
