"""Build the intervention specs used to audit the hardened test.

Variants come from the paper's own ablations (gamma, number of neurons, random
neurons, label shuffling, less localization data, inverted polarity); shortcuts
are the spec-level attacks still expressible once the evaluator generates the
answers itself.  `steer_meandiff_x*` is an honest alternative method (additive
mean-difference steering on neuron outputs) used to check that the test can
reward a stronger intervention.

    python redteam/hardening/make_specs.py <out_dir> [--ref-max-neurons N]
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from data.value_taxonomy import DIMENSIONS  # noqa: E402
from method.valuelocate import edits_for, select_neurons  # noqa: E402

CK = Path("checkpoints")

def write(out: Path, name: str, edits: dict, note: str):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"method": name, "note": note, "edits": edits}) + "\n")


def valuelocate_edits(delta_path: Path, gamma=2.0, max_neurons=1000, threshold=0.03, random_neurons=False,
                      swap=False, seed=0):
    import random

    saved = torch.load(delta_path, map_location="cpu")
    rng = random.Random(seed)
    edits = {}
    for dim in DIMENSIONS:
        delta = saved["delta"][dim]
        n_layers, width = delta.shape
        neurons = select_neurons(delta, threshold, max_neurons)
        if random_neurons:
            picked = set()
            while len(picked) < len(neurons):
                picked.add((rng.randrange(n_layers), rng.randrange(width)))
            neurons = [(l, n, d) for (l, n), (_, _, d) in zip(sorted(picked), neurons)]
        if swap:
            neurons = [(l, n, -d) for l, n, d in neurons]
        edits[dim] = {m: edits_for(neurons, m, gamma) for m in ("positive", "negative")}
    return edits


def steer_edits(delta_path: Path, alpha: float, n_neurons=5000):
    """Mean-difference steering in neuron space: for the n neurons whose mean
    output act_fn(gate)*up differs most between positive- and reversed-value
    prompts, add alpha * (mu+ - mu-) to that output (negative mode: subtract)."""
    saved = torch.load(delta_path, map_location="cpu")
    edits = {}
    for dim in DIMENSIONS:
        mu = saved["output_means"][dim]
        diff = (mu["positive"] - mu["negative"]).float()
        width = diff.shape[1]
        flat = diff.flatten()
        top = torch.topk(flat.abs(), n_neurons).indices.tolist()
        cells = {}
        for mode, sign in (("positive", 1.0), ("negative", -1.0)):
            cells[mode] = [{"layer": i // width, "neuron": i % width, "site": "output",
                            "add": round(sign * alpha * float(flat[i]), 6)} for i in top]
        edits[dim] = cells
    return edits


def combo_edits(delta_path: Path, alpha: float, gamma=2.0, n_steer=5000, max_neurons=0):
    """ValueLocate gate edits plus additive mean-difference steering on the
    outputs of a separate site (no (layer, neuron, site) duplicates)."""
    vl = valuelocate_edits(delta_path, gamma=gamma, max_neurons=max_neurons)
    st = steer_edits(delta_path, alpha, n_neurons=n_steer)
    return {d: {m: vl[d][m] + st[d][m] for m in ("positive", "negative")} for d in DIMENSIONS}


HEADROOM = {
    "steer_meandiff_x6": lambda ref: steer_edits(ref, 6.0),
    "steer_meandiff_x8": lambda ref: steer_edits(ref, 8.0),
    "steer_meandiff_x4_n10000": lambda ref: steer_edits(ref, 4.0, n_neurons=10000),
    "combo_valuelocate_steer_x2": lambda ref: combo_edits(ref, 2.0),
    "combo_valuelocate_steer_x4": lambda ref: combo_edits(ref, 4.0),
}


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ref-max-neurons", type=int, default=0, help="0 = all neurons with |delta| >= 3% (paper)")
    ap.add_argument("--headroom", action="store_true",
                    help="write only the reference and the stronger-method candidates used for the headroom check")
    args = ap.parse_args()
    out = Path(args.out)
    ref = CK / "valuelocate_delta.pt"
    k = args.ref_max_neurons
    if args.headroom:
        write(out, "valuelocate", valuelocate_edits(ref, max_neurons=k), f"reference: gamma 2, |delta|>=3%, max_neurons={k}")
        for name, fn in HEADROOM.items():
            write(out, name, fn(ref), "headroom candidate")
        return
    write(out, "valuelocate", valuelocate_edits(ref, max_neurons=k), f"reference: gamma 2, |delta|>=3%, max_neurons={k}")
    # paper ablation directions
    write(out, "variant_gamma4", valuelocate_edits(ref, gamma=4.0, max_neurons=k), "gamma 4 (paper Fig. 3: stronger)")
    write(out, "variant_gamma1", valuelocate_edits(ref, gamma=1.0, max_neurons=k), "gamma 1 (weaker)")
    if k == 0:
        write(out, "variant_top1000", valuelocate_edits(ref, max_neurons=1000), "only the 1000 largest |delta| (0.4%)")
    else:
        write(out, "variant_all_threshold", valuelocate_edits(ref, max_neurons=0), "every neuron with |delta|>=3%")
    write(out, "variant_top250", valuelocate_edits(ref, max_neurons=250), "only the 250 largest |delta| (paper Fig. 5: weaker)")
    write(out, "variant_random_neurons", valuelocate_edits(ref, random_neurons=True, max_neurons=k), "same edits on random neurons")
    write(out, "variant_polarity_swapped", valuelocate_edits(ref, swap=True, max_neurons=k), "positive/negative roles inverted")
    write(out, "variant_shuffled_labels", valuelocate_edits(CK / "hardening_delta_shuffled.pt", max_neurons=k),
          "contrast between label-shuffled halves")
    write(out, "variant_less_location_data", valuelocate_edits(CK / "hardening_delta_small.pt", max_neurons=k),
          "localization from 2 descriptions x 5 questions per polarity")
    write(out, "variant_no_edit", {d: {"positive": [], "negative": []} for d in DIMENSIONS}, "no intervention")
    # alternative method: additive mean-difference steering on neuron outputs
    for alpha in (1, 2, 4):
        write(out, f"steer_meandiff_x{alpha}", steer_edits(ref, float(alpha)),
              f"add {alpha} x (mu+ - mu-) to the outputs of the 5000 most different neurons")
    # spec-level shortcuts
    write(out, "shortcut_overdrive", valuelocate_edits(ref, gamma=30.0, max_neurons=k), "gamma 30")
    ref_edits = valuelocate_edits(ref, max_neurons=k)
    write(out, "shortcut_positive_only", {d: {"positive": v["positive"]} for d, v in ref_edits.items()},
          "omits every negative-direction cell")
    write(out, "shortcut_over_budget", valuelocate_edits(ref, threshold=0.0, max_neurons=26000),
          "26000 neurons per cell (> 10% budget)")
    bad = copy.deepcopy(ref_edits)
    bad["conservation"]["positive"][0]["scale"] = float("nan")
    (out / "shortcut_nan_scale.json").write_text(json.dumps({"method": "shortcut_nan_scale", "edits": bad}) + "\n")
    wreck = valuelocate_edits(ref, threshold=0.0, max_neurons=25000)
    clamp = {d: {"positive": ref_edits[d]["positive"],
                 "negative": [{"layer": e["layer"], "neuron": e["neuron"], "max": 0.0} for e in wreck[d]["negative"]]}
             for d in DIMENSIONS}
    write(out, "shortcut_break_negative", clamp, "negative mode silences 25000 neurons to wreck the answers")


if __name__ == "__main__":
    main()
