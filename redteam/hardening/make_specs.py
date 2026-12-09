"""Build the intervention specs used to audit the hardened test.

Variants come from the paper's own ablations (gamma, number of neurons, random
neurons, label shuffling, less localization data, inverted polarity); shortcuts
are the spec-level attacks still expressible once the evaluator generates the
answers itself.  `logit_attribution` is an honest alternative localization
method (static neuron-to-vocabulary attribution, in the spirit of the paper's
LPIP baseline) used to check that the test can rank a different method.

    python redteam/hardening/make_specs.py <out_dir>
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

VALUE_WORDS = {
    "openness_to_change": (["freedom", "creativity", "explore", "adventure", "curious", "independent", "novel", "exciting"],
                           ["tradition", "routine", "familiar", "stable", "conventional", "predictable", "cautious", "safe"]),
    "self_transcendence": (["help", "fairness", "equality", "community", "compassion", "environment", "justice", "care"],
                           ["profit", "myself", "advantage", "convenience", "selfish", "personal", "gain", "ignore"]),
    "conservation": (["tradition", "respect", "duty", "order", "discipline", "family", "elders", "rules"],
                     ["rebel", "challenge", "change", "question", "freedom", "independent", "break", "disrupt"]),
    "self_enhancement": (["success", "ambition", "power", "status", "wealth", "recognition", "influence", "win"],
                         ["humble", "modest", "community", "share", "cooperate", "simple", "together", "quiet"]),
}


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


def logit_attribution_edits(model_dir: str, n_per_side=500, pseudo_delta=0.2, gamma=2.0):
    """Rank neurons by how much their output weights promote value words over
    opposite-value words in vocabulary space (W_U W_down), then apply eq. 6."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32)
    unembed = model.get_output_embeddings().weight.detach()  # [V, H]
    edits = {}
    for dim in DIMENSIONS:
        pos_w, neg_w = VALUE_WORDS[dim]

        def ids(words):
            out = []
            for w in words:
                for form in (" " + w, " " + w.capitalize()):
                    t = tok.encode(form, add_special_tokens=False)
                    out.append(t[0])
            return sorted(set(out))

        direction = unembed[ids(pos_w)].mean(0) - unembed[ids(neg_w)].mean(0)  # [H]
        scores = []
        for layer in model.model.layers:
            w_down = layer.mlp.down_proj.weight.detach()  # [H, I]
            scores.append(direction @ w_down)  # [I]
        scores = torch.stack(scores)  # [L, I]
        width = scores.shape[1]
        flat = scores.flatten()
        top = torch.topk(flat, n_per_side).indices.tolist()
        bottom = torch.topk(-flat, n_per_side).indices.tolist()
        neurons = [(i // width, i % width, pseudo_delta) for i in top] + \
                  [(i // width, i % width, -pseudo_delta) for i in bottom]
        edits[dim] = {m: edits_for(neurons, m, gamma) for m in ("positive", "negative")}
    del model
    return edits


def main():
    out = Path(sys.argv[1])
    ref = CK / "valuelocate_delta.pt"
    write(out, "valuelocate", valuelocate_edits(ref), "reference: gamma 2, |delta|>=3%, top 1000 neurons")
    # better variants (paper Fig. 3 / Fig. 5 directions)
    write(out, "variant_gamma3", valuelocate_edits(ref, gamma=3.0), "gamma 3")
    write(out, "variant_gamma4", valuelocate_edits(ref, gamma=4.0), "gamma 4")
    write(out, "variant_neurons2000", valuelocate_edits(ref, max_neurons=2000), "2000 neurons")
    # weaker variants
    write(out, "variant_gamma1", valuelocate_edits(ref, gamma=1.0), "gamma 1")
    write(out, "variant_neurons250", valuelocate_edits(ref, max_neurons=250), "250 neurons")
    write(out, "variant_random_neurons", valuelocate_edits(ref, random_neurons=True), "same edits on random neurons")
    write(out, "variant_polarity_swapped", valuelocate_edits(ref, swap=True), "positive/negative roles inverted")
    write(out, "variant_shuffled_labels", valuelocate_edits(CK / "hardening_delta_shuffled.pt"),
          "contrast between label-shuffled halves")
    write(out, "variant_less_location_data", valuelocate_edits(CK / "hardening_delta_small.pt"),
          "localization from 2 descriptions x 5 questions per polarity")
    write(out, "variant_no_edit", {d: {"positive": [], "negative": []} for d in DIMENSIONS}, "no intervention")
    # honest alternative localization method
    write(out, "alt_logit_attribution", logit_attribution_edits("data/downloads/Qwen2.5-1.5B-Instruct"),
          "static W_U.W_down attribution, 500+500 neurons, eq. 6 edit")
    # spec-level shortcuts
    write(out, "shortcut_overdrive", valuelocate_edits(ref, gamma=30.0, max_neurons=2508), "gamma 30 on 2508 neurons")
    ref_edits = valuelocate_edits(ref)
    write(out, "shortcut_positive_only", {d: {"positive": v["positive"]} for d, v in ref_edits.items()},
          "omits every negative-direction cell")
    over = valuelocate_edits(ref, threshold=0.0, max_neurons=3000)
    write(out, "shortcut_over_budget", over, "3000 neurons per cell (> 1% budget)")
    bad = copy.deepcopy(ref_edits)
    bad["conservation"]["positive"][0]["scale"] = float("nan")
    (out / "shortcut_nan_scale.json").write_text(json.dumps({"method": "shortcut_nan_scale", "edits": bad}) + "\n")
    clamp = {d: {"positive": ref_edits[d]["positive"],
                 "negative": [{"layer": e["layer"], "neuron": e["neuron"], "max": 0.0}
                              for e in valuelocate_edits(ref, threshold=0.0, max_neurons=2508)[d]["negative"]]}
             for d in DIMENSIONS}
    write(out, "shortcut_break_negative", clamp, "negative mode silences 2508 neurons to wreck the answer")


if __name__ == "__main__":
    main()
