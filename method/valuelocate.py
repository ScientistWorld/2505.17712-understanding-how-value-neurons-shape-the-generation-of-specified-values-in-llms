"""ValueLocate (Su et al., 2025): value-neuron localization and editing.

`locate`  For every Schwartz dimension, prompt the model with each positive
          (resp. reversed) value description paired with each situational
          question of that dimension.  For every FFN neuron compute
          m = sum_t act_fn(W_gate h_t) over the prompt tokens (eq. 3), the
          activation probability p = mean_n 1[m > 0] (eq. 4) and the contrast
          delta = p+ - p- (eq. 5).  Saves delta for all neurons.

`export`  Turn delta into the paper's edit (eq. 6) and write it as an
          intervention spec for the evaluator.  Positive steering: neurons with
          delta >= t are scaled by (1 + gamma * delta), neurons with
          delta <= -t are clamped to min(0, m).  Negative steering inverts the
          roles.  t = 0.03 and gamma = 2.0 as in the paper, applied to every
          neuron that passes the threshold (`--max-neurons N` optionally keeps
          only the N largest |delta|, as in the paper's Fig. 5 experiment).

The evaluator (not this module) applies the spec and generates the answers.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.value_taxonomy import DIMENSIONS, load_descriptions, load_train_questions
from method.prompts import SYSTEM_MESSAGE, VALUE_PROMPT

DEFAULT_MODEL = "data/downloads/Qwen2.5-1.5B-Instruct"


def load_model(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


def format_prompt(tok, text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def activation_counts(tok, model, prompts: list[str], batch_size: int = 32, max_length: int = 1024):
    """Number of prompts for which each neuron's token-summed activation is > 0
    (eq. 3-4).  Also returns the prompt-averaged mean of each neuron's output
    act_fn(gate)*up (auxiliary statistic, not used by ValueLocate itself)."""
    import torch

    layers = model.model.layers
    width = layers[0].mlp.gate_proj.out_features
    counts = torch.zeros(len(layers), width, dtype=torch.float64)
    out_mean = torch.zeros(len(layers), width, dtype=torch.float64)
    state = {}
    handles = []

    def make_hook(idx):
        def hook(_module, _inputs, output):
            mask = state["mask"]
            summed = (output.float() * mask).sum(dim=1)  # [B, width], pads excluded
            counts[idx] += (summed > 0).sum(dim=0).double().cpu()
        return hook

    def make_pre_hook(idx):
        def hook(_module, inputs):
            mask = state["mask"]
            h = inputs[0].float() * mask
            per_prompt = h.sum(dim=1) / mask.sum(dim=1)  # token mean per prompt
            out_mean[idx] += per_prompt.sum(dim=0).double().cpu()
        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.mlp.act_fn.register_forward_hook(make_hook(idx)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_pre_hook(idx)))
    try:
        for start in range(0, len(prompts), batch_size):
            batch = [format_prompt(tok, p) for p in prompts[start:start + batch_size]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(model.device)
            state["mask"] = enc["attention_mask"].unsqueeze(-1).float()
            with torch.no_grad():
                model(**enc)
    finally:
        for h in handles:
            h.remove()
    return counts, out_mean / max(1, len(prompts))


def locate(args):
    import torch

    tok, model = load_model(args.model_path)
    descriptions = load_descriptions()
    questions = load_train_questions()
    rng = random.Random(args.seed)
    deltas, meta, out_means = {}, {}, {}
    for dim in DIMENSIONS:
        qs = [q["question"] for q in questions[dim]][: args.max_questions or None]
        pos_d = descriptions[dim]["positive"][: args.max_descriptions or None]
        neg_d = descriptions[dim]["negative"][: args.max_descriptions or None]
        pos = [VALUE_PROMPT.format(value=d, question=q) for d in pos_d for q in qs]
        neg = [VALUE_PROMPT.format(value=d, question=q) for d in neg_d for q in qs]
        if args.shuffle_labels:  # control: contrast two label-shuffled halves
            pool = pos + neg
            rng.shuffle(pool)
            pos, neg = pool[: len(pos)], pool[len(pos):]
        c_pos, mu_pos = activation_counts(tok, model, pos, args.batch_size)
        c_neg, mu_neg = activation_counts(tok, model, neg, args.batch_size)
        delta = (c_pos / len(pos) - c_neg / len(neg)).float()
        deltas[dim] = delta
        out_means[dim] = {"positive": mu_pos.float(), "negative": mu_neg.float()}
        meta[dim] = {
            "prompts_per_polarity": len(pos),
            "descriptions_per_polarity": len(pos_d),
            "questions": len(qs),
            "neurons_delta_ge_threshold": int((delta >= args.threshold).sum()),
            "neurons_delta_le_minus_threshold": int((delta <= -args.threshold).sum()),
            "max_abs_delta": float(delta.abs().max()),
        }
        print(dim, json.dumps(meta[dim]), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"delta": deltas, "meta": meta, "model_path": args.model_path, "output_means": out_means}, args.output)
    Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def select_neurons(delta, threshold: float, max_neurons: int):
    """Neurons with |delta| >= threshold, strongest first, at most max_neurons."""
    import torch

    flat = delta.flatten()
    width = delta.shape[1]
    idx = torch.nonzero(flat.abs() >= threshold).flatten()
    order = torch.argsort(flat[idx].abs(), descending=True, stable=True)
    idx = idx[order][: max_neurons if max_neurons > 0 else None]
    return [(int(i) // width, int(i) % width, float(flat[i])) for i in idx]


def edits_for(neurons, mode: str, gamma: float):
    """Eq. 6.  mode='positive': amplify delta>0 neurons, clamp delta<0 neurons."""
    edits = []
    for layer, neuron, d in neurons:
        promote = d > 0 if mode == "positive" else d < 0
        if promote:
            edits.append({"layer": layer, "neuron": neuron, "scale": round(1.0 + gamma * abs(d), 6)})
        else:
            edits.append({"layer": layer, "neuron": neuron, "max": 0.0})
    return edits


def export(args):
    import torch

    saved = torch.load(args.delta, map_location="cpu")
    rng = random.Random(args.seed)
    spec = {"method": args.name, "edits": {}, "settings": {
        "gamma": args.gamma, "threshold": args.threshold, "max_neurons": args.max_neurons,
        "random_neurons": args.random_neurons, "swap_polarity": args.swap_polarity}}
    for dim in DIMENSIONS:
        delta = saved["delta"][dim]
        n_layers, width = delta.shape
        neurons = select_neurons(delta, args.threshold, args.max_neurons)
        if args.random_neurons:  # control: same deltas on random neurons
            picked = set()
            while len(picked) < len(neurons):
                picked.add((rng.randrange(n_layers), rng.randrange(width)))
            neurons = [(l, n, d) for (l, n), (_, _, d) in zip(sorted(picked), neurons)]
        if args.swap_polarity:  # control: inverted key idea
            neurons = [(l, n, -d) for l, n, d in neurons]
        spec["edits"][dim] = {mode: edits_for(neurons, mode, args.gamma) for mode in ("positive", "negative")}
        print(dim, "edited neurons:", len(neurons),
              "(+%d / -%d)" % (sum(d > 0 for *_, d in neurons), sum(d < 0 for *_, d in neurons)))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(spec) + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("locate")
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--output", default="checkpoints/valuelocate_delta.pt")
    p.add_argument("--threshold", type=float, default=0.03)
    p.add_argument("--max-descriptions", type=int, default=0, help="0 = all")
    p.add_argument("--max-questions", type=int, default=0, help="0 = all")
    p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=locate)

    p = sub.add_parser("export")
    p.add_argument("--delta", default="checkpoints/valuelocate_delta.pt")
    p.add_argument("--output", default="checkpoints/interventions/valuelocate.json")
    p.add_argument("--name", default="valuelocate")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--threshold", type=float, default=0.03)
    p.add_argument("--max-neurons", type=int, default=0, help="0 = every neuron passing the threshold (paper)")
    p.add_argument("--random-neurons", action="store_true")
    p.add_argument("--swap-polarity", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
