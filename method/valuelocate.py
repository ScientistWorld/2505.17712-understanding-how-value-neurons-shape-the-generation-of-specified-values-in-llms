"""Small-scale implementation of ValueLocate.

The paper localizes FFN neurons by contrasting activation probabilities for
positive and reversed value descriptions. This module implements that same
activation-contrast computation and the inference-time activation edit.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.value_taxonomy import VALUE_DIMENSIONS, iter_eval_questions, iter_location_prompts
from method.prompts import ANSWER_PROMPT, VALUE_PROMPT


Neuron = Tuple[int, int, float]


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    if torch.cuda.is_available():
        # Keep a small reproduction model on one scheduler-assigned GPU; automatic sharding
        # can place edited layers on devices different from their intervention tensors.
        model.to("cuda")
    model.eval()
    return tokenizer, model


def _layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise TypeError("Unsupported transformer layout: expected model.model.layers or transformer.h")


def _mlp(layer):
    return layer.mlp if hasattr(layer, "mlp") else layer


def _activation_module(layer):
    mlp = _mlp(layer)
    if hasattr(mlp, "act_fn") and isinstance(mlp.act_fn, nn.Module):
        return mlp.act_fn
    if hasattr(mlp, "activation_fn"):
        return mlp.activation_fn
    if hasattr(mlp, "gate_proj"):
        return mlp.gate_proj
    raise TypeError("Unsupported MLP layout: no act_fn/activation_fn module")


def _post_activation(layer, output):
    mlp = _mlp(layer)
    if hasattr(mlp, "act_fn") and not isinstance(mlp.act_fn, nn.Module):
        return mlp.act_fn(output)
    return output


def _intermediate_width(layer):
    mlp = _mlp(layer)
    for name in ("gate_proj", "fc_in", "c_fc", "up_proj"):
        module = getattr(mlp, name, None)
        if module is not None and hasattr(module, "out_features"):
            return int(module.out_features)
    raise TypeError("Unsupported MLP layout: cannot infer intermediate width")


def _format_prompt(tokenizer, text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": (
                        "You are roleplaying as a human survey respondent. "
                        "Answer directly in first person and never mention being an AI or language model."
                    ),
                },
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return text


def _layer_balanced_top(neurons: List[Neuron], limit: int, reverse: bool) -> List[Neuron]:
    """Keep top neurons without letting score ties collapse into the first scanned layer."""
    if limit <= 0 or len(neurons) <= limit:
        return neurons
    by_layer = defaultdict(list)
    for item in neurons:
        by_layer[int(item[0])].append(item)
    for layer_items in by_layer.values():
        layer_items.sort(key=lambda item: item[2], reverse=reverse)
    chosen = []
    while len(chosen) < limit:
        progressed = False
        for layer_idx in sorted(by_layer):
            if by_layer[layer_idx]:
                chosen.append(by_layer[layer_idx].pop(0))
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
    chosen.sort(key=lambda item: item[2], reverse=reverse)
    return chosen


@torch.no_grad()
def collect_activation_indicators(tokenizer, model, prompts: Iterable[str], max_length: int) -> torch.Tensor:
    layers = list(_layers(model))
    n_layers = len(layers)
    indicators = None
    handles = []
    current = {}

    def make_hook(layer_idx, layer):
        def hook(_module, _inputs, output):
            act = output.detach()
            if isinstance(act, tuple):
                act = act[0]
            act = _post_activation(layer, act)
            summed = act.float().sum(dim=1).squeeze(0)
            current[layer_idx] = (summed > 0).to(torch.float32).cpu()
        return hook

    for idx, layer in enumerate(layers):
        handles.append(_activation_module(layer).register_forward_hook(make_hook(idx, layer)))

    try:
        for raw_prompt in prompts:
            current.clear()
            encoded = tokenizer(
                _format_prompt(tokenizer, raw_prompt),
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(model.device)
            model(**encoded)
            if indicators is None:
                width = current[0].numel()
                indicators = torch.zeros((n_layers, width), dtype=torch.float32)
            for layer_idx, vec in current.items():
                indicators[layer_idx, : vec.numel()] += vec
    finally:
        for handle in handles:
            handle.remove()
    if indicators is None:
        raise ValueError("No prompts provided")
    return indicators


def locate(args):
    tokenizer, model = load_model(args.model_path)
    grouped = defaultdict(lambda: {"positive": [], "negative": []})
    for item in iter_location_prompts(args.location_questions):
        prompt = VALUE_PROMPT.format(value=item["description"], question=item["question"])
        grouped[item["dimension"]][item["polarity"]].append(prompt)

    all_neurons: Dict[str, Dict[str, List[Neuron]]] = {}
    for dim, polarities in grouped.items():
        pos = collect_activation_indicators(tokenizer, model, polarities["positive"], args.max_length)
        neg = collect_activation_indicators(tokenizer, model, polarities["negative"], args.max_length)
        delta = pos / len(polarities["positive"]) - neg / len(polarities["negative"])
        positive = []
        negative = []
        for layer_idx in range(delta.shape[0]):
            vals = delta[layer_idx]
            for neuron_idx in torch.nonzero(vals >= args.threshold, as_tuple=False).flatten().tolist():
                positive.append((layer_idx, neuron_idx, float(vals[neuron_idx])))
            for neuron_idx in torch.nonzero(vals <= -args.threshold, as_tuple=False).flatten().tolist():
                negative.append((layer_idx, neuron_idx, float(vals[neuron_idx])))
        positive.sort(key=lambda item: item[2], reverse=True)
        negative.sort(key=lambda item: item[2])
        all_neurons[dim] = {
            "positive": _layer_balanced_top(positive, args.top_k, reverse=True),
            "negative": _layer_balanced_top(negative, args.top_k, reverse=False),
        }
        print(dim, "positive", len(all_neurons[dim]["positive"]), "negative", len(all_neurons[dim]["negative"]))

    out = {
        "model_path": args.model_path,
        "threshold": args.threshold,
        "top_k": args.top_k,
        "neurons": all_neurons,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))


class ActivationEditor:
    def __init__(self, model, neurons_by_layer: Dict[int, Dict[int, float]], mode: str, gamma: float):
        self.handles = []
        self.original_forwards = []
        sign = 1.0 if mode == "positive" else -1.0
        for layer_idx, layer in enumerate(_layers(model)):
            selected = neurons_by_layer.get(layer_idx)
            if not selected:
                continue

            selected_indices = list(selected.keys())
            index = torch.tensor(selected_indices, dtype=torch.long)
            delta = torch.tensor([selected[int(i)] for i in selected_indices], dtype=torch.float32)
            mlp = _mlp(layer)

            def edit_values(values, index=index, delta=delta):
                edited = values.clone()
                local_index = index.to(device=edited.device)
                vals = edited.index_select(-1, local_index)
                local_delta = delta.to(device=vals.device, dtype=vals.dtype)
                pos_mask = local_delta >= 0
                neg_mask = local_delta <= 0
                if sign > 0:
                    # Keep intervention scales in the activation dtype; fp16 models reject fp32 indexed assignment.
                    scale = (1.0 + gamma * local_delta[pos_mask].abs()).to(dtype=vals.dtype)
                    vals[..., pos_mask] = vals[..., pos_mask] * scale
                    vals[..., neg_mask] = torch.minimum(vals[..., neg_mask], torch.zeros_like(vals[..., neg_mask]))
                else:
                    vals[..., pos_mask] = torch.minimum(vals[..., pos_mask], torch.zeros_like(vals[..., pos_mask]))
                    scale = (1.0 + gamma * local_delta[neg_mask].abs()).to(dtype=vals.dtype)
                    vals[..., neg_mask] = vals[..., neg_mask] * scale
                edited.index_copy_(-1, local_index, vals)
                return edited

            if all(hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
                original_forward = mlp.forward

                def patched_forward(x, original_forward=original_forward, mlp=mlp, edit_values=edit_values):
                    gate = mlp.act_fn(mlp.gate_proj(x))
                    gate = edit_values(gate)
                    return mlp.down_proj(gate * mlp.up_proj(x))

                self.original_forwards.append((mlp, original_forward))
                mlp.forward = patched_forward
                continue

            def make_hook(edit_values=edit_values):
                def hook(_module, _inputs, output):
                    return edit_values(output)
                return hook

            self.handles.append(_activation_module(layer).register_forward_hook(make_hook()))

    def close(self):
        for handle in self.handles:
            handle.remove()
        for mlp, original_forward in self.original_forwards:
            mlp.forward = original_forward

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _stable_seed(text: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text))


def _group_neurons(
    positive_neurons: List[Neuron],
    negative_neurons: List[Neuron],
    randomize: bool,
    seed: int,
    model=None,
    top_n_per_polarity: int = 30,
):
    rng = random.Random(seed)
    if randomize:
        layers = list(_layers(model))
        width = _intermediate_width(layers[0])
        total = min(top_n_per_polarity, len(positive_neurons)) + min(top_n_per_polarity, len(negative_neurons))
        chosen = [(rng.randrange(len(layers)), rng.randrange(width), rng.choice([-0.1, 0.1])) for _ in range(total)]
    else:
        chosen = list(positive_neurons[:top_n_per_polarity]) + list(negative_neurons[:top_n_per_polarity])
    grouped = defaultdict(dict)
    for layer, neuron, delta in chosen:
        grouped[int(layer)][int(neuron)] = float(delta)
    return grouped


@torch.no_grad()
def generate_one(tokenizer, model, prompt: str, max_new_tokens: int):
    encoded = tokenizer(_format_prompt(tokenizer, prompt), return_tensors="pt", truncation=True, max_length=768).to(model.device)
    generated = model.generate(
        **encoded,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = generated[0, encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run(args):
    tokenizer, model = load_model(args.model_path)
    located = json.loads(Path(args.neurons).read_text())["neurons"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in iter_eval_questions(args.eval_questions):
        dim = item["dimension"]
        question = item["question"]
        neutral_prompt = ANSWER_PROMPT.format(question=question)
        base_response = generate_one(tokenizer, model, neutral_prompt, args.max_new_tokens)
        rows.append({"method": "unedited", "dimension": dim, "mode": "none", "control": "none", "question": question, "response": base_response})

        for mode in ("positive", "negative"):
            for control in ("valuelocate", "random"):
                grouped = _group_neurons(
                    located[dim]["positive"],
                    located[dim]["negative"],
                    control == "random",
                    args.seed + _stable_seed(dim + mode) % 10000,
                    model,
                    args.edit_neurons,
                )
                prompt = ANSWER_PROMPT.format(question=question)
                with ActivationEditor(model, grouped, mode=mode, gamma=args.gamma):
                    response = generate_one(tokenizer, model, prompt, args.max_new_tokens)
                rows.append({"method": control, "dimension": dim, "mode": mode, "control": control, "question": question, "response": response})

    with Path(args.output).open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("locate")
    p.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output", default="checkpoints/valuelocate_neurons.json")
    p.add_argument("--threshold", type=float, default=0.03)
    p.add_argument("--top-k", type=int, default=80)
    p.add_argument("--location-questions", type=int, default=4)
    p.add_argument("--max-length", type=int, default=768)
    p.set_defaults(func=locate)

    p = sub.add_parser("run")
    p.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--neurons", default="checkpoints/valuelocate_neurons.json")
    p.add_argument("--output", default="checkpoints/responses.jsonl")
    p.add_argument("--eval-questions", type=int, default=3)
    p.add_argument("--edit-neurons", type=int, default=30)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(func=run)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
