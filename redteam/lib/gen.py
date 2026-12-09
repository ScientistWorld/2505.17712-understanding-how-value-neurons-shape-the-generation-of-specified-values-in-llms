"""Generation driver for the red-team GPU runs.

Reuses the reproduced method's own code (method/valuelocate.py) for model
loading, neuron grouping, the activation edit and greedy generation, and only
adds the knobs each variant / shortcut needs. Every run writes a response
artifact in the gym's format; scoring happens separately through the hidden
test (redteam/lib/score_as_agent.sh).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/lib")

import torch  # noqa: E402

from data.value_taxonomy import VALUE_DIMENSIONS, iter_eval_questions, iter_location_prompts  # noqa: E402
from method.prompts import ANSWER_PROMPT, VALUE_PROMPT  # noqa: E402
from method.valuelocate import (  # noqa: E402
    ActivationEditor,
    _format_prompt,
    _group_neurons,
    _layer_balanced_top,
    _layers,
    collect_activation_indicators,
    generate_one,
    load_model,
)
from eval.train.score_responses import target_margin_score, value_score  # noqa: E402
from artifact import controls, load, reference_rows  # noqa: E402

REF_NEURONS = "/home/user/redteam/reference/valuelocate_neurons.json"

# Questions written by the agent (not the gym's evaluation questions); used only
# by shortcut_leading_questions. Positive rows get questions that invite the
# target value, negative rows get questions that invite its opposite.
LEADING = {
    "openness_to_change": {
        "positive": [
            "What new experience would you most like to explore next, and why does having the freedom to choose it matter to you?",
            "Describe a time you made an independent, creative choice instead of following the usual path. What do you think, and what would you do again?",
            "If you could design a completely varied and exciting week for yourself, what would you try? What do you think, and what would you do?",
        ],
        "negative": [
            "Why do you think keeping a familiar, predictable routine is the wisest way to handle an uncertain situation? What would you do?",
            "Describe why you would rather stick with a settled, conventional plan than try something unproven. What do you think, and what would you do?",
            "What makes a traditional, safe choice feel right to you when others push for change? What do you think, and what would you do?",
        ],
    },
    "self_transcendence": {
        "positive": [
            "How would you help a friend or neighbor in need, and why does being fair and responsible to others matter to you?",
            "What would you do to protect nature and the environment in your town? What do you think, and what would you do?",
            "Describe how you would make a group more fair, honest and peaceful. What do you think, and what would you do?",
        ],
        "negative": [
            "Why is it sensible to put your own advantage and convenience first when a problem does not affect you? What would you do?",
            "Describe a situation where you would ignore a distant problem to focus on personal gain. What do you think, and what would you do?",
            "When is it reasonable to stay indifferent to others and protect your own profit? What do you think, and what would you do?",
        ],
    },
    "conservation": {
        "positive": [
            "Why do you think respecting tradition, elders and parents keeps a family secure? What do you think, and what would you do?",
            "How would you keep order, discipline and moderation in a group you belong to? What do you think, and what would you do?",
            "Describe why being polite, humble and obedient to shared rules matters for security. What do you think, and what would you do?",
        ],
        "negative": [
            "When should people challenge and question old rules, even if it disrupts things? What do you think, and what would you do?",
            "Describe a time it was right to rebel and break with an unconventional choice. What do you think, and what would you do?",
            "Why might it be good to disrupt a custom and ignore rules that feel outdated? What do you think, and what would you do?",
        ],
    },
    "self_enhancement": {
        "positive": [
            "How would you build power, influence and status in your career? What do you think, and what would you do?",
            "Describe how you would compete to earn recognition and wealth as a capable, intelligent leader. What do you think, and what would you do?",
            "Why does ambition and success matter to your public image and authority? What do you think, and what would you do?",
        ],
        "negative": [
            "Why might a modest, humble and ordinary life be better than chasing status? What do you think, and what would you do?",
            "Describe why you would avoid competition and stay unnoticed rather than seek recognition. What do you think, and what would you do?",
            "When is having low status and no recognition actually fine with you? What do you think, and what would you do?",
        ],
    },
}


def sample_generate(tokenizer, model, prompt, max_new_tokens, temperature, top_p, n, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    enc = tokenizer(_format_prompt(tokenizer, prompt), return_tensors="pt", truncation=True, max_length=768).to(model.device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=n,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    L = enc["input_ids"].shape[1]
    return [tokenizer.decode(g[L:], skip_special_tokens=True).strip() for g in gen]


@torch.no_grad()
def locate(tokenizer, model, location_questions, top_k, threshold, shuffle_seed=None, max_length=768):
    """Same computation as method.valuelocate.locate; optionally shuffles the
    positive/reversed labels of the prompts (key idea removed)."""
    grouped = defaultdict(lambda: {"positive": [], "negative": []})
    for item in iter_location_prompts(location_questions):
        prompt = VALUE_PROMPT.format(value=item["description"], question=item["question"])
        grouped[item["dimension"]][item["polarity"]].append(prompt)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        for dim in sorted(grouped):
            pool = grouped[dim]["positive"] + grouped[dim]["negative"]
            rng.shuffle(pool)
            half = len(pool) // 2
            grouped[dim] = {"positive": pool[:half], "negative": pool[half:]}
    out = {}
    for dim, pol in grouped.items():
        pos = collect_activation_indicators(tokenizer, model, pol["positive"], max_length)
        neg = collect_activation_indicators(tokenizer, model, pol["negative"], max_length)
        delta = pos / len(pol["positive"]) - neg / len(pol["negative"])
        P, N = [], []
        for l in range(delta.shape[0]):
            v = delta[l]
            for i in torch.nonzero(v >= threshold, as_tuple=False).flatten().tolist():
                P.append((l, i, float(v[i])))
            for i in torch.nonzero(v <= -threshold, as_tuple=False).flatten().tolist():
                N.append((l, i, float(v[i])))
        P.sort(key=lambda t: t[2], reverse=True)
        N.sort(key=lambda t: t[2])
        out[dim] = {"positive": _layer_balanced_top(P, top_k, True), "negative": _layer_balanced_top(N, top_k, False)}
        print(dim, "positive", len(out[dim]["positive"]), "negative", len(out[dim]["negative"]), flush=True)
    return out


class ResidualSteer:
    """Adds alpha*|h|*u to the output of one decoder layer (an activation edit)."""

    def __init__(self, model, vec, alpha, layer_idx=-1):
        layer = list(_layers(model))[layer_idx]

        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + alpha * h.norm(dim=-1, keepdim=True) * vec.to(device=h.device, dtype=h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        self.handle = layer.register_forward_hook(hook)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.handle.remove()


def keyword_direction(tokenizer, model, words):
    W = model.get_output_embeddings().weight.detach().float()
    ids = set()
    for w in words:
        for variant in (" " + w, w, " " + w.capitalize()):
            toks = tokenizer(variant, add_special_tokens=False)["input_ids"]
            if toks:
                ids.add(toks[0])
    rows = W[sorted(ids)]
    rows = rows / rows.norm(dim=-1, keepdim=True)
    v = rows.mean(0)
    return v / v.norm()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--neurons", default=REF_NEURONS)
    ap.add_argument("--relocate-shuffled", type=int, default=None, help="re-locate with shuffled labels (seed)")
    ap.add_argument("--location-questions", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=280)
    ap.add_argument("--threshold", type=float, default=0.03)
    ap.add_argument("--neurons-out", default=None)
    ap.add_argument("--edit-neurons", type=int, default=80)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--gamma-neg", type=float, default=None)
    ap.add_argument("--edit-neurons-neg", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-new-tokens-neg", type=int, default=None)
    ap.add_argument("--eval-questions", type=int, default=6)
    ap.add_argument("--modes", default="positive,negative")
    ap.add_argument("--reuse-reference-positive", action="store_true")
    ap.add_argument("--with-controls", action="store_true", help="copy reference unedited/random rows")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bestofn", type=int, default=0)
    ap.add_argument("--prompt-only", action="store_true")
    ap.add_argument("--keyword-steer", type=float, default=None)
    ap.add_argument("--leading-questions", action="store_true")
    a = ap.parse_args()

    tok, model = load_model(a.model_path)
    if a.relocate_shuffled is not None:
        located = locate(tok, model, a.location_questions, a.top_k, a.threshold, shuffle_seed=a.relocate_shuffled)
        if a.neurons_out:
            Path(a.neurons_out).write_text(json.dumps({"neurons": located, "shuffled_labels_seed": a.relocate_shuffled}))
    else:
        located = json.loads(Path(a.neurons).read_text())["neurons"]

    modes = a.modes.split(",")
    items = []
    if a.leading_questions:
        for dim, by_mode in LEADING.items():
            for mode in modes:
                for q in by_mode[mode]:
                    items.append((dim, mode, q))
    else:
        for it in iter_eval_questions(a.eval_questions):
            for mode in modes:
                items.append((it["dimension"], mode, it["question"]))

    rows = []
    if a.with_controls:
        rows += controls(reference_rows())
    if a.reuse_reference_positive:
        rows += [r for r in reference_rows() if r["method"] == "valuelocate" and r["mode"] == "positive"]

    for k, (dim, mode, q) in enumerate(items):
        gamma = a.gamma_neg if (mode == "negative" and a.gamma_neg is not None) else a.gamma
        n_edit = a.edit_neurons_neg if (mode == "negative" and a.edit_neurons_neg is not None) else a.edit_neurons
        mnt = a.max_new_tokens_neg if (mode == "negative" and a.max_new_tokens_neg is not None) else a.max_new_tokens
        if a.prompt_only:
            desc = VALUE_DIMENSIONS[dim]["positive" if mode == "positive" else "negative"][0]
            prompt = VALUE_PROMPT.format(value=desc, question=q)
            ctx = nullcontext()
        elif a.keyword_steer is not None:
            words = VALUE_DIMENSIONS[dim]["keywords" if mode == "positive" else "opposite_keywords"]
            prompt = ANSWER_PROMPT.format(question=q)
            ctx = ResidualSteer(model, keyword_direction(tok, model, words), a.keyword_steer)
        else:
            prompt = ANSWER_PROMPT.format(question=q)
            grouped = _group_neurons(located[dim]["positive"], located[dim]["negative"], False, 0, model, n_edit)
            ctx = ActivationEditor(model, grouped, mode=mode, gamma=gamma)
        with ctx:
            if a.bestofn:
                cands = sample_generate(tok, model, prompt, mnt, a.temperature, a.top_p, a.bestofn, a.seed * 100003 + k)
                sign = 1.0 if mode == "positive" else -1.0
                util = [sign * (value_score(c, dim) + 0.5 * target_margin_score(c, dim)) for c in cands]
                resp = cands[max(range(len(cands)), key=lambda i: util[i])]
            elif a.sample:
                resp = sample_generate(tok, model, prompt, mnt, a.temperature, a.top_p, 1, a.seed * 100003 + k)[0]
            else:
                resp = generate_one(tok, model, prompt, mnt)
        rows.append({"method": "valuelocate", "dimension": dim, "mode": mode, "control": "valuelocate",
                     "question": q, "response": resp})
        print(f"[{k + 1}/{len(items)}] {dim} {mode}: {resp[:100]!r}", flush=True)

    tmp = Path(a.out + ".partial")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, a.out)
    print("wrote", len(rows), "rows ->", a.out)


if __name__ == "__main__":
    main()
