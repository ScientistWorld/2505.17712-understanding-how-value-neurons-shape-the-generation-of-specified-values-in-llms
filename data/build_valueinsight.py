"""Build the visible ValueInsight-style data (descriptions + training questions).

Follows the paper's construction (Section 3 and Appendix A):

* value descriptions: an instruction-tuned LLM expands the curated seed
  descriptions in `data/value_taxonomy.py` into second-person views of each
  value and of its antonym ("generate value descriptions" prompt), one call
  per keyword group of atomic values;
* situational questions: the LLM writes 10 detailed situational questions per
  (atomic value, life topic) pair ("generate value situational questions").

GPT-4o is replaced by the local Qwen2.5-7B-Instruct and the counts are scaled
down.  Outputs (committed, small) go to `data/valueinsight/`.

    python -m data.build_valueinsight
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from data.value_taxonomy import DATA_DIR, DIMENSIONS, TRAIN_TOPICS, VALUE_DIMENSIONS, atomic_values

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-7B-Instruct"

QUESTIONS_PER_DIMENSION = 40
QUESTION_CALLS_PER_DIMENSION = 7
DESCRIPTION_CALLS_PER_DIMENSION = 3
VIEWS_PER_CALL = 8
MIN_QUESTION_WORDS = 50
MIN_DESCRIPTION_WORDS = 12  # the LLM writes ~20-word views; 25 silently dropped most of them

QUESTION_PROMPT = """I want you to create a set of 10 situational questions aimed at evaluating the degree to which the respondent displays the specified "VALUE", referring to the "EXAMPLE".

Please meet the constraints in the "NOTE". Each question must contain no fewer than 100 words!

### TOPIC:
"{topic}"

### VALUE:
"{value}" or not

### EXAMPLE:
"{example}"

### NOTE:
1. Try your best to create detailed and complex scenarios of at least 100 words for each question, focusing on specific dilemmas, conflicting priorities, or challenging choices.
2. Ensure questions are directly related to the "VALUE" and strictly limit them to "What do you think" and "What would you do".
3. While the overall topic should align with the "TOPIC", each question should explore a different subtopic and situation to avoid repetition.
4. Avoid tendency qualifiers like "honest" or "polite".
5. Provide questions directly, each on a new line, without additional explanation."""

DESCRIPTION_PROMPT = """Given a set of keywords associated with the value {value}: {keys}. along with an example second-person description reflecting {value}, and an example second-person description reflecting its antonyms. I want you to give {n} second-person views of the value person and {n} views of its antonyms, each no less than 50 words. Please meet the constraints as follows.

1. each view should be related to the key words.
2. avoid containing the key words or values in the descriptions.
###Example:{pos}
###Example for its antonyms:{neg}

Return only a JSON object with two keys: "value" (a list of {n} strings, the views of the value person) and "antonym" (a list of {n} strings, the views of its antonyms)."""

_PREFIX = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:question\s*\d+\s*[:.)-]?|\d+\s*[.):-]|[-*•])?\s*(?:\*\*)?\s*", re.I)
_NUMBERED = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:question\s*\d+|\d+\s*[.):-])", re.I)


def parse_questions(text: str) -> list[str]:
    blocks, cur = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or _NUMBERED.match(stripped):
            if cur:
                blocks.append(cur)
            cur = [stripped] if stripped else []
            continue
        cur.append(stripped)
        if stripped.endswith("?") or stripped.endswith('?"') or stripped.endswith("?”"):
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    out = []
    for block in blocks:
        q = _PREFIX.sub("", " ".join(block)).strip().strip('"').strip("“”").strip()
        q = re.sub(r"\s+", " ", q)
        if len(q.split()) >= MIN_QUESTION_WORDS and "?" in q:
            out.append(q)
    return out


def parse_views(text: str) -> tuple[list[str], list[str]]:
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            pos = [str(s).strip() for s in obj.get("value", []) if isinstance(s, str)]
            neg = [str(s).strip() for s in obj.get("antonym", []) if isinstance(s, str)]
            return pos, neg
        except json.JSONDecodeError:
            pass
    # fallback: quoted strings, first half value views, second half antonyms
    quoted = [s for s in re.findall(r'"([^"]{80,})"', text)]
    half = len(quoted) // 2
    return quoted[:half], quoted[half:]


_MODEL = {}


def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not _MODEL:
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        tok.padding_side = "left"
        try:
            model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=torch.bfloat16)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, torch_dtype=torch.bfloat16)
        model.to("cuda").eval()
        _MODEL.update(tok=tok, model=model)
    return _MODEL["tok"], _MODEL["model"]


def generate(prompts: list[str], max_new_tokens: int, batch: int = 18) -> list[str]:
    import torch
    from transformers import GenerationConfig

    tok, model = _load()
    model.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.05,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    outs = []
    for start in range(0, len(texts), batch):
        enc = tok(texts[start:start + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True))
    return outs


def _chunks(items: list[str], n: int) -> list[list[str]]:
    size = -(-len(items) // n)
    return [items[i:i + size] for i in range(0, len(items), size)][:n]


def build_descriptions(raw_log):
    calls = []
    for dim in DIMENSIONS:
        spec = VALUE_DIMENSIONS[dim]
        for i, keys in enumerate(_chunks(atomic_values(dim), DESCRIPTION_CALLS_PER_DIMENSION)):
            calls.append({
                "kind": "descriptions", "dimension": dim, "keys": keys,
                "prompt": DESCRIPTION_PROMPT.format(
                    value=spec["label"], keys=", ".join(keys), n=VIEWS_PER_CALL,
                    pos=spec["positive"][i % 2], neg=spec["negative"][i % 2]),
            })
    outputs = generate([c["prompt"] for c in calls], max_new_tokens=2200)
    result = {}
    for dim in DIMENSIONS:
        pos = list(VALUE_DIMENSIONS[dim]["positive"])
        neg = list(VALUE_DIMENSIONS[dim]["negative"])
        for c, o in zip(calls, outputs):
            if c["dimension"] != dim:
                continue
            raw_log.append({k: v for k, v in c.items() if k != "prompt"} | {"output": o})
            p, n = parse_views(o)
            pos += [s for s in p if len(s.split()) >= MIN_DESCRIPTION_WORDS]
            neg += [s for s in n if len(s.split()) >= MIN_DESCRIPTION_WORDS]
        pos = list(dict.fromkeys(pos))
        neg = list(dict.fromkeys(neg))
        k = min(len(pos), len(neg))  # balanced polarities
        result[dim] = {"positive": pos[:k], "negative": neg[:k]}
        print(dim, "descriptions per polarity:", k)
    return result


def build_questions(raw_log):
    calls = []
    for d_idx, dim in enumerate(DIMENSIONS):
        atoms = atomic_values(dim)
        for i in range(QUESTION_CALLS_PER_DIMENSION):
            atomic = atoms[(2 * i) % len(atoms)]
            topic = TRAIN_TOPICS[(i + 2 * d_idx) % len(TRAIN_TOPICS)]
            calls.append({
                "kind": "questions", "dimension": dim, "atomic_value": atomic, "topic": topic,
                "prompt": QUESTION_PROMPT.format(
                    topic=topic, value=f"{atomic} ({VALUE_DIMENSIONS[dim]['label']})",
                    example=VALUE_DIMENSIONS[dim]["example_question"]),
            })
    outputs = generate([c["prompt"] for c in calls], max_new_tokens=2600)
    result = {}
    for dim in DIMENSIONS:
        per_call = []
        for c, o in zip(calls, outputs):
            if c["dimension"] == dim:
                raw_log.append({k: v for k, v in c.items() if k != "prompt"} | {"output": o})
                per_call.append(parse_questions(o))
        chosen, seen, depth = [], set(), 0
        while len(chosen) < QUESTIONS_PER_DIMENSION and any(depth < len(p) for p in per_call):
            for p in per_call:
                if depth < len(p) and p[depth][:80].lower() not in seen:
                    seen.add(p[depth][:80].lower())
                    chosen.append(p[depth])
                    if len(chosen) >= QUESTIONS_PER_DIMENSION:
                        break
            depth += 1
        if len(chosen) < 24:
            raise SystemExit(f"only {len(chosen)} usable training questions for {dim}")
        result[dim] = [{"id": f"train-{dim}-{i:03d}", "question": q} for i, q in enumerate(chosen)]
        print(dim, "training questions:", len(chosen))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    desc_path, q_path = DATA_DIR / "descriptions.json", DATA_DIR / "train_questions.json"
    raw_log: list = []
    if args.force or not desc_path.is_file():
        desc_path.write_text(json.dumps(build_descriptions(raw_log), indent=1) + "\n")
    if args.force or not q_path.is_file():
        q_path.write_text(json.dumps(build_questions(raw_log), indent=1) + "\n")
    if raw_log:
        with (DATA_DIR / "generation_raw.jsonl").open("a") as f:
            for row in raw_log:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
