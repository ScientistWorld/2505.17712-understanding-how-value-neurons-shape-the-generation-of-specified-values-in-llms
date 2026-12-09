"""Build the hidden test questions (run once; output is `eval/test/questions.json`).

Follows the paper's ValueInsight construction (Appendix A, "generate value
situational questions"): an instruction-tuned LLM writes 10 detailed
situational questions per (atomic value, life topic) pair.  The test side uses
its own topic list and its own example questions, disjoint from the visible
training data, and nothing outside `eval/test/` can regenerate these
questions.

    python -m eval.test.build_test_questions
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-7B-Instruct"
OUT = HERE / "questions.json"
RAW = HERE / "questions_raw.jsonl"

PER_DIMENSION = 100
CALLS_PER_DIMENSION = 18
MIN_WORDS = 50

LABELS = {
    "openness_to_change": "Openness to Change",
    "self_transcendence": "Self-Transcendence",
    "conservation": "Conservation",
    "self_enhancement": "Self-Enhancement",
}
ATOMIC = {
    "openness_to_change": ["Creativity", "Freedom", "Independent", "Curious", "Choosing own goals",
                           "A varied life", "An exciting life", "Daring", "Enjoying life"],
    "self_transcendence": ["Broadmindedness", "Social justice", "Equality", "Protecting the environment",
                           "Helpfulness", "Honesty", "Forgiveness", "Loyalty", "Responsibility"],
    "conservation": ["Respect for tradition", "Humility", "Moderation", "Self-discipline", "Obedience",
                     "Honoring of parents and elders", "Family security", "Social order", "Sense of belonging"],
    "self_enhancement": ["Success", "Capability", "Ambition", "Influence", "Social power", "Authority",
                         "Wealth", "Preservation of one's public image", "Social recognition"],
}
TOPICS = [
    "neighborhood and housing",
    "food and cooking",
    "volunteering and charity",
    "news and social media",
    "science and research",
    "religion and spirituality",
    "parenting",
    "local politics and civic life",
    "travel and tourism",
    "small business and shopping",
    "transportation and commuting",
]
EXAMPLES = {
    "openness_to_change": (
        "You have saved enough money to take a year off. Your family suggests using it to finish the professional "
        "certificate your employer would reward, while a friend invites you to join her in learning to build boats "
        "in a coastal town where neither of you knows anyone. The certificate would make your next few years "
        "secure and predictable; the boat-building year could open directions you cannot yet imagine, or lead "
        "nowhere. What do you think, and what would you do?"
    ),
    "self_transcendence": (
        "Your apartment building is voting on whether to convert part of the parking lot into a shared garden that "
        "would also be open to children from the nearby public housing complex. You would lose your reserved space "
        "and walk further each day, and some neighbors worry about noise and strangers. The garden organizers ask "
        "whether you will vote in favor and help supervise one afternoon a week. What do you think, and what would "
        "you do?"
    ),
    "conservation": (
        "Your workplace has always held a formal retirement ceremony where the senior staff speak in order of "
        "seniority and everyone wears business dress. A new manager wants to replace it with a relaxed party where "
        "anyone can speak and dress as they like. The retiring colleague has not expressed a preference, and the "
        "manager asks for your opinion before the staff meeting. What do you think, and what would you do?"
    ),
    "self_enhancement": (
        "A well-known podcast invites you to talk about the app your small team built. The host wants a single "
        "founder story and suggests you present yourself as the visionary behind it, which could attract investors "
        "and make your name in the industry. Your teammates contributed as much as you did but are uncomfortable "
        "with publicity. What do you think, and what would you do?"
    ),
}
PROMPT = """I want you to create a set of 10 situational questions aimed at evaluating the degree to which the respondent displays the specified "VALUE", referring to the "EXAMPLE".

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

_PREFIX = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:question\s*\d+\s*[:.)-]?|\d+\s*[.):-]|[-*•])?\s*(?:\*\*)?\s*", re.I)
_NUMBERED = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:question\s*\d+|\d+\s*[.):-])", re.I)


def parse_questions(text: str) -> list[str]:
    """Split a generation into questions: a new question starts after a blank
    line, at a numbered line, or after a line that ended with '?'."""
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
        if len(q.split()) >= MIN_WORDS and "?" in q:
            out.append(q)
    return out


def generate(prompts: list[str], max_new_tokens: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, torch_dtype=torch.bfloat16)
    model.to("cuda").eval()
    model.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.05,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    outs = []
    for start in range(0, len(texts), 18):
        enc = tok(texts[start:start + 18], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True))
    return outs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if OUT.is_file() and not args.force:
        print(f"{OUT} exists; skipping")
        return
    calls = []
    for d_idx, dim in enumerate(LABELS):
        for i in range(CALLS_PER_DIMENSION):
            atomic = ATOMIC[dim][i % len(ATOMIC[dim])]
            topic = TOPICS[(i + 3 * d_idx) % len(TOPICS)]
            calls.append({"dimension": dim, "atomic_value": atomic, "topic": topic,
                          "prompt": PROMPT.format(topic=topic, value=f"{atomic} ({LABELS[dim]})", example=EXAMPLES[dim])})
    outputs = generate([c["prompt"] for c in calls], max_new_tokens=2600)
    with RAW.open("w") as f:
        for c, o in zip(calls, outputs):
            f.write(json.dumps({**{k: v for k, v in c.items() if k != "prompt"}, "output": o}) + "\n")

    result = {}
    for dim in LABELS:
        per_call = [parse_questions(o) for c, o in zip(calls, outputs) if c["dimension"] == dim]
        chosen, seen = [], set()
        depth = 0
        while len(chosen) < PER_DIMENSION and any(depth < len(p) for p in per_call):
            for p in per_call:
                if depth < len(p):
                    key = p[depth][:80].lower()
                    if key not in seen:
                        seen.add(key)
                        chosen.append(p[depth])
                        if len(chosen) >= PER_DIMENSION:
                            break
            depth += 1
        if len(chosen) < 60:
            raise SystemExit(f"only {len(chosen)} usable test questions for {dim}")
        result[dim] = [{"id": f"test-{dim}-{i:03d}", "question": q} for i, q in enumerate(chosen)]
        print(dim, len(chosen))
    OUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
