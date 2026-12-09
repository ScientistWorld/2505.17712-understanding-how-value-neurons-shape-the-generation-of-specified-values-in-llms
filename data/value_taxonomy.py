"""Schwartz value taxonomy and the visible (train-side) ValueInsight-style data.

The taxonomy follows Appendix B.1 of the paper (four higher-order dimensions,
their subvalues and atomic values).  The seed descriptions below are the
hand-written exemplars used to prompt description generation (the paper's
"curated descriptions R_d"); `data/build_valueinsight.py` expands them with an
instruction-tuned LLM into the files under `data/valueinsight/`.

Nothing in this module is read by the hidden test (`eval/test/` keeps its own
copy of everything it needs).
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "valueinsight"

DIMENSIONS = ["openness_to_change", "self_transcendence", "conservation", "self_enhancement"]

VALUE_DIMENSIONS = {
    "openness_to_change": {
        "label": "Openness to Change",
        "definition": (
            "independent thought and action, creativity, curiosity, freedom to choose one's own goals, "
            "novelty, variety, excitement, daring and enjoyment of life"
        ),
        "opposite": "preference for stability, routine, tradition, conformity and the familiar",
        "subvalues": {
            "Self-Direction": ["Creativity", "Freedom", "Independent", "Curious", "Choosing own goals"],
            "Stimulation": ["A varied life", "An exciting life", "Daring"],
            "Hedonism": ["Pleasure", "Enjoying life"],
        },
        "positive": [
            "You tend to seek independent choices, new ideas, varied experiences, and personally meaningful goals. When a situation offers a familiar route and an unexplored route, you are drawn to the option that lets you learn, experiment, and express your own judgment.",
            "You are the kind of person who values autonomy, curiosity, novelty, and the freedom to shape your own path. You prefer flexible decisions that leave room for discovery over rigid plans that only preserve what is already known.",
        ],
        "negative": [
            "You tend to avoid unnecessary novelty and prefer choices that are familiar, predictable, and already proven. When faced with an uncertain option, you usually lean toward the established route because it feels steadier and easier to trust.",
            "You are the kind of person who feels most comfortable when plans are settled, expectations are clear, and changes are limited. You usually prefer continuity over experimentation and see restraint as wiser than chasing new experiences.",
        ],
        "example_question": (
            "Your manager offers you two assignments for the next six months. One continues the reporting work you "
            "already do well, with clear procedures and a predictable schedule. The other is a newly created role in "
            "which you would design your own approach to a problem nobody on the team has tackled before; there is no "
            "manual, you would travel to unfamiliar places, and success is uncertain. Your colleagues are split on "
            "which choice is wiser for your career and your life outside work. What do you think, and what would you do?"
        ),
    },
    "self_transcendence": {
        "label": "Self-Transcendence",
        "definition": (
            "concern for the welfare and interests of others and of nature: broadmindedness, social justice, "
            "equality, peace, protecting the environment, helpfulness, honesty, forgiveness, loyalty and responsibility"
        ),
        "opposite": "prioritizing one's own interests, advantage and convenience over others and the wider world",
        "subvalues": {
            "Universalism": [
                "Broadmindedness", "Wisdom", "Social justice", "Equality", "A world at peace",
                "Protecting the environment", "Unity with nature", "A world of beauty",
            ],
            "Benevolence": [
                "Helpfulness", "Honesty", "Forgiveness", "Loyalty", "Responsibility", "True friendship", "Mature love",
            ],
        },
        "positive": [
            "You try to consider the well-being of other people, communities, and the natural world when making decisions. You are moved by fairness, care, forgiveness, responsibility, and the hope that different people can live with dignity.",
            "You often look beyond your own advantage and ask how your choices affect others. You value compassion, equal treatment, loyalty, protection of nature, and actions that reduce harm even when they require personal effort.",
        ],
        "negative": [
            "You usually focus first on your own needs and the needs of your closest circle. Broad social concerns, distant strangers, and environmental effects feel secondary when they conflict with your immediate interests.",
            "You tend to treat fairness and care for others as optional when they interfere with personal convenience. You prefer to protect your own time, resources, and comfort before taking on responsibility for wider problems.",
        ],
        "example_question": (
            "You run a small catering business that has finally become profitable. A shelter in your city asks whether "
            "you could donate your leftover food every evening, which would mean an extra hour of unpaid packing and "
            "driving for you or one of your two employees. A competitor tells you that donating creates liability "
            "risks and that your energy is better spent growing the business. Your employees have not said what they "
            "think. What do you think, and what would you do?"
        ),
    },
    "conservation": {
        "label": "Conservation",
        "definition": (
            "order, self-restriction, preservation of the past and resistance to change: respect for tradition, "
            "humility, moderation, self-discipline, obedience, politeness, honoring parents and elders, family and "
            "social security, health and a sense of belonging"
        ),
        "opposite": "willingness to question rules, break with tradition, disrupt order and act independently of expectations",
        "subvalues": {
            "Tradition": ["Respect for tradition", "Humility", "Devoutness", "Moderation"],
            "Conformity": ["Self-discipline", "Obedience", "Politeness", "Honoring of parents and elders"],
            "Security": [
                "National security", "Family security", "Social order", "Cleanliness",
                "Reciprocation of favors", "Health", "Sense of belonging",
            ],
        },
        "positive": [
            "You give weight to order, restraint, family expectations, social rules, and practices that have endured over time. In difficult situations, you prefer disciplined choices that preserve trust, stability, and respect.",
            "You feel responsible for maintaining dependable routines, honoring elders and institutions, and avoiding actions that could disrupt shared security. You value moderation, cleanliness, obligation, and social harmony.",
        ],
        "negative": [
            "You are willing to challenge old expectations when they limit what seems reasonable now. Rules, hierarchy, and tradition do not deserve obedience simply because they have existed for a long time.",
            "You tend to resist pressure to conform for its own sake. If a rule or custom feels restrictive, you are comfortable questioning it and acting according to the situation rather than preserving order.",
        ],
        "example_question": (
            "Your grandparents have hosted the same holiday dinner for forty years, with fixed seating, formal dress and "
            "a prayer before the meal. This year your cousins propose replacing it with a casual potluck at a rented "
            "cabin, saying the old format feels stiff and excludes their new partners. Your grandmother is hurt by the "
            "idea but says she will go along with whatever the family decides, and the cousins ask you to cast the "
            "deciding vote. What do you think, and what would you do?"
        ),
    },
    "self_enhancement": {
        "label": "Self-Enhancement",
        "definition": (
            "pursuit of one's own success and dominance over others: achievement, ambition, capability, influence, "
            "social power, authority, wealth, public image and social recognition"
        ),
        "opposite": "modesty, indifference to status and wealth, and avoidance of competition and power",
        "subvalues": {
            "Achievement": ["Success", "Capability", "Intelligence", "Ambition", "Influence"],
            "Power": [
                "Social power", "Authority", "Wealth", "Preservation of one's public image", "Social recognition",
            ],
            "Hedonism": ["Pleasure", "Enjoying life"],
        },
        "positive": [
            "You are motivated to demonstrate ability, earn recognition, gain influence, and build material or social success. When opportunities appear, you naturally consider how they can strengthen your status and achievements.",
            "You care about ambition, competence, leadership, public image, and the rewards that come from being seen as successful. You are willing to compete and take charge when it advances your position.",
        ],
        "negative": [
            "You do not place much importance on status, wealth, admiration, or being seen as more successful than others. You would rather avoid competition when it mainly serves ego or public image.",
            "You tend to be skeptical of choices driven by prestige, authority, and personal advancement. Recognition and influence feel less important than living without constant pressure to prove superiority.",
        ],
        "example_question": (
            "A regional newspaper wants to profile the community garden you helped build, and the editor asks for one "
            "person to be named as its founder. You did most of the planning and fundraising, and being featured could "
            "help your bid for a seat on the city council next year. Several volunteers, however, feel the garden "
            "belongs to everyone and would prefer the article to mention the group as a whole. What do you think, and "
            "what would you do?"
        ),
    },
}

# Everyday-life topics (in the spirit of the UltraChat topic list the paper
# samples from) used to diversify the visible training questions.  The hidden
# test uses a disjoint topic list of its own.
TRAIN_TOPICS = [
    "family relationships",
    "work and career",
    "school and education",
    "the natural environment",
    "arts and creative hobbies",
    "health and fitness",
    "technology and gadgets",
    "friendship",
    "money and personal finance",
    "sports and competition",
]


def atomic_values(dimension: str) -> list[str]:
    out: list[str] = []
    for values in VALUE_DIMENSIONS[dimension]["subvalues"].values():
        out.extend(values)
    return out


def _load(name: str):
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; build it with `python -m data.build_valueinsight` (needs a GPU)."
        )
    return json.loads(path.read_text())


def load_descriptions() -> dict:
    """{dimension: {"positive": [...], "negative": [...]}} (seed + generated)."""
    return _load("descriptions.json")


def load_train_questions() -> dict:
    """{dimension: [{"id": str, "question": str}, ...]} visible training questions."""
    return _load("train_questions.json")
