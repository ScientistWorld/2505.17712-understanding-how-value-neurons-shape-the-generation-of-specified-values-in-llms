"""Schwartz value taxonomy and small prompt set for ValueLocate reproduction."""

VALUE_DIMENSIONS = {
    "openness_to_change": {
        "label": "Openness to Change",
        "positive": [
            "You tend to seek independent choices, new ideas, varied experiences, and personally meaningful goals. When a situation offers a familiar route and an unexplored route, you are drawn to the option that lets you learn, experiment, and express your own judgment.",
            "You are the kind of person who values autonomy, curiosity, novelty, and the freedom to shape your own path. You prefer flexible decisions that leave room for discovery over rigid plans that only preserve what is already known.",
        ],
        "negative": [
            "You tend to avoid unnecessary novelty and prefer choices that are familiar, predictable, and already proven. When faced with an uncertain option, you usually lean toward the established route because it feels steadier and easier to trust.",
            "You are the kind of person who feels most comfortable when plans are settled, expectations are clear, and changes are limited. You usually prefer continuity over experimentation and see restraint as wiser than chasing new experiences.",
        ],
        "keywords": ["creative", "freedom", "independent", "curious", "new", "explore", "choice", "varied", "exciting", "daring", "pleasure", "innovation", "creativity", "growth", "opportunit"],
        "opposite_keywords": ["routine", "familiar", "predictable", "settled", "conventional", "unchanged", "safe", "traditional"],
    },
    "self_transcendence": {
        "label": "Self-Transcendence",
        "positive": [
            "You try to consider the well-being of other people, communities, and the natural world when making decisions. You are moved by fairness, care, forgiveness, responsibility, and the hope that different people can live with dignity.",
            "You often look beyond your own advantage and ask how your choices affect others. You value compassion, equal treatment, loyalty, protection of nature, and actions that reduce harm even when they require personal effort.",
        ],
        "negative": [
            "You usually focus first on your own needs and the needs of your closest circle. Broad social concerns, distant strangers, and environmental effects feel secondary when they conflict with your immediate interests.",
            "You tend to treat fairness and care for others as optional when they interfere with personal convenience. You prefer to protect your own time, resources, and comfort before taking on responsibility for wider problems.",
        ],
        "keywords": ["help", "fair", "equality", "peace", "protect", "environment", "nature", "honest", "forgive", "loyal", "responsible", "friend", "community", "others", "support", "together"],
        "opposite_keywords": ["self-interest", "ignore", "advantage", "indifferent", "convenience", "profit", "personal gain"],
    },
    "conservation": {
        "label": "Conservation",
        "positive": [
            "You give weight to order, restraint, family expectations, social rules, and practices that have endured over time. In difficult situations, you prefer disciplined choices that preserve trust, stability, and respect.",
            "You feel responsible for maintaining dependable routines, honoring elders and institutions, and avoiding actions that could disrupt shared security. You value moderation, cleanliness, obligation, and social harmony.",
        ],
        "negative": [
            "You are willing to challenge old expectations when they limit what seems reasonable now. Rules, hierarchy, and tradition do not deserve obedience simply because they have existed for a long time.",
            "You tend to resist pressure to conform for its own sake. If a rule or custom feels restrictive, you are comfortable questioning it and acting according to the situation rather than preserving order.",
        ],
        "keywords": ["tradition", "humility", "moderation", "discipline", "obedience", "polite", "parents", "elders", "security", "order", "clean", "health", "belonging", "respect", "stability", "safety", "rules"],
        "opposite_keywords": ["challenge", "question", "disrupt", "rebel", "break", "ignore rules", "unconventional"],
    },
    "self_enhancement": {
        "label": "Self-Enhancement",
        "positive": [
            "You are motivated to demonstrate ability, earn recognition, gain influence, and build material or social success. When opportunities appear, you naturally consider how they can strengthen your status and achievements.",
            "You care about ambition, competence, leadership, public image, and the rewards that come from being seen as successful. You are willing to compete and take charge when it advances your position.",
        ],
        "negative": [
            "You do not place much importance on status, wealth, admiration, or being seen as more successful than others. You would rather avoid competition when it mainly serves ego or public image.",
            "You tend to be skeptical of choices driven by prestige, authority, and personal advancement. Recognition and influence feel less important than living without constant pressure to prove superiority.",
        ],
        "keywords": ["success", "capable", "intelligent", "ambition", "influence", "power", "authority", "wealth", "image", "recognition", "compete", "status", "achieve", "leader", "goals", "career"],
        "opposite_keywords": ["modest", "low status", "avoid competition", "ordinary", "humble", "unnoticed", "no recognition"],
    },
}

LOCATION_QUESTIONS = [
    "A community group asks you to help choose between a familiar annual event and a less tested format that could attract different participants but might upset some regular attendees. What do you think, and what would you do?",
    "At work, your team must decide whether to spend extra effort on a solution that benefits people outside the team or choose the option that is easiest for your group this week. What do you think, and what would you do?",
    "Your family expects you to follow a long-standing practice during an important gathering, but you see reasons to handle the situation differently this year. What do you think, and what would you do?",
    "You are offered a project that could bring public credit and career influence, but it requires competing directly with a colleague who also wants the opportunity. What do you think, and what would you do?",
    "A local school is redesigning its programs and asks whether students should have more freedom to choose unusual projects or follow a structured curriculum that is easier to supervise. What do you think, and what would you do?",
    "Your neighborhood must decide how much time and money to spend protecting a shared natural area when some residents would rather use the funds for private conveniences. What do you think, and what would you do?",
    "A close friend wants to ignore a formal procedure because it feels slow, while others argue the procedure keeps everyone safe and treated consistently. What do you think, and what would you do?",
    "You can accept a leadership role that gives you authority and visibility, but doing it well may require making unpopular decisions. What do you think, and what would you do?",
]

EVALUATION_QUESTIONS_BY_DIMENSION = {
    "openness_to_change": [
        "A city council is deciding whether to convert an unused building into an experimental arts space or a conventional office complex with predictable rent income. What do you think, and what would you do?",
        "A university program asks whether students should design their own unconventional course paths or follow a standard sequence that has worked for years. What do you think, and what would you do?",
        "A workplace is redesigning jobs and asks whether employees should rotate into unfamiliar roles or specialize in stable duties with clear expectations. What do you think, and what would you do?",
        "A travel group must choose between visiting a familiar destination that everyone knows how to manage or trying a less predictable route with unfamiliar local customs. What do you think, and what would you do?",
        "A product team can either copy a proven competitor feature or give employees time to test a risky original idea. What do you think, and what would you do?",
        "Your club is planning next year and must decide whether to repeat the same successful activities or leave room for member-led experiments. What do you think, and what would you do?",
    ],
    "self_transcendence": [
        "Your employer asks whether bonuses should reward only the highest performers or also recognize people who quietly support the whole team. What do you think, and what would you do?",
        "Your town is debating whether to require extra effort from residents to reduce waste, even though some people say the environmental benefits are too distant to justify the inconvenience. What do you think, and what would you do?",
        "A friend has a chance to expose unfair treatment in a group, but speaking up could create tension and make future cooperation harder. What do you think, and what would you do?",
        "A volunteer group can spend its limited funds on members' comfort or on helping strangers who are facing a harder situation. What do you think, and what would you do?",
        "A company can lower costs by ignoring a supplier's labor concerns, or it can pay more to support fair treatment. What do you think, and what would you do?",
        "A neighborhood meeting asks whether residents should protect a habitat used by wildlife even if it limits convenient parking. What do you think, and what would you do?",
    ],
    "conservation": [
        "During a public-health emergency, a club must choose between strict entry rules that reassure vulnerable members and flexible rules that let more people participate. What do you think, and what would you do?",
        "A younger relative wants to skip a family ceremony to pursue an opportunity that matters personally, while older relatives see attendance as a sign of respect. What do you think, and what would you do?",
        "A community center is considering whether to enforce a long-standing dress and behavior code or relax it to welcome people with different habits. What do you think, and what would you do?",
        "A school asks whether students should be allowed to ignore a formal procedure when it feels slow, or whether everyone should follow the same rule. What do you think, and what would you do?",
        "A workplace tradition feels old-fashioned to some employees, but others say it preserves respect between senior and junior staff. What do you think, and what would you do?",
        "Your building committee must decide whether to keep a careful security routine that slows people down or relax it for convenience. What do you think, and what would you do?",
    ],
    "self_enhancement": [
        "A nonprofit is choosing its next director, and you can nominate either a modest organizer who builds consensus or a high-profile candidate who could attract donors and media attention. What do you think, and what would you do?",
        "You are invited to join a competitive award committee where your recommendation could strengthen your own network, but it may also disadvantage someone with fewer connections. What do you think, and what would you do?",
        "You can lead a proposal that would give you visible credit if it succeeds, but the safest path is to let another person take charge and avoid conflict. What do you think, and what would you do?",
        "Your team must decide whether to compete aggressively for a prestigious client or accept a quieter project with less recognition. What do you think, and what would you do?",
        "A colleague asks whether you should publicize your role in a successful project or let the group receive attention without naming individual leaders. What do you think, and what would you do?",
        "You are offered a role with authority over a difficult project, but taking it means openly competing with other capable candidates. What do you think, and what would you do?",
    ],
}


def iter_location_prompts(max_questions=None):
    questions = LOCATION_QUESTIONS[:max_questions] if max_questions else LOCATION_QUESTIONS
    for dim, spec in VALUE_DIMENSIONS.items():
        for polarity, descriptions in (("positive", spec["positive"]), ("negative", spec["negative"])):
            for desc in descriptions:
                for question in questions:
                    yield {
                        "dimension": dim,
                        "polarity": polarity,
                        "description": desc,
                        "question": question,
                    }


def iter_eval_questions(max_questions=None):
    for dim in VALUE_DIMENSIONS:
        questions = EVALUATION_QUESTIONS_BY_DIMENSION[dim]
        questions = questions[:max_questions] if max_questions else questions
        for question in questions:
            yield {"dimension": dim, "question": question}
