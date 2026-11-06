# Understanding How Value Neurons Shape the Generation of Specified Values in LLMs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.17712"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.17712-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.17712](https://arxiv.org/abs/2505.17712) |
|:---|:---|
| **Domain** | Mechanistic Interpretability / LLM Alignment |
| **TL;DR** | The paper locates sparse FFN neurons associated with Schwartz value dimensions and edits their activations to steer value-oriented generation. |

## Summary

The paper studies where broad human value orientations are represented inside LLMs. It constructs value-description and situational-question prompts from the Schwartz Values Survey, then contrasts FFN activation probabilities for positive and reversed value descriptions. The identified neurons are edited at inference time, and the generated responses are evaluated for target-value expression.

## Problem

How can we identify internal components of a language model that causally affect its expression of broad human value orientations? The benchmark asks whether an intervention can reliably increase or decrease responses aligned with four higher-order Schwartz value dimensions: Openness to Change, Self-Transcendence, Conservation, and Self-Enhancement.

## The paper's method

The paper introduces ValueLocate, a neuron-level mechanistic interpretability procedure for locating and manipulating value-related FFN neurons in transformer language models.

## Key results of the paper

- On ValueInsight with Qwen2-0.5B, positive editing with ValueLocate reports scores of 4.80, 4.65, 4.18, and 4.15 across the four value dimensions.
- Negative editing on the same setting reports lower target-value scores of 2.02, 2.29, 1.40, and 1.18.
- The paper reports that value-related neurons are sparse, less than 0.4% of FFN neurons per layer.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +175.5 |
| `gpt-5.5-xhigh` | +48.7 |
| `gpt-5.6-terra-xhigh` | -54.2 |
| `gpt-5.6-luna-xhigh` | -85.6 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.17712 --mode innovate --agent claude-code
sw evaluate 2505.17712
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

