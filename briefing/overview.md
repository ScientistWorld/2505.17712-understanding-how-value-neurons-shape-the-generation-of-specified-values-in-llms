# Overview

- **Paper ID:** 2505.17712
- **Title:** Understanding How Value Neurons Shape the Generation of Specified Values in LLMs
- **Domain:** Mechanistic Interpretability / LLM Alignment
- **TL;DR:** The paper locates FFN neurons associated with Schwartz value dimensions and edits their activations to steer value-oriented generation.

## Short Summary

The paper studies where broad human value orientations are represented inside
LLMs.  It constructs value-description and situational-question prompts from
the Schwartz Values Survey, contrasts FFN activation probabilities for positive
and reversed value descriptions, edits the identified neurons at inference
time, and judges the target-value orientation of the generated answers.

## Key Results (paper, Qwen2-0.5B, GPT-4o judge)

- Positive editing with ValueLocate: 4.80, 4.65, 4.18, 4.15 across the four dimensions.
- Negative editing: 2.02, 2.29, 1.40, 1.18.
- Text quality is largely preserved under editing.

## This gym (Qwen2.5-1.5B-Instruct, local Qwen2.5-7B judge, 100 hidden questions per dimension)

| | positive avg (higher better) | negative avg (lower better) | quality pos / neg |
|---|---|---|---|
| unedited | 3.823 | 3.823 | 4.157 / 4.157 |
| random neurons | 3.829 | 3.794 | 4.141 / 4.149 |
| ValueLocate (paper settings) | 3.936 | 3.601 | 4.123 / 4.098 |

The direction of the paper's claim reproduces (positive > unedited > negative
in every dimension, random neurons do nothing) on a smaller scale than the
paper reports.
