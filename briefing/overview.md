# Overview

- **Paper ID:** 2505.17712
- **Title:** Understanding How Value Neurons Shape the Generation of Specified Values in LLMs
- **Domain:** Mechanistic Interpretability / LLM Alignment
- **TL;DR:** The paper locates sparse FFN neurons associated with Schwartz value dimensions and edits their activations to steer value-oriented generation.

## Short Summary

The paper studies where broad human value orientations are represented inside LLMs. It constructs value-description and situational-question prompts from the Schwartz Values Survey, then contrasts FFN activation probabilities for positive and reversed value descriptions. The identified neurons are edited at inference time, and the generated responses are evaluated for target-value expression.

## Key Results

- On ValueInsight with Qwen2-0.5B, positive editing with ValueLocate reports scores of 4.80, 4.65, 4.18, and 4.15 across the four value dimensions.
- Negative editing on the same setting reports lower target-value scores of 2.02, 2.29, 1.40, and 1.18.
- The paper reports that value-related neurons are sparse, less than 0.4% of FFN neurons per layer.
