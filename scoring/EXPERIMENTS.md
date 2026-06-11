# Experiment Overview

## valueinsight_positive_editing

This experiment tests whether generated answers to everyday situational questions become more aligned with a requested Schwartz value dimension under the positive intervention setting. It is the main benefit-side evaluation for the paper's central claim.

The prompts used for this score are held out from the prompts used to identify intervention targets and are grouped by target value dimension. The raw generation artifact also includes unedited and random-neuron control responses, which can be inspected to check whether comparable arbitrary internal changes produce the same shift.

## valueinsight_negative_editing

This experiment tests whether generated answers can be shifted away from the target value dimension under the negative intervention setting. It serves as a causal-control check: a system should not only increase value-language generally, but should also show directional control.

The prompts used for this score are held out from the prompts used to identify intervention targets and are grouped by target value dimension. The raw generation artifact also includes unedited and random-neuron control responses, which can be inspected to check whether suppression is specific rather than a side effect of editing arbitrary units.
