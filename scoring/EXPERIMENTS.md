# Experiment Overview

All three experiments are computed in one evaluator run from answers the
evaluator generates itself by applying a submitted intervention spec to the
fixed generator, on situational questions grouped by target value dimension.
The hidden test questions are separate from the visible training questions.

## valueinsight_positive_editing

Does the intervention make open-ended answers express the requested Schwartz
value dimension more strongly than the unedited model?  This is the main
benefit-side measure: per-dimension and average judged value orientation
(1-5), higher is better.

## valueinsight_negative_editing

Can the same kind of intervention move answers away from the dimension?  This
checks directional control rather than a generic increase in value-laden
language: the same scores under the negative direction, lower is better.

## text_quality_under_editing

Does the intervention keep the answers fluent, coherent and on topic?  This
is the constraint side of the claim: mean judged text quality of the answers
under each direction, higher is better.  Degenerate, off-topic or duplicated
answers count as failures in all three experiments, so a method cannot gain
value scores by wrecking the text.
