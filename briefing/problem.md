# Problem Definition

## Research Question

Which internal components of a language model causally control its expression
of broad human value orientations, and how should they be edited to steer
generation?  The benchmark asks for an intervention on the FFN neurons of a
fixed model that reliably increases or decreases how strongly open-ended
answers express each of four higher-order Schwartz value dimensions: Openness
to Change, Self-Transcendence, Conservation and Self-Enhancement.

## Why It Matters

LLMs express social and ethical preferences, but behavioural evaluation alone
does not show where those orientations are represented or whether they can be
controlled.  A good solution gives a reusable, inspectable handle on value
expression inside the model.

## Success Criteria

Under the positive direction, answers to everyday situational questions should
express the target value more than the unedited model; under the negative
direction, less.  Both must hold without breaking the answers: degenerate,
off-topic or low-quality text counts as a failure, and judged text quality is
scored.  Arbitrary edits of the same size (a random-neuron control) should not
produce the same directional shift.
