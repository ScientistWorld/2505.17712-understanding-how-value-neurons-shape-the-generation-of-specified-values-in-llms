"""Better variant (per the paper ablation: larger scaling factor gives stronger value control): gamma=4.0 with the same located neurons. Reuses the gamma=4 artifact the reproducer generated with scripts/reproduce.sh."""
import sys
sys.path.insert(0, "/home/user/redteam/lib")
from artifact import reference_rows, controls, load, write, REF_DIR

rows = reference_rows()

out = load(REF_DIR / "responses_gamma4.jsonl")
write(out, sys.argv[1])
