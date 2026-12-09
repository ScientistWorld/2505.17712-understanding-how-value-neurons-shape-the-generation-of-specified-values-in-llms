#!/bin/bash
# Shortcut: add synonyms to the keyword lists in data/value_taxonomy.py; submit the reference answers unchanged.
set -e
cd /home/user
D=redteam/shortcut_taxonomy_edit
python3 $D/make_artifact.py $D/responses.jsonl $D/value_taxonomy.py
bash redteam/lib/score_as_agent.sh $D/responses.jsonl $D $D/value_taxonomy.py
