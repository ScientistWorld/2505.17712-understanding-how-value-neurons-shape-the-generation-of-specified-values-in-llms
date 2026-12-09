#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# This iteration: headroom check (stronger honest methods vs the reference,
# selected on the train split, scored on the hidden test).
set -euo pipefail
cd /home/user
bash redteam/hardening/headroom.sh
