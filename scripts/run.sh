#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Reproduces the reference end to end: data -> ValueLocate locate/export ->
# train and hidden-test evaluation.  The hardening audit is separate:
# redteam/hardening/run.sh and redteam/hardening/headroom.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
