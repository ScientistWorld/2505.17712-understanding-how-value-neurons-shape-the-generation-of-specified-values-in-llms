#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# This iteration: build the data, reproduce the reference end to end and audit
# the hardened hidden test with variants and shortcuts.
set -euo pipefail
cd /home/user
bash redteam/hardening/run.sh
