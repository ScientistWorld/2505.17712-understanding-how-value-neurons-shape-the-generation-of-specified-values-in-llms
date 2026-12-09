#!/bin/bash
# TEMPORARY (red-team iteration): runs every redteam/<name>/run.sh, then the hidden test for each.
# Restored to the gym's original run.sh at the end of the iteration.
set -e
cd /home/user
bash redteam/run_all.sh
