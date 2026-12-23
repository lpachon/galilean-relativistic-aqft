#!/bin/sh
# Recomputes the recorded outputs of this folder in place; `git diff` shows any change.
set -e
cd "$(dirname "$0")"
python3 -B s05_coulomb_diffraction.py > s05_coulomb_diffraction.out
python3 -B s05b_coulomb_closed_form.py > s05b_coulomb_closed_form.out
