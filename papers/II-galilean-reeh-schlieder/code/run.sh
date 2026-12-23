#!/bin/sh
# Recomputes the recorded outputs of this folder in place; `git diff` shows any change.
set -e
cd "$(dirname "$0")"
python3 -B pair_potential_net.py > pair_potential_net.out
python3 -B v01_prop3_matrix_element.py > v01_prop3_matrix_element.out
python3 -B s03_energy_bounded_locality.py > s03_energy_bounded_locality.out
python3 -B v02_lemmaA3_gap_function.py > v02_lemmaA3_gap_function.out
