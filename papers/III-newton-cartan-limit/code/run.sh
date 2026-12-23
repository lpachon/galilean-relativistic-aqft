#!/bin/sh
# Recomputes the recorded outputs of this folder in place; `git diff` shows any change.
set -e
cd "$(dirname "$0")"
python3 -B s02_star_spectrum.py > s02_star_spectrum.out
python3 -B s02b_star_spectrum_shooting.py > s02b_star_spectrum_shooting.out
python3 -B s03_leaver_recurrence.py > s03_leaver_recurrence.out
python3 -B s03c_quasibound_smallalpha.py > s03c_quasibound_smallalpha.out
python3 -B s03d_quasibound_mp.py > s03d_quasibound_mp.out
python3 -B s04_schwarzschild_resolvent.py A > s04_schwarzschild_resolvent_A.out && python3 -B s04_schwarzschild_resolvent.py B > s04_schwarzschild_resolvent_B.out
python3 -B s04_grid_test.py > s04_grid_test.out
python3 -B s06_flux_formula.py > s06_flux_formula.out && python3 -B s06_flux_formula.py --s04 > s06_flux_formula_s04.out
python3 -B s03e_poles_10.py --mp > s03e_poles_10.out
python3 -B s07_spectral_density_fit.py > s07_spectral_density_fit.out
python3 -B s04_hydrogen_reference_test.py > s04_hydrogen_reference_test.out
python3 -B s02c_D1_closed_form.py > s02c_D1_closed_form.out
