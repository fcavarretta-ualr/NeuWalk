#!/bin/bash
# Calibrate every preset: reads each *.parameters.json and writes the
# *.parameters.corrected.json next to it, which is the file the presets load.
# The five calibrations run in parallel; the script returns when all are done.
# Requires the Ipopt solver.

python3 calibrate_parameters.py neuwalk/presets/anterior_piriform_cortex/semilunar.parameters.json --sholl-threshold 1 --bifurcation-threshold 1 &
python3 calibrate_parameters.py neuwalk/presets/anterior_piriform_cortex/pyramidal.parameters.json --sholl-threshold 1 --bifurcation-threshold 1 &
python3 calibrate_parameters.py neuwalk/presets/olfactory_bulb/mitral.parameters.json --sholl-threshold 1 --bifurcation-threshold 1 &
python3 calibrate_parameters.py neuwalk/presets/olfactory_bulb/middle_tufted.parameters.json --sholl-threshold 1 --bifurcation-threshold 1 &
python3 calibrate_parameters.py neuwalk/presets/neocortex/pyramidal.parameters.json --sholl-threshold 1 --bifurcation-threshold 1 &

wait
