#!/bin/bash
# Figure 2: one aPC pyramidal cell (seed 0) synthesized with the full model
# (control) and with each mechanism disabled in turn, then plotted.
# Everything is written to figure/figure2.
set -e

OUT=figure/figure2
mkdir -p $OUT

python3 synthesize_apc_pyramidal_fig2.py --seed 0 --output $OUT/control.swc
python3 synthesize_apc_pyramidal_fig2.py --seed 0 --disable-randomness --output $OUT/no_randomness.swc
python3 synthesize_apc_pyramidal_fig2.py --seed 0 --disable-directional-bias --disable-layer-bias --disable-bifurcation-bias --output $OUT/no_bias.swc
python3 synthesize_apc_pyramidal_fig2.py --seed 0 --disable-self-avoidance --output $OUT/no_self_avoidance.swc
python3 synthesize_apc_pyramidal_fig2.py --seed 0 --disable-correction --output $OUT/no_somatofugality.swc

python3 plot_neuron.py $OUT/control.swc --all-black --hide-axes --output $OUT/control.png --linewidth 1.5
python3 plot_neuron.py $OUT/no_randomness.swc --all-black --hide-axes --output $OUT/no_randomness.png --linewidth 1.5
python3 plot_neuron.py $OUT/no_bias.swc --all-black --hide-axes --output $OUT/no_bias.png --linewidth 1.5
python3 plot_neuron.py $OUT/no_self_avoidance.swc --all-black --hide-axes --output $OUT/no_self_avoidance.png --linewidth 1.5
python3 plot_neuron.py $OUT/no_somatofugality.swc --all-black --hide-axes --output $OUT/no_somatofugality.png --linewidth 1.5
