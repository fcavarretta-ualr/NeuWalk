#!/bin/bash
# Figures 3 to 7: for each cell type, a natural cell, a synthetic cell and the
# natural vs synthetic Sholl plots.  Each figure is written to its own folder
# under figure/.  Run synthesize.sh first to create morphologies/synthetic.
set -e

NAT=morphologies/natural
SYN=morphologies/synthetic

# figure 3: olfactory bulb middle tufted cells
FIG3=figure/figure3
mkdir -p $FIG3
python3 plot_neuron.py $NAT/OB/TUFTED/TT5.CNG.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d yz --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG3/tufted-tt5-yz.png --hide-axes
python3 plot_neuron.py $NAT/OB/TUFTED/TT5.CNG.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d xy --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG3/tufted-tt5-xy.png --hide-axes
python3 plot_neuron.py $SYN/OB/TUFTED/cell0.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d xy --hide-axes --rotate-axis z --rotate-degree -180 --output $FIG3/tufted-cell0-xy.png
python3 plot_neuron.py $SYN/OB/TUFTED/cell0.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d xz --hide-axes --rotate-axis z --rotate-degree -180 --output $FIG3/tufted-cell0-xz.png
python3 compare_sholl_plots.py $NAT/OB/TUFTED $SYN/OB/TUFTED --xlim -0 1600 --ylim 0 25 --font-size 9 --output $FIG3/tufted-sholl-plot.png --exclude apical_dendrite --x-ticks 9 --y-ticks 6

# figure 4: olfactory bulb mitral cells
FIG4=figure/figure4
mkdir -p $FIG4
python3 plot_neuron.py $NAT/OB/MITRAL/2M2.CNG.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d yz --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG4/mitral-2m2-yz.png --hide-axes
python3 plot_neuron.py $NAT/OB/MITRAL/2M2.CNG.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d xy --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG4/mitral-2m2-xy.png --hide-axes
python3 plot_neuron.py $SYN/OB/MITRAL/cell6.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d yz --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG4/mitral-cell6-yz.png --hide-axes
python3 plot_neuron.py $SYN/OB/MITRAL/cell6.swc --ylim -1050 1050 --xlim -1050 1050 --zlim -1050 1050 --plot-2d xy --align-principal-axes --rotate-axis x --rotate-degree -90 --output $FIG4/mitral-cell6-xy.png --hide-axes
python3 compare_sholl_plots.py $NAT/OB/MITRAL $SYN/OB/MITRAL --xlim -0 1600 --ylim 0 25 --font-size 9 --output $FIG4/mitral-sholl-plot.png --exclude apical_dendrite --x-ticks 9 --y-ticks 6

# figure 5: anterior piriform cortex semilunar cells
FIG5=figure/figure5
mkdir -p $FIG5
python3 plot_neuron.py $NAT/aPC/SL/d080421a-100.CNG.swc --labels apical_dendrite --plot-2d xz --align-principal-axes --rotate-degrees -5 --rotate-axis y --zlim 0 400 --xlim -200 200 --hide-axes --output $FIG5/sl-d080421a.png
python3 plot_neuron.py $SYN/aPC/SL/cell0.swc --labels apical_dendrite --plot-2d xz --zlim 0 400 --xlim -200 200 --hide-axes --output $FIG5/sl-cell0.png
python3 compare_sholl_plots.py $NAT/aPC/SL $SYN/aPC/SL --xlim -0 450 --ylim 0 20 --font-size 9 --exclude basal_dendrite --x-ticks 10 --y-ticks 5 --output $FIG5/sl-sholl-plot.png

# figure 6: anterior piriform cortex pyramidal cells
FIG6=figure/figure6
mkdir -p $FIG6
python3 plot_neuron.py $NAT/aPC/PYR/d080414a-100.CNG.swc --labels apical_dendrite basal_dendrite --plot-2d xz --align-principal-axes --zlim -400 650 --xlim -525 525 --hide-axes --output $FIG6/apcpyr-d080414a.png
python3 plot_neuron.py $SYN/aPC/PYR/cell2.swc --labels apical_dendrite basal_dendrite --plot-2d xz --align-principal-axes --zlim -400 650 --xlim -525 525 --hide-axes --output $FIG6/apcpyr-cell2.png
python3 compare_sholl_plots.py $NAT/aPC/PYR $SYN/aPC/PYR --xlim -800 800 --ylim 0 30 --font-size 9 --x-ticks 9 --y-ticks 4 --output $FIG6/apcpyr-sholl-plot.png --exclude-oblique

# figure 7: neocortex pyramidal cells
FIG7=figure/figure7
mkdir -p $FIG7
python3 plot_neuron.py $NAT/Neocortex/PYR/C261296A-P1.CNG.swc --zlim -200 1000 --xlim -600 600 --plot-2d xz --align-principal-axes --output $FIG7/neopyr-C261296A-P1-xz.png --hide-axes
python3 plot_neuron.py $SYN/Neocortex/PYR/cell46.swc --zlim -200 1000 --xlim -600 600 --plot-2d xz --align-principal-axes --output $FIG7/neopyr-cell46-xz.png --hide-axes
python3 compare_sholl_plots.py $NAT/Neocortex/PYR $SYN/Neocortex/PYR --xlim -400 1200 --ylim 0 40 --font-size 9 --x-ticks 9 --y-ticks 5 --output $FIG7/neopyr-sholl-plot.png
