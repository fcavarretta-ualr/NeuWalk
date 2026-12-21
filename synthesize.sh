# Synthesize the preset morphologies into morphologies/synthetic, using the same
# directory structure as morphologies/natural.
# Cells whose file already exists are skipped, so an interrupted run can be resumed.

# number of cells per cell type
N=200

# anterior piriform cortex: semilunar, pyramidal
python3 synthesize_presets.py apc-semilunar -n $N -o morphologies/synthetic/aPC/SL
python3 synthesize_presets.py apc-pyramidal -n $N -o morphologies/synthetic/aPC/PYR

# olfactory bulb: mitral and middle tufted
python3 synthesize_presets.py mitral -n $N -o morphologies/synthetic/OB/MITRAL
python3 synthesize_presets.py tufted -n $N -o morphologies/synthetic/OB/TUFTED

# neocortex: pyramidal
python3 synthesize_presets.py neocortex-pyramidal -n $N -o morphologies/synthetic/Neocortex/PYR
