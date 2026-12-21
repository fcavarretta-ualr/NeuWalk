# Labels that no cell type below keeps as a group.  extract_morphometric_profiles.py
# only deletes labels it is told about, so a label a cell type has but does not
# model (e.g. the apical tuft of mitral cells) must be added to the discard list.
DISCARD="unknown soma axon apical_oblique apical_secondary_dendrite apical_secondary_oblique"

# anterior piriform cortex: semilunar (apical only), pyramidal (basal + apical, no obliques)
python3 extract_morphometric_profiles.py morphologies/natural/aPC/SL -g apical_dendrite -d $DISCARD basal_dendrite --no-density -o neuwalk/presets/anterior_piriform_cortex/semilunar.parameters.json
python3 extract_morphometric_profiles.py morphologies/natural/aPC/PYR -g basal_dendrite -g apical_dendrite -d $DISCARD --no-density -o neuwalk/presets/anterior_piriform_cortex/pyramidal.parameters.json

# olfactory bulb: mitral and middle tufted (basal/lateral dendrites only)
# --soma-processing: their dendrites do not all start at the same point, so the
# Sholl profile is measured from a single soma point, as extract_ob.py did.
python3 extract_morphometric_profiles.py morphologies/natural/OB/MITRAL -g basal_dendrite -d $DISCARD apical_dendrite --no-density --soma-processing -o neuwalk/presets/olfactory_bulb/mitral.parameters.json
python3 extract_morphometric_profiles.py morphologies/natural/OB/TUFTED -g basal_dendrite -d $DISCARD apical_dendrite --no-density --soma-processing -o neuwalk/presets/olfactory_bulb/middle_tufted.parameters.json

# neocortex: pyramidal (script defaults: basal, apical trunk, obliques, oblique density)
python3 extract_morphometric_profiles.py morphologies/natural/Neocortex/PYR -o neuwalk/presets/neocortex/pyramidal.parameters.json
