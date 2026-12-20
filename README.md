<p align="center">
  <img src="banner.svg" alt="NeuWalk — neuron morphology synthesis" width="100%">
</p>

# NeuWalk

NeuWalk is a Python library that synthesizes realistic neuron morphologies.
Using branching-and-annihilating, biased-and-correlated random walks, it
synthesizes dendritic arbors with parameters fit to experimental morphometric
data — Sholl profiles, bifurcation counts, primary dendrite counts — so that
synthetic cells match the statistical properties of their natural
counterparts.

## Why NeuWalk

**It synthesizes from published statistics, not only from reconstructions.**
A Sholl profile reported in a paper is enough to parameterize a synthesis:
NeuWalk estimates branching and annihilation rates from it in closed form, and
the dendritic trees it synthesizes reproduce how the number of branch crossings
varies with distance from the soma. Two further statistics shape the result —
the number of primary dendrites leaving the soma, given as a range, and a
bifurcation count, supplied as an optional constraint and then reproduced
alongside the Sholl profile. All three are routinely reported in the
morphological literature, so original reconstructions are useful when you have
them but are not required — which is what makes the library usable for cell
types whose reconstructions were never published.

**Topology and three-dimensional placement are separate stages.** Deciding
*when* a branch bifurcates is independent of deciding *where* it goes in space.
Start from one of five cell-class presets, inspect its parameters, and change a
directional bias — the branching algorithm underneath is untouched, and nothing
has to be reimplemented to explore a different arbor shape.

This guide covers the essentials: installation, synthesizing a neuron from a
built-in preset, the core concepts behind synthesis, how to reproduce the
published results, and how to build a custom neuron from scratch.

## Installation

NeuWalk requires Python 3.10 or later and depends on `numpy`, `pyomo`, and
`matplotlib`. Fitting a tree's topology to experimental statistics
(`TopologySynthesizer.synthesize`, which the built-in presets also call)
requires a nonlinear solver available to Pyomo, such as
[Ipopt](https://coin-or.github.io/Ipopt/).

Clone the repository, then pick one of the two routes below from inside
its folder.

### Option 1: conda (installs Ipopt too)

```bash
conda env create -f environment.yml
conda activate neuwalk
```

This creates an environment named `neuwalk` with all dependencies, the
Ipopt solver, and NeuWalk itself in editable mode.

### Option 2: pip in a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Ipopt is not installed by pip and must be installed separately so that
the `ipopt` executable is on your `PATH`. On recent Debian and Ubuntu
systems, running `pip install` outside a virtual environment fails with
an `externally-managed-environment` error; the virtual environment above
avoids it.

## Quick start: synthesizing a neuron from a preset

A preset is a cell class whose morphometric parameters have already been
fitted to experimental reconstructions, so one call returns a complete
neuron:

```python
from neuwalk.presets import neocortex
from neuwalk.visualization import plot_morphology

result = neocortex.generate_pyramidal(seed=1234)
plot_morphology(result["output"])
```

That call synthesizes a **thick-tufted pyramidal neuron of layer 5 of rat
neocortex** — an apical trunk, the oblique dendrites branching off it, and a
basal arbor, each with its own branching statistics and its own directional
biases. Its parameters were fitted to reconstructions of that cell type
(Markram et al., 2015; Ramaswamy and Markram, 2015), with Sholl profiles
binned at 50 µm.

`result` is a dict; `result["output"]` is the synthesized soma — a `Section`
at the root of the finished tree. From there you can plot it, write it out,
or measure it:

```python
from neuwalk.io import write_swc

soma = result["output"]
write_swc("pyramidal.swc", [soma])
print(len(list(soma.subtree)), "sections")
```

The `seed` argument makes synthesis reproducible: the same seed returns the
same neuron on any machine, while a range of seeds returns a population whose
statistics match the experimental ones rather than a set of identical copies.

### Presets currently available

Each corresponds to one of the neuron classes validated in the accompanying
paper, with parameters fitted to the reconstructions below — all of them
public on [NeuroMorpho.Org](https://neuromorpho.org).

| Call | Neuron class | Preparation |
| --- | --- | --- |
| `olfactory_bulb.generate_mitral` | Mitral cell (MC) | Mouse main olfactory bulb |
| `olfactory_bulb.generate_middle_tufted` | Middle tufted cell (mTC) | Mouse main olfactory bulb |
| `anterior_piriform_cortex.generate_semilunar` | Semilunar cell (SL) | Rat anterior piriform cortex |
| `anterior_piriform_cortex.generate_pyramidal` | Pyramidal cell (PYR) | Rat anterior piriform cortex |
| `neocortex.generate_pyramidal` | Thick-tufted pyramidal cell (NCPYR) | Layer 5, rat neocortex |

Sources: olfactory bulb, Igarashi et al. (2012); piriform cortex, Bathellier
et al. (2009); neocortex, Markram et al. (2015) and Ramaswamy and Markram
(2015).

Every preset lives under `neuwalk/presets/`, with its parameter JSON beside
it. Open either to see exactly which statistics and which biases produce that
cell class — and to use one as the starting point for a cell class of your
own.

## Core concepts

### Sections and labels

The basic building block is a **section**: a single unbranched piece of
neurite, holding an array of 3D points and a **label** identifying what
kind of section it is (`"soma"`, `"basal_dendrite"`, `"apical_dendrite"`,
`"axon"`, and so on). A neuron is a tree of connected sections rooted at
a soma.

Two section classes are used, one at each stage of synthesis:

- `neuwalk.core.topology.SectionSynthesizer` — an abstract, geometry-free
  section used while fitting branching statistics.
- `neuwalk.core.morphology.SectionSynthesizer` — the concrete, 3D-point
  section that synthesis actually produces.

Both, and `Section` itself, share the same tree interface: `.label`,
`.parent`, `.children`, `.subtree`, `.connect(...)`.

### Two-stage synthesis

Synthesizing a neuron happens in two stages:

1. **Topology** (`neuwalk.synthesis.TopologySynthesizer`) decides *when*
   a section elongates, bifurcates or annihilates, and how many primary
   dendrites a tree starts with, fit to experimental Sholl plots,
   bifurcation counts, and primary dendrite count ranges. The result is
   an abstract tree with no 3D geometry yet.
2. **Morphology** (`neuwalk.synthesis.MorphologySynthesizer`) walks that
   topology and synthesizes it in 3D space, one step at a time, steered
   by whatever elongation and bifurcation biases you supply.

```python
from neuwalk.random import Random
from neuwalk.synthesis import TopologySynthesizer, MorphologySynthesizer

topology = TopologySynthesizer(
    rng=Random(seed=1),
    step_size=1.0,
    bin_size=10.0,
    label="basal_dendrite",
    sholl_plot={"mean": [4, 6, 5, 2], "std": [1, 1, 1, 1]},
    bifurcation_count={"mean": 8, "std": 2},
    primary_count_range={"min": 3, "max": 6},
)
topology.synthesize_progressive()

morphology = MorphologySynthesizer(
    topology=topology.soma,
    rng=Random(seed=2),
)
soma = morphology.synthesize()
```

### Biases

Biases are what turn an abstract branching tree into a shape. At each step of
the walk the next direction is derived from the previous one — this is what
makes the walk *correlated*, and what gives trajectories gradual turns rather
than erratic ones — then steered by whatever biases apply, then perturbed by
a random component. Changing the biases changes the arbor's shape without
touching its branching statistics.

They are phenomenological rather than mechanistic: a tip behaves like a
growth cone, and a bias stands in for the guidance cues that would steer one.
That is what makes them inferable from a published figure — an arbor that is
flat was confined to a layer; one that fans evenly outward from the soma was
pushed away from it.

There are two families:

- **Elongation biases** apply at every step, steering where a section goes.
- **Bifurcation biases** apply only at branch points, setting the plane the
  split happens in and the directions of the two offspring.

Both are looked up from a registry by name:

```python
from neuwalk.synthesis.morphology import biases

self_avoidance = (
    biases.get_elongation("sibling_repulsion", 25.0, -2)
    + biases.get_elongation("nonrelated_repulsion", 25.0, -2)
)
bifurcation_bias = biases.get_bifurcation("radial_torsion", 1.0)

morphology = MorphologySynthesizer(
    topology=topology.soma,
    rng=Random(seed=2),
    elongation_bias=self_avoidance,
    bifurcation_bias=bifurcation_bias,
)
```

**Composing them.** Elongation biases add with `+`, as above, giving a linear
combination — so several influences act at once: self-avoidance between
branches, an outward push from the soma, and a boundary holding the arbor
inside a layer.

**Distance dependence.** The two numbers after the name are `K` and `n`, which
set how a bias's intensity varies with distance from its source — the soma, a
neighboring dendrite, a surface. Intensity follows a Hill function,

```
F(d) = 1 / (1 + (K/d)ⁿ)
```

where `K` is the half-maximal distance and `n` the Hill coefficient. A
negative `n` makes the bias strongest at its source and fade with distance:
`K = 25`, `n = -2` means full strength on contact and half strength 25 µm
away, which is what repulsion between neighboring branches calls for. A
positive `n` reverses the dependence, so the bias instead grows with distance.

**What is registered.** Grouped by the effect they produce:

| Effect | Biases |
| --- | --- |
| Outward orientation away from the soma (somatofugality) | `root_repulsion`, `plane_boundary` |
| Self-avoidance between branches | `sibling_repulsion`, `parent_repulsion`, `nonrelated_repulsion`, `all_sections_repulsion` |
| Confinement to a region, and spatial competition | `plane_boundary`, `ellipsoid_boundary`, `truncated_cone_boundary`, `attraction` |
| Branching angle and bifurcation plane | `radial_torsion`, `cross_torsion`, `internal_branch` |

As worked examples: the mitral and middle tufted presets confine basal
dendrites between two ellipsoidal surfaces approximating the external
plexiform layer, which keeps each cell type in its own sublamina and gives
the arbor its characteristic curvature; the piriform and neocortical presets
use pairs of parallel `plane_boundary` biases to hold dendrites within a slab,
with `root_repulsion` supplying somatofugality.

See `neuwalk/presets/` for each configuration in full, and
`neuwalk/synthesis/morphology/biases/elongation/` and `.../bifurcation/` for
every bias that's registered.

### Synthesizing several labels together

A single `MorphologySynthesizer` can synthesize primary sections of
*different* labels under one shared soma, all in one call. Any
parameter that would otherwise apply uniformly — `elongation_bias`,
`bifurcation_bias`, `theta`, `phi`, `axis_direction`, `centrifugal`,
`max_angle`, and more — can instead be given as a dict keyed by label:

```python
morphology = MorphologySynthesizer(
    topology=merged_topology,  # a soma with both labels as children
    rng=Random(seed=2),
    elongation_bias={
        "apical_dendrite": apical_bias,
        "basal_dendrite": basal_bias,
    },
    axis_direction={
        "apical_dendrite": [0, 0, 1],
        "basal_dendrite": [0, 0, -1],
    },
)
soma = morphology.synthesize()
```

Each section resolves its own value from these dicts by its own label,
falling back to a `"default"` entry when one is present. This is how the
built-in presets synthesize a cell's apical and basal dendrites, along
with any obliques grafted onto them, using a single synthesizer. See
`neuwalk/presets/neocortex/_generation.py` for a complete example,
including `neuwalk.core.topology.merge_trees` for combining two
independently-fit topologies into one shared soma, and
`neuwalk.core.topology.connect_internal_branches` for grafting one tree
onto another as internal branches (e.g. oblique dendrites).

## Reproducing the published results

Each of the five neuron classes validated in the accompanying paper
corresponds to one preset, parameterized from the experimental
reconstructions described there:

| Neuron class in the paper | Preset function |
| --- | --- |
| Middle tufted cell (mTC) | `olfactory_bulb.generate_middle_tufted` |
| Mitral cell (MC) | `olfactory_bulb.generate_mitral` |
| Semilunar cell (SL) | `anterior_piriform_cortex.generate_semilunar` |
| Piriform pyramidal cell (PYR) | `anterior_piriform_cortex.generate_pyramidal` |
| Neocortical pyramidal cell (NCPYR) | `neocortex.generate_pyramidal` |

Every preset reads its morphometric targets — Sholl profile, bifurcation
count, primary dendrite count — from a JSON parameter file shipped
alongside it. Those files were produced from the experimental
reconstructions with `neuwalk.analysis`, so a preset can be re-derived
for a new dataset without touching the synthesis code.

Synthesis is deterministic given a seed, so a fixed set of seeds
reproduces the same population on any machine:

```python
from neuwalk.presets import anterior_piriform_cortex as apc

population = [apc.generate_semilunar(seed=s)["output"] for s in range(100)]
```

The statistics reported in the paper — Sholl intersections, bifurcation
counts and total dendritic length, each as a mean and variance compared
against the natural population — are extracted with `neuwalk.analysis`
(see **Where to go next** below). The published comparison used
two-tailed bootstrap tests with 10,000 resamples at α = 0.01, Bonferroni
corrected across Sholl bins.

## Reading and writing SWC files

SWC is the standard interchange format for neuron morphologies — the one
NeuroMorpho.Org distributes, and the one simulators and analysis toolkits
read. Writing a synthetic neuron to SWC is therefore how it leaves NeuWalk
and enters the rest of a modeling pipeline.

```python
from neuwalk.io import read_swc, write_swc

roots = read_swc("morphology.swc")
write_swc("output.swc", [soma])
```

`read_swc` returns a **list** of root sections, because one file may hold
more than one neuron; `write_swc` takes the same shape, which is why the
single soma above is wrapped in a list. Section labels survive the round
trip, so a morphology read back in can be filtered, measured or re-plotted
by label exactly as a synthesized one can.

This is the bridge in both directions. Reading brings experimental
reconstructions in, which is how `neuwalk.analysis` derives the morphometric
targets a preset is built from. Writing takes synthetic populations out —
to a simulator, to a morphometrics package, or to disk as the reproducible
artifact behind a figure.

## Visualizing

Looking at a neuron is the fastest way to tell whether a bias combination is
doing what you intended. Branching statistics can be right while the arbor is
the wrong shape entirely — dendrites crossing each other when self-avoidance
is too weak, or an arbor escaping the layer it should be confined to — and
those are obvious on sight long before they show up in a Sholl profile.

```python
from neuwalk.visualization import plot_morphology

plot_morphology(soma, section_colors={"basal_dendrite": "tab:blue"})
```

`plot_morphology` draws the tree in an interactive three-dimensional view
that can be rotated to inspect an arbor from any angle. `section_colors` maps
a label to any matplotlib color; labels you leave out keep their default, so
colouring one arbor type is enough to check it against the rest. In a script
rather than a notebook, call `matplotlib.pyplot.show()` afterwards to keep
the window open.

For morphologies already on disk, `morphplot.py` does the same from the
command line without writing any Python — see **Command-line utilities**
below. For publication figures, write the morphology to SWC and render it in
a dedicated tool; this view is built for checking your work, not for
typesetting.

## Where to go next

- `neuwalk/presets/` — complete, real-world examples of a full pipeline:
  loading experimental parameters from JSON, fitting topologies,
  composing biases, and synthesizing multi-label morphologies.
- `neuwalk/synthesis/morphology/biases/` — every available elongation
  and bifurcation bias.
- `neuwalk/analysis/` — extracting statistics (Sholl plots, bifurcation
  counts) from existing morphologies, to calibrate new presets.

## Package contents: `neuwalk.synthesis`

### `neuwalk.synthesis.morphology`

- `MorphologySynthesizer` — described above, the class that walks a
  topology and synthesizes it in 3D space.
- `neuwalk.synthesis.morphology.biases` — the bias registry
  (`get_elongation`, `get_bifurcation`), backed by:
  - **Elongation biases**: `attraction`, `ellipsoid_boundary`,
    `plane_boundary`, `sibling_repulsion`, `parent_repulsion`,
    `all_sections_repulsion`, `nonrelated_repulsion`, `root_repulsion`,
    `truncated_cone_boundary`.
  - **Bifurcation biases**: `radial_torsion`, `internal_branch`,
    `cross_torsion`.

### `neuwalk.synthesis.topology`

- `TopologySynthesizer` — described above, the class that fits a
  tree's branching statistics.
- `synthesize_progressive` — the algorithm behind
  `TopologySynthesizer.synthesize_progressive`. It fits a tree one
  Sholl bin at a time; when a bin's intersection count falls outside
  its allowed range, the tree is rolled back and that bin retried,
  progressively expanding the rollback window over earlier bins if
  attempts keep failing.
- `neuwalk.synthesis.topology.sampling.EventSampler` — samples *when*
  a section bifurcates or annihilates, from radial event densities.
- `neuwalk.synthesis.topology.sampling.estimation` — `event_rates` and
  `initial_count_pmf`, which fit those event densities and the
  initial primary dendrite count distribution to experimental Sholl
  data. Used internally by `TopologySynthesizer`; not usually called
  directly.

## Command-line utilities

Two standalone scripts at the repository root work with SWC files
directly, outside of the synthesis pipeline.

### `morphplot.py`

Loads an SWC file and plots it in 3D:

```bash
python morphplot.py path/to/morphology.swc --color-sections
```

`--color-sections` colors each section by its SWC label (soma black,
axon red, basal dendrite blue, apical dendrite green).

### `morphlabeler.py`

An interactive Matplotlib viewer for relabeling sections by hand:

```bash
python morphlabeler.py path/to/morphology.swc
```

Run without a path to pick a file from a dialog instead. Click a
section to select it, choose a new label from the radio-button panel,
apply it to just that section or to its whole subtree, and save the
edited morphology back to an SWC file — all without leaving the 3D
view.

## How to cite

If you use NeuWalk in published work, please cite both the software and
the paper. Machine-readable metadata is in
[`CITATION.cff`](CITATION.cff), which GitHub's "Cite this repository"
button reads directly.

> Cavarretta, F. (2026). *NeuWalk: A Python Library for Data-Driven Synthesis
> of Neuron Morphologies Using Random Walks.* bioRxiv.
> [10.64898/2026.09.25.754566](https://doi.org/10.64898/2026.09.25.754566)

## License

NeuWalk is distributed under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You may share and adapt the material, including commercially, provided
you give appropriate credit, link to the license, and indicate whether
changes were made. See [`LICENSE`](LICENSE) for the full legal code.
