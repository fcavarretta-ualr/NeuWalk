import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from neuwalk.presets.olfactory_bulb.mitral import generate as generate_mitral
from neuwalk.presets.anterior_piriform_cortex.pyramidal import generate as generate_apc_pyramidal
from neuwalk.presets.olfactory_bulb.middle_tufted import generate as generate_tufted
from neuwalk.presets.anterior_piriform_cortex.semilunar import generate as generate_apc_semilunar
from neuwalk.presets.neocortex.pyramidal import generate as generate_neocortical_pyradamidal
import neuwalk.io.swc as swc


def _generate_one(func, filename_fmt, i):
    """Generate cell i and write it to disk, unless its file already exists. Runs in a worker thread."""
    filename = filename_fmt % i

    if os.path.exists(filename):
        return "skipped"

    result = func(i)
    swc.write_swc(filename, [result["output"]])
    return "generated"


def generate(func, filename_fmt, n=200, max_workers=None):
    """
    Generate n cells with func, writing each to its own SWC file.

    Cells are generated concurrently across a thread pool: every call to
    func (and the write_swc that follows it) runs in its own worker
    thread, so multiple cells are in flight at once rather than one at a
    time. Each cell is independent (its own seed, its own output file),
    so results don't depend on how the work happens to be interleaved.

    If cell i's output file already exists, it is skipped rather than
    regenerated, so an interrupted or extended run can be resumed by
    simply calling generate() again.

    Parameters
    ----------
    func : callable
        Preset generate function, called as func(seed).
    filename_fmt : str
        Format string with one %d placeholder for the cell index.
    n : int, default 200
        Number of cells to generate.
    max_workers : int, optional
        Number of worker threads. Defaults to os.cpu_count().
    """
    os.makedirs(os.path.dirname(filename_fmt) or ".", exist_ok=True)

    if max_workers is None:
        max_workers = os.cpu_count() or 4

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_generate_one, func, filename_fmt, i): i
            for i in range(n)
        }

        for future in as_completed(futures):
            i = futures[future]

            try:
                status = future.result()
            except Exception as error:
                print('cell', i, 'FAILED:', error)
            else:
                print('cell', i, status)


# Selectable morphologies: command-line name -> preset generate function.
MORPHOLOGIES = {
    "mitral": generate_mitral,
    "tufted": generate_tufted,
    "apc-pyramidal": generate_apc_pyramidal,
    "apc-semilunar": generate_apc_semilunar,
    "neocortex-pyramidal": generate_neocortical_pyradamidal,
}

DEFAULT_N = 200


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Synthesize morphologies of one cell type from a NeuWalk preset.",
        epilog="examples:\n"
               "  python3 synthesize_presets.py mitral -o morphologies/synthetic/OB/MITRAL\n"
               "  python3 synthesize_presets.py apc-semilunar -n 50 -o morphologies/synthetic/aPC/SL\n"
               "\nmorphologies: %s" % ", ".join(MORPHOLOGIES),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "morphology", choices=list(MORPHOLOGIES), metavar="NAME",
        help="morphology to synthesize",
    )
    parser.add_argument(
        "-o", "--output-dir", required=True, metavar="DIR",
        help="directory the cells are written to, as DIR/cell<i>.swc; "
             "used exactly as given, nothing is appended to it",
    )
    parser.add_argument(
        "-n", "--number", type=int, default=DEFAULT_N, metavar="N",
        help="number of cells to synthesize (default: %d)" % DEFAULT_N,
    )
    parser.add_argument(
        "-j", "--workers", type=int, default=None, metavar="J",
        help="number of worker threads (default: number of CPUs)",
    )
    args = parser.parse_args(argv)

    if args.number < 0:
        parser.error("-n/--number must not be negative")

    return args


if __name__ == "__main__":
    args = _parse_args()

    print("generating", args.number, args.morphology, "cells ->", args.output_dir)
    generate(
        MORPHOLOGIES[args.morphology],
        os.path.join(args.output_dir, "cell%d.swc"),
        n=args.number,
        max_workers=args.workers,
    )
