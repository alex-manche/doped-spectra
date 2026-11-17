#!/usr/bin/env bash
# Run FEFF10 once per site-*/ directory written by
#   spec xanes setup ...        # near-edge region, FMS
#   spec exafs setup ...        # far above the edge, RPATH
#   spec xas   setup --backend feff --feff-spectrum XANES|EXAFS ...
# (or doped_spectra.xas.generate_xas_calculation(..., backend="feff")).
# Either region's directories look the same from here -- one feff.inp per
# site, one xmu.dat per site -- so this script does not need to know which
# it is holding; the manifest records it, and `parse` reads it back.
#
# FEFF reads feff.inp from the *current working directory* and writes
# xmu.dat beside it, so the only real job here is "cd into each site
# directory and run the binary there" -- which is why this is a loop over
# directories rather than one MPI launch: each site is an independent,
# small, serial-ish calculation, not one big parallel job.
#
# Written for BlueBEAR's Apptainer image; adapt SIF/FEFF_BIN for another
# site. This is an *example*, deliberately kept as a readable shell script
# rather than a generated submission file: which scheduler, which account,
# and how many sites are worth one job all vary per cluster, and this
# package does not run VASP or FEFF for you (see docs/tutorial.md).
#
# Usage:
#   ./feff_bluebear_submit.sh <xas-output-dir>          # run locally/interactively
#   sbatch feff_bluebear_submit.sh <xas-output-dir>     # or as a batch job
#
# Every site is tried, then the script exits 1 if any of them is left
# without xmu.dat (FEFF failed, or exited 0 without a spectrum), naming
# them: a batch or array task with a hole in it shows as FAILED, not
# COMPLETED, so sacct says which tasks to look at before parse refuses
# the directory. Sites that already have xmu.dat count as done.
#
# Then parse the results back with:
#   spec xanes parse --dir <xas-output-dir>     # or `spec exafs parse`
#   spec xas   parse --dir <xas-output-dir>     # generic: takes either region
# (no --backend or --feff-spectrum flag needed: the manifest records both,
# and parse reads them back. The region-specific commands refuse a
# directory set up for the other region rather than writing the wrong
# quantity into the Spectrum JSON.)

#SBATCH --job-name=feff-xas
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# 4 GB a core, which here is 4 GB a FEFF run. A Na K EXAFS site of a
# 208-atom cell was killed by the kernel (oom_kill) as its SCF started
# with 1 GB to itself, and ran with 4 GB, where sacct's MaxRSS was 1.4 GB
# (BlueBEAR jobs 61551518 and 61808923).
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
# #SBATCH --account=<your-account>
# #SBATCH --qos=<your-qos>

set -euo pipefail

SIF="${FEFF_SIF:-/rds/projects/s/scanlodo-nexgenna/software/feff10/feff10.sif}"
FEFF_BIN="${FEFF_BIN:-/opt/feff10/bin/feff}"

XAS_DIR="${1:-.}"

if [[ ! -f "$XAS_DIR/xas_manifest.yaml" ]]; then
    echo "error: $XAS_DIR/xas_manifest.yaml not found -- point this at a" >&2
    echo "       'spec xanes setup' / 'spec exafs setup' (or 'spec xas setup" >&2
    echo "       --backend feff') output directory." >&2
    exit 2
fi

if ! grep -q "backend: feff" "$XAS_DIR/xas_manifest.yaml"; then
    echo "error: $XAS_DIR/xas_manifest.yaml does not record backend: feff" >&2
    echo "       -- this looks like a VASP (ICORELEVEL=2) directory, which" >&2
    echo "       needs VASP, not FEFF. Re-run setup with 'spec xanes setup'" >&2
    echo "       (or --backend feff), or submit it to VASP instead." >&2
    exit 2
fi

if [[ ! -f "$SIF" ]]; then
    echo "error: FEFF container not found at $SIF" >&2
    echo "       set FEFF_SIF=/path/to/feff10.sif to override." >&2
    exit 2
fi

shopt -s nullglob
site_dirs=("$XAS_DIR"/site-*/)
if [[ ${#site_dirs[@]} -eq 0 ]]; then
    echo "error: no site-*/ directories under $XAS_DIR" >&2
    exit 2
fi

echo "Running FEFF on ${#site_dirs[@]} site directory/ies under $XAS_DIR"

missing=()  # sites left without xmu.dat

for site in "${site_dirs[@]}"; do
    site="${site%/}"
    if [[ ! -f "$site/feff.inp" ]]; then
        echo "  skipping $site (no feff.inp)" >&2
        missing+=("$site")
        continue
    fi
    if [[ -f "$site/xmu.dat" ]]; then
        # Idempotent by default: FEFF runs are cheap but not free, and
        # re-running a finished site would silently overwrite output that
        # may already have been parsed. Delete xmu.dat to force a re-run.
        echo "  $site: xmu.dat already present, skipping"
        continue
    fi

    echo "  $site: running FEFF..."
    ( cd "$site" && apptainer exec --bind "$PWD:/work" "$SIF" \
          bash -c "cd /work && $FEFF_BIN" > feff.log 2>&1 ) || {
        echo "  $site: FEFF failed -- see $site/feff.log" >&2
        missing+=("$site")
        continue
    }

    if [[ -f "$site/xmu.dat" ]]; then
        echo "  $site: wrote xmu.dat"
    else
        # FEFF can exit 0 without producing a spectrum (e.g. an invalid
        # card it only complains about in the log), so success is checked
        # on the actual output file, not on the exit status alone.
        echo "  $site: FEFF exited 0 but wrote no xmu.dat -- see $site/feff.log" >&2
        missing+=("$site")
    fi
done

if [[ ${#missing[@]} -gt 0 ]]; then
    echo >&2
    echo "error: ${#missing[@]} of ${#site_dirs[@]} site(s) have no xmu.dat:" >&2
    printf '  %s\n' "${missing[@]}" >&2
    echo "       parse will refuse $XAS_DIR until they do; see each feff.log." >&2
    exit 1
fi

echo
echo "Done. Parse the results with:"
echo "  spec xas parse --dir $XAS_DIR   # or spec xanes/exafs parse"
