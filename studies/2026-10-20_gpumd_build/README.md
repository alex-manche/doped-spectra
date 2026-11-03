# Building GPUMD's nep and gpumd on BlueBEAR (prepared, not submitted)

## What

`build.sh` clones GPUMD, builds `nep`, `gpumd` and `gpumd_replica` against
BEAR's own CUDA module, smoke-tests the two we need, and prints the two
environment variables calorine reads to find them.

- Lands in `/rds/projects/s/scanlodo-nexgenna/software/GPUMD`, not `$HOME`
  (the home quota was already too small for the MACE model cache).
  `GPUMD_PREFIX` overrides it.
- `-arch=sm_80`. The makefile's own default is `sm_60`; A100-80 and A30, the
  GPUs on BlueBEAR's icelake nodes, are both GA100, compute capability 8.0.
  `CUDA_ARCH` is a plain `=` assignment in the makefile, so `make
  CUDA_ARCH=...` overrides it and the file is never edited.
- Records the GPUMD commit it built into `gpumd_commit.txt`: a model's
  provenance needs to name the binary that trained it, not just the model.

## Why this is a GPU job and not a login-node build

`nvcc` compiles without a GPU, so the build itself does not need one. Two
things argue for a GPU node anyway:

- **BEAR Apps modules are built per CPU architecture.** The A100 nodes are
  EL8-icelake; `bear-pg-login06` need not be. Building where the binaries
  will run avoids a module set that resolves on the login node and not on
  the compute node.
- **It lets the build prove itself.** The smoke test runs `nep` and `gpumd`
  with no input in an empty directory. They *must* fail — there is nothing
  to read — but the failure has to be a complaint about a missing `nep.in`
  or `run.in`, not `error while loading shared libraries` or `no
  CUDA-capable device`. That distinction is the only thing a build can be
  asked to prove without a training set, and it needs a real GPU to make
  it.

An hour and 8 cores is generous for a `make -j8` of this size.

## What it needs from you

Nothing: `--account=scanlodo-nexgenna`, `--qos=bbgpu` and
`--gres=gpu:a100_80:1` are all in the header, the last two being the lines
`studies/2026-10-15_vCd0_mlip/finetune.sh` already uses for BlueBEAR's
A100-80 nodes.

## If the CUDA module name has moved

`build.sh` tries these pairs, newest first, and stops at the first that
loads: `bear-apps/2025b CUDA/12.9.1`, `bear-apps/2024a CUDA/12.6.0`,
`bear-apps/2023a CUDA/12.6.0`, `bear-apps/2022a CUDA/11.7.0`. All four are
listed on BEAR Apps, but the set does get retired. If none loads, the job
prints how to find the current name:

```bash
module purge && module avail bear-apps
module load bear-apps/2025b && module avail CUDA
```

and then takes an exact pair, tried on its own so a typo is an error rather
than a quiet fall-back to a different CUDA:

```bash
sbatch --export=ALL,CUDA_MODULE="bear-apps/2025b CUDA/12.9.1" build.sh
```

`--export=ALL,...` because sbatch may not pass the login shell's exports on
— the lesson of job 57840336, where an unset `POTCAR_SOURCE` ended an
array before VASP started.

## Run it

```bash
cd /rds/projects/s/scanlodo-nexgenna/doped-spectra
git pull
cd studies/2026-10-20_gpumd_build
sbatch build.sh
```

Then, on success:

```bash
export CALORINE_NEP_COMMAND=/rds/projects/s/scanlodo-nexgenna/software/GPUMD/src/nep
export CALORINE_GPUMD_COMMAND=/rds/projects/s/scanlodo-nexgenna/software/GPUMD/src/gpumd
spec info
```

Both should read `[OK]`. Putting those two lines in the `toolbox` env's
activate script makes it stick.

## What this does and does not unlock

`nep` and `gpumd` are needed to **train** a model and to run **MD** — the
training work and the finite-temperature path. They are *not* needed to
evaluate a trained model: calorine's own `CPUNEP` does that on a CPU, which
is the whole harmonic path, and is how NEP89 was measured in
`../2026-10-20_nep89_cdte/` with no GPU at all. So `spec info` showing
calorine `[OK]` and both binaries `[MISSING]` is a working state, not a
broken one, and `backends/nep.py` reports the two halves separately for
that reason.

## Cost

A few minutes of one GPU. The clone is about 100 MB; the build is the bulk
of the hour's request and has no measurement here to compare against —
this is the first GPUMD build on this system.
