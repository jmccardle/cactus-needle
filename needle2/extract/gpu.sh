#!/usr/bin/env bash
# Run a Needle 2 script on the RTX 4090.
#
#   ./gpu.sh bench_decode_speed.py
#   ./gpu.sh -c 'import jax; print(jax.devices())'
#
# Why this wrapper exists (GPU_NOTES.md:23-44): the box has a system CUDA 12.8 on
# LD_LIBRARY_PATH. jaxlib 0.10.2 dlopens libcusparse.so.12, finds the *system* one,
# and its version check rejects it:
#
#   RuntimeError: Unable to load cuSPARSE. Is it installed?
#
# The fix is to put the pip wheel's own matched CUDA runtime first on the loader path.
# This has to happen before the process starts, so it cannot live inside Python.
#
# JAX_PLATFORMS=cuda also overrides the os.environ.setdefault("JAX_PLATFORMS","cpu")
# pins that several bench scripts carry, without editing them.
set -euo pipefail

VENV=/storage/needle-e1/repo/.venv
SP="$VENV/lib/python3.11/site-packages"

if [[ ! -d "$SP/nvidia" ]]; then
  echo "gpu.sh: no nvidia wheel libs under $SP -- is jax[cuda12] installed?" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}"
export JAX_PLATFORMS=cuda

# Legible OOMs and a meaningful peak_bytes_in_use, instead of JAX grabbing 75% up front.
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}

exec "$VENV/bin/python" -u "$@"
