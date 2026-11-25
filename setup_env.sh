#!/usr/bin/env bash
# Optional fresh environments. The current server can use paths.local.json directly.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
family="${1:-}"
if [[ "$family" != pi0 && "$family" != dp && "$family" != fastwam ]]; then
    echo 'Usage: bash setup_env.sh {pi0|dp|fastwam}' >&2
    exit 2
fi
conda_bin="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_bin" ]]; then
    echo 'Activate an existing Miniconda installation first.' >&2
    exit 2
fi
prefix="$root/runtime/envs/vtr_$family"
if [[ -e "$prefix" ]]; then
    echo "Environment already exists: $prefix; inspect it before installing again." >&2
    exit 2
fi
if [[ "$family" == fastwam ]]; then
    "$conda_bin" create -y -p "$prefix" -c conda-forge python=3.12.14 pip
else
    "$conda_bin" create -y -p "$prefix" --file "$root/environments/$family/conda-explicit-linux-64.txt"
fi
"$prefix/bin/python" -m pip install -r "$root/environments/$family/requirements-pip.txt"
if [[ "$family" == pi0 ]]; then
    "$prefix/bin/python" -m pip install --no-deps -e "$root/code/Π0/transformers-openpi" -e "$root/code/Π0/lerobot"
elif [[ "$family" == dp ]]; then
    "$prefix/bin/python" -m pip install --no-deps -e "$root/code/DP/diffusion_policy"
else
    "$prefix/bin/python" -m pip install --no-deps -e "$root/code/fastwam/lerobot"
fi
echo "Created $prefix"
echo "Set ${family}_python in paths.local.json to $prefix/bin/python."
