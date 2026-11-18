#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: bash init_workspace.sh /verified/data/mount\n' >&2
    exit 1
fi

data_mount="$(realpath -e -- "$1")"
if [[ ! -d "$data_mount" || "$data_mount" == / || "$data_mount" =~ [[:space:]] ]]; then
    printf 'Use a dedicated data mount without whitespace in its path.\n' >&2
    exit 1
fi
if ! mountpoint -q -- "$data_mount"; then
    printf 'The selected directory is not a mounted data filesystem.\n' >&2
    exit 1
fi
data_source="$(findmnt -n -o SOURCE --target "$data_mount")"
root_source="$(findmnt -n -o SOURCE --target /)"
if [[ -z "$data_source" || "$data_source" == "$root_source" ]]; then
    printf 'The selected mount must use a filesystem separate from the system disk.\n' >&2
    exit 1
fi

work_directory="$data_mount/pi_libero"
user_loader="$HOME/pi_libero_env.sh"
if [[ -e "$work_directory/env.sh" || -e "$user_loader" ]]; then
    printf 'Existing project configuration found; inspect and reuse it instead of overwriting.\n' >&2
    exit 1
fi
mkdir -p "$work_directory"
if [[ ! -w "$work_directory" ]]; then
    printf 'The project directory is not writable by the current user.\n' >&2
    exit 1
fi
mkdir -p "$work_directory/tools" "$work_directory/results"

{
    printf 'export PI_MOUNT=%q\n' "$data_mount"
    printf 'export PI_WORK=%q\n' "$work_directory"
    printf 'PI_EXPECTED_SOURCE=%q\n' "$data_source"
    cat <<'SH'
# Refuse writes when the expected data disk is absent or replaced.
if ! mountpoint -q -- "$PI_MOUNT"; then
    printf 'The project data disk is not mounted.\n' >&2
    return 1
fi
if [[ "$(findmnt -n -o SOURCE --target "$PI_MOUNT")" != "$PI_EXPECTED_SOURCE" ]]; then
    printf 'The mounted data source differs from the project configuration.\n' >&2
    return 1
fi
export PATH="$PI_WORK/tools:$PATH"
export UV_INSTALL_DIR="$PI_WORK/tools"
export UV_NO_MODIFY_PATH=1
export UV_CACHE_DIR="$PI_WORK/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PI_WORK/python"
export UV_TOOL_DIR="$PI_WORK/uv-tools"
export UV_TOOL_BIN_DIR="$PI_WORK/tools"
export UV_PROJECT_ENVIRONMENT="$PI_WORK/openpi/.venv"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$PI_WORK/cache/pip"
export HF_HOME="$PI_WORK/cache/huggingface"
export XDG_CACHE_HOME="$PI_WORK/cache/xdg"
export OPENPI_DATA_HOME="$PI_WORK/models"
export TMPDIR="$PI_WORK/tmp"
export GIT_LFS_SKIP_SMUDGE=1
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export LIBERO_CONFIG_PATH="$PI_WORK/libero_config"
export PYTHONPATH="$PI_WORK/openpi/third_party/libero:$PI_WORK/openpi/packages/openpi-client/src"
export NO_PROXY="localhost,127.0.0.1,0.0.0.0${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SH
} > "$work_directory/env.sh"

printf 'source %q\n' "$work_directory/env.sh" > "$user_loader"
source "$user_loader"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$OPENPI_DATA_HOME" "$TMPDIR"
mkdir -p "$LIBERO_CONFIG_PATH"
printf 'Workspace initialized: %s\n' "$PI_WORK"
printf 'Environment loader: %s\n' "$user_loader"
df -h "$PI_MOUNT"
