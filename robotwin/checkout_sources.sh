#!/usr/bin/env bash
set -euo pipefail

ROBOTWIN_WORK=/data/pi_robotwin_vggt
if [[ -f "$HOME/pi_vggt_proxy_env.sh" ]]; then
    source "$HOME/pi_vggt_proxy_env.sh"
fi
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$ROBOTWIN_WORK/sources"

checkout_pinned() {
    local directory="$1" url="$2" revision="$3"
    if [[ ! -d "$directory/.git" && ! -f "$directory/.git" ]]; then
        git init -q "$directory"
        git -C "$directory" remote add origin "$url"
    fi
    if ! git -C "$directory" cat-file -e "$revision^{commit}" 2>/dev/null; then
        timeout 240 git -c http.version=HTTP/1.1 -C "$directory" fetch --depth 1 origin "$revision"
    fi
    if [[ -n "$(git -C "$directory" status --porcelain --untracked-files=no)" ]]; then
        printf 'Refusing to overwrite modified source: %s\n' "$directory" >&2
        return 1
    fi
    git -C "$directory" checkout --detach "$revision"
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]]
}

checkout_pinned "$ROBOTWIN_WORK/sources/RoboTwin" \
    https://github.com/RoboTwin-Platform/RoboTwin.git \
    ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
checkout_pinned "$ROBOTWIN_WORK/sources/RoboTwin/XPolicyLab" \
    https://github.com/XPolicyLab/XPolicyLab.git \
    fa431ecd893ee706883e64fe5fe1464ec8cd928d
git -C "$ROBOTWIN_WORK/sources/RoboTwin" rev-parse HEAD
git -C "$ROBOTWIN_WORK/sources/RoboTwin/XPolicyLab" rev-parse HEAD
