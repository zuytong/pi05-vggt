#!/usr/bin/env bash
set -euo pipefail

source "$HOME/pi_libero_env.sh"
revision=215abfb217dbac7d5f1273282331b9b1866c0479
repository="$PI_WORK/openpi"
origin=https://github.com/Physical-Intelligence/openpi.git

# Preserve existing work and reject an unrelated checkout.
if [[ -e "$repository" ]]; then
    if [[ ! -d "$repository/.git" ]]; then
        printf 'Existing directory is not an expected Git checkout: %s\n' "$repository" >&2
        exit 1
    fi
    if [[ "$(git -C "$repository" remote get-url origin)" != "$origin" ]]; then
        printf 'Existing repository has an unexpected origin.\n' >&2
        exit 1
    fi
    if ! repository_status="$(git -C "$repository" status --porcelain)"; then
        printf 'Could not inspect repository changes; leaving it untouched.\n' >&2
        exit 1
    fi
    if [[ -n "$repository_status" ]]; then
        printf 'Existing repository has local changes; leaving it untouched.\n' >&2
        exit 1
    fi
else
    git init "$repository"
    git -C "$repository" remote add origin "$origin"
fi

cd "$repository"
git config http.version HTTP/1.1

# Fetch only the required revision instead of the complete branch history.
fetched=false
if git cat-file -e "$revision^{commit}" 2>/dev/null \
    && git fsck --connectivity-only --no-dangling "$revision" >/dev/null 2>&1; then
    fetched=true
else
    for attempt in 1 2 3; do
        printf 'Fetching pinned revision (attempt %s/3).\n' "$attempt"
        if timeout 180 git -c http.lowSpeedLimit=1 -c http.lowSpeedTime=120 fetch --depth=1 origin "$revision"; then
            fetched=true
            break
        fi
    done
fi
if [[ "$fetched" != true ]]; then
    printf 'Source download failed; no evaluation records were updated.\n' >&2
    exit 1
fi
git checkout --detach "$revision"

git submodule init

# A normal submodule clone downloads its branch tip before fetching an older pin.
for submodule in third_party/aloha third_party/libero; do
    submodule_revision="$(git rev-parse "HEAD:$submodule")"
    submodule_origin="$(git config -f .gitmodules --get "submodule.$submodule.url")"
    mkdir -p "$repository/.git/modules/${submodule%/*}"
    git init --separate-git-dir="$repository/.git/modules/$submodule" "$repository/$submodule"
    if existing_origin="$(git -C "$submodule" remote get-url origin 2>/dev/null)"; then
        if [[ "$existing_origin" != "$submodule_origin" ]]; then
            printf 'Unexpected submodule origin: %s\n' "$submodule" >&2
            exit 1
        fi
    else
        git -C "$submodule" remote add origin "$submodule_origin"
    fi
    git -C "$submodule" config http.version HTTP/1.1
    fetched=false
    source_cache="$PI_WORK/tmp/source-cache/${submodule##*/}.git"
    if git -C "$submodule" cat-file -e "$submodule_revision^{commit}" 2>/dev/null \
        && git -C "$submodule" fsck --connectivity-only --no-dangling "$submodule_revision" >/dev/null 2>&1; then
        fetched=true
    elif [[ -d "$source_cache" ]]; then
        if [[ "$(git -C "$source_cache" remote get-url origin)" != "$submodule_origin" \
            || "$(git -C "$source_cache" rev-parse refs/heads/pinned)" != "$submodule_revision" ]]; then
            printf 'Transferred source cache does not match the required origin and revision.\n' >&2
            exit 1
        fi
        printf 'Importing %s from the transferred Git cache.\n' "$submodule"
        git -C "$submodule" fetch --depth=1 "$source_cache" "$submodule_revision"
        git -C "$submodule" fsck --connectivity-only --no-dangling "$submodule_revision"
        fetched=true
    else
        for attempt in 1 2 3; do
            printf 'Fetching %s at %s (attempt %s/3).\n' "$submodule" "$submodule_revision" "$attempt"
            if timeout 180 git -C "$submodule" -c http.lowSpeedLimit=1 -c http.lowSpeedTime=120 \
                fetch --depth=1 origin "$submodule_revision" \
                && git -C "$submodule" fsck --connectivity-only --no-dangling "$submodule_revision"; then
                fetched=true
                break
            fi
        done
    fi
    if [[ "$fetched" != true ]]; then
        printf 'Submodule download failed; no evaluation records were updated.\n' >&2
        exit 1
    fi
    git -C "$submodule" checkout --detach "$submodule_revision"
done
timeout 180 git -c http.version=HTTP/1.1 submodule update --init --recursive --depth=1

[[ "$(git rev-parse HEAD)" == "$revision" ]]
test -s uv.lock
test -s examples/libero/main.py
test -s third_party/libero/libero/libero/benchmark/__init__.py
submodule_status="$(git submodule status --recursive)"
if [[ -z "$submodule_status" || "$submodule_status" =~ (^|$'\n')[-+U] ]]; then
    printf 'Submodules are missing or do not match the pinned revisions.\n' >&2
    exit 1
fi

mkdir -p "$PI_WORK/results"
git rev-parse HEAD > "$PI_WORK/results/openpi-commit.txt"
printf '%s\n' "$submodule_status" > "$PI_WORK/results/submodule-commits.txt"
uv --version > "$PI_WORK/results/uv-version.txt"
cp uv.lock "$PI_WORK/results/uv.lock"
printf 'SOURCE_CHECKOUT_VERIFIED\n'
git rev-parse HEAD
printf '%s\n' "$submodule_status"
