#!/usr/bin/env bash
# Run in your own interactive SSH session. Download only, never submit.
set +x
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../../.." && pwd)
vcc="${VCC_BIN:-$root/../df/cli/bin/vcc}"
dest="${VCC_DEST:-$root/../df/official}"
if [[ $# -gt 0 && $1 = --check ]]; then
    "$vcc" --version
    "$vcc" datasets download --help >/dev/null
    printf 'Download destination: %s\n' "$dest"
    exit 0
fi
[[ -t 0 ]] || { echo "Interactive terminal required" >&2; exit 1; }
trap 'unset VCC_TOKEN' EXIT
read -r -s -p 'VCC API key (hidden): ' VCC_TOKEN
printf '\n'
[[ -n $VCC_TOKEN ]] || exit 1
export VCC_TOKEN
"$vcc" whoami
"$vcc" datasets list
read -r -p 'Download [v]alidation, [f]inal, [b]oth, or [q]uit? ' phase
case "$phase" in
    v) sets="controls" ;;
    f) sets="controls-final" ;;
    b) sets="controls controls-final" ;;
    *) exit 0 ;;
esac
for dataset in $sets; do
    mkdir -p "$dest/$dataset"
    "$vcc" datasets download "$dataset" -d "$dest/$dataset"
    printf 'Saved in %s/%s\n' "$dest" "$dataset"
done
