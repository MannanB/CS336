#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s [assignment1-basics|assignment2-systems command [args...]]\n' "$0"
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') ;;
    assignment1-basics|assignment2-systems)
        if (( $# < 2 )); then usage >&2; exit 2; fi
        ;;
    *) usage >&2; exit 2 ;;
esac

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
server=root@213.173.110.201
ssh_options=(-p 29435 -i '~/.ssh/id_ed25519')
remote_home=/root
remote_dir=$remote_home/CS336

rsync -az -e "ssh ${ssh_options[*]}" \
    --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
    --exclude='.env' --exclude='.env.*' --exclude='.aws' \
    --exclude='/.agents/' --exclude='/.codex/' \
    --exclude='/data/' --exclude='/*/data/' --exclude='checkpoints/' \
    --exclude='/output/' \
    "$project_dir/" "$server:$remote_dir/"

if (( $# )); then
    assignment=$1
    shift
    remote_command="export HOME='$remote_home'; "
    remote_command+='export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
    remote_command+="cd '$remote_dir/$assignment' && exec"
    for arg in "$@"; do
        remote_command+=" '${arg//\'/\'\\\'\'}'"
    done
    ssh "${ssh_options[@]}" "$server" "$remote_command"
fi
