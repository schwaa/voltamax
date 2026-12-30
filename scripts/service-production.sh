#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin

usage() {
    printf '%s\n' 'Usage: bash scripts/service-production.sh install [--context 131072|262144]' \
        '       bash scripts/service-production.sh uninstall' \
        'Run as the ordinary GPU service user from a permanent checkout; sudo manages only the unit.'
}

die() { printf '%s\n' "$*" >&2; exit 1; }

mode=${1:---help}
case "$mode:$#" in
    --help:0|--help:1) usage; exit 0 ;;
    install:1|uninstall:1) context=262144 ;;
    install:3)
        [[ $2 == --context && ( $3 == 131072 || $3 == 262144 ) ]] || { usage >&2; exit 2; }
        context=$3 ;;
    *) usage >&2; exit 2 ;;
esac
(( EUID != 0 )) || die 'Run this command as the intended non-root service user, not with sudo.'

name=voltamax.service
unit=/etc/systemd/system/$name
marker='# Managed by VoltaMax Muse service-production.sh'
if [[ -e $unit || -L $unit ]]; then
    [[ -f $unit && ! -L $unit ]] && grep -Fqx -- "$marker" "$unit" || die "Refusing to replace unmanaged $unit."
else
    if [[ $(systemctl show "$name" -p LoadState --value) != not-found ]]; then
        die "Refusing to replace another installed $name."
    fi
fi

if [[ $mode == uninstall ]]; then
    [[ -e $unit ]] || exit 0
    sudo systemctl disable --now "$name"
    sudo rm -- "$unit"
    sudo systemctl daemon-reload
    exit 0
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $root != *[$'\n\r"\\%']* ]] || die 'Checkout path contains characters unsupported by the systemd unit.'
[[ -x $root/build/llama-production/bin/llama-server && -f $root/voltamax/production.py ]] ||
    die 'Run bash scripts/prepare-production.sh first.'
mkdir -p -- "$root/experiments"

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
cat >"$stage/$name" <<EOF
$marker
[Unit]
Description=VoltaMax Muse local coding inference
After=local-fs.target
RequiresMountsFor="$root"
StartLimitIntervalSec=0

[Service]
Type=notify
NotifyAccess=main
User=$EUID
WorkingDirectory=$root
ExecStart=/usr/bin/python3 -B -m voltamax.production --context $context
TimeoutStartSec=600
TimeoutStopSec=30
KillMode=mixed
Restart=on-failure
RestartSec=10
WatchdogSec=60
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ReadWritePaths="$root/experiments"
UMask=0077
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
systemd-analyze verify "$stage/$name"
if [[ -e $unit ]]; then
    cp -- "$unit" "$stage/previous"
fi
sudo install -m 0644 -- "$stage/$name" "$unit"
sudo systemctl daemon-reload
if ! sudo systemctl restart "$name"; then
    if [[ -f $stage/previous ]]; then
        printf '%s\n' 'Startup failed; restoring the previous VoltaMax unit.' >&2
        sudo install -m 0644 -- "$stage/previous" "$unit"
        sudo systemctl daemon-reload
        sudo systemctl restart "$name"
    else
        sudo systemctl stop "$name"
        sudo rm -- "$unit"
        sudo systemctl daemon-reload
    fi
    exit 1
fi
sudo systemctl enable "$name"
