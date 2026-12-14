#!/usr/bin/env bash
set -euo pipefail

# Use Ubuntu's source file so unrelated runner repositories cannot break the update.
# Ubuntu's amd64v3 libumfpack6 contracts multiply-adds and moves RockingBC parity
# off the pinned OpenSees reference, so install the baseline builds.
apt_options=(
  -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ubuntu.sources
  -o Dir::Etc::sourceparts=-
  -o APT::Architecture-Variants=
)

install_options=(-y -q --no-install-recommends)
case "$#:${1-}" in
  0:)
    install_options+=(--reinstall)
    packages=(libamd3 libumfpack6 libopenblas0-pthread libarpack2t64)
    ;;
  1:--amd-only)
    packages=(libamd3)
    ;;
  *)
    echo "Usage: $0 [--amd-only]" >&2
    exit 2
    ;;
esac

sudo apt-get "${apt_options[@]}" update -q -o APT::Update::Error-Mode=any
sudo apt-get "${apt_options[@]}" install "${install_options[@]}" "${packages[@]}"
