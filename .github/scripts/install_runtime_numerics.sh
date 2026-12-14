#!/usr/bin/env bash
set -euo pipefail

# Ubuntu's amd64v3 packages contract multiply-adds. The amd64v3 libumfpack6 moves
# RockingBC parity off the pinned OpenSees reference, so install the baseline builds.
baseline=(-o APT::Architecture-Variants=)
sudo apt-get "${baseline[@]}" update -q
sudo apt-get "${baseline[@]}" install -y -q --no-install-recommends --reinstall \
  libamd3 libumfpack6 libsuperlu6 libopenblas0-pthread libarpack2t64
