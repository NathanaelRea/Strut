#!/usr/bin/env bash
# GitHub-hosted VMs may deny access to the PMU even after installing perf.
set -e
{
  sudo apt-get update &&
    { sudo apt-get install -y "linux-tools-$(uname -r)" ||
      sudo apt-get install -y linux-tools-azure ||
      sudo apt-get install -y linux-tools-generic; }
} || echo "Could not install a matching perf package."
sudo sysctl -w kernel.perf_event_paranoid=1 || echo "Could not set perf_event_paranoid."
# Ubuntu's wrapper can reject tools installed for a different kernel revision.
if ! perf stat -e instructions:u true; then
  fallback=$(find /usr/lib/linux-tools -name perf -type f 2>/dev/null | sort -V | tail -n1)
  if [[ -n "$fallback" ]] && "$fallback" stat -e instructions:u true; then
    dirname "$fallback" >> "$GITHUB_PATH"
  else
    echo "Hardware instruction counters unavailable: perf stat -e instructions:u true failed."
    exit 1
  fi
fi
echo "Hardware instruction counters available: perf stat -e instructions:u true succeeded."
