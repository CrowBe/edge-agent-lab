#!/usr/bin/env bash
set -euo pipefail

# Task 1.1: Hardware, Memory, Power, i915 & Vulkan Audit
# Usage: ./scripts/01_hw_audit.sh [output_markdown_path]

OUT_FILE="${1:-}"

audit() {
  echo "# Hardware & Firmware Audit — $(hostname)"
  echo
  echo "Generated: $(date -Iseconds)"
  echo

  echo "## 1. Kernel & CPU Topology"
  echo '```text'
  uname -a
  lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core|Socket|L1|L2|L3'
  printf 'SIMD Flags: '
  lscpu | grep -oE '\b(avx2|avx_vnni|fma|f16c|bmi2)\b' | sort -u | tr '\n' ' '; echo
  echo
  lscpu -e=CPU,CORE,MAXMHZ,MINMHZ,MHZ
  echo '```'
  echo

  echo "## 2. Memory Channels & Speed"
  echo '```text'
  free -h
  echo
  journalctl -k -b --no-pager 2>/dev/null | grep -E 'DMI:.*(Metabox|SMBIOS|Memory slots)' || true
  if command -v dmidecode >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    echo
    sudo -n dmidecode -t memory | grep -E 'Memory Device|Size:|Type:|Speed:|Configured Memory Speed:|Locator:|Bank Locator:|Manufacturer:|Part Number:' | grep -v 'No Module Installed' || true
  else
    echo "(Run 'sudo dmidecode -t memory | grep -E \"Size:|Speed:|Locator:\"' to confirm DIMM MT/s directly)"
  fi
  echo '```'
  echo

  echo "## 3. Power Profile & Intel RAPL Limits"
  echo '```text'
  if command -v powerprofilesctl >/dev/null 2>&1; then
    echo "Active power profile: $(powerprofilesctl get)"
    powerprofilesctl list
  fi
  echo
  for f in /sys/class/powercap/intel-rapl:0/constraint_*_name; do
    [[ -f "$f" ]] || continue
    base="${f%_name}"
    name="$(cat "$f")"
    uw="$(cat "${base}_power_limit_uw" 2>/dev/null || echo 0)"
    w="$(awk "BEGIN {printf \"%.1f\", ${uw}/1000000}")"
    tw="$(cat "${base}_time_window_us" 2>/dev/null || echo 0)"
    echo "RAPL ${name}: ${w} W (window: ${tw} us)"
  done
  echo '```'
  echo

  echo "## 4. Intel iGPU (i915 / GuC / HuC / Clocks / Vulkan)"
  echo '```text'
  echo "Kernel cmdline: $(cat /proc/cmdline)"
  echo "i915.enable_guc param: $(cat /sys/module/i915/parameters/enable_guc 2>/dev/null || echo unknown) (0 = kernel auto on Raptor Lake)"
  for card in /sys/class/drm/card*; do
    [[ -f "${card}/gt_RP0_freq_mhz" ]] || continue
    echo "DRM device: $(basename "$card")"
    echo "  RPn (min):   $(cat "${card}/gt_RPn_freq_mhz") MHz"
    echo "  RP1 (base):  $(cat "${card}/gt_RP1_freq_mhz") MHz"
    echo "  RP0 (max):   $(cat "${card}/gt_RP0_freq_mhz") MHz"
    echo "  cur/boost:   $(cat "${card}/gt_cur_freq_mhz") / $(cat "${card}/gt_boost_freq_mhz") MHz"
  done
  echo
  journalctl -k -b --no-pager 2>/dev/null | grep -iE 'i915.*(Found |DMC |GuC|HuC|GUC:|PXP|Initialized i915)' || true
  echo
  ls -la /usr/lib/libvulkan*.so* 2>/dev/null || true
  if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>/dev/null || true
  fi
  echo '```'
}

if [[ -n "${OUT_FILE}" ]]; then
  mkdir -p "$(dirname "${OUT_FILE}")"
  audit | tee "${OUT_FILE}"
else
  audit
fi
