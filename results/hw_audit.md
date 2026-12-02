# Hardware & Firmware Audit — omarchy

Generated: 2026-12-02T15:39:09+11:00

## 1. Kernel & CPU Topology
```text
Linux omarchy 7.2.15-4-omarchy #1 SMP PREEMPT_DYNAMIC Sun, 22 Nov 2026 15:33:45 +0000 x86_64 GNU/Linux
CPU(s):                                  12
Model name:                              13th Gen Intel(R) Core(TM) i7-1355U
Thread(s) per core:                      2
Core(s) per socket:                      10
Socket(s):                               1
L1d cache:                               352 KiB (10 instances)
L1i cache:                               576 KiB (10 instances)
L2 cache:                                6.5 MiB (4 instances)
L3 cache:                                12 MiB (1 instance)
NUMA node0 CPU(s):                       0-11
Vulnerability L1tf:                      Not affected
SIMD Flags: avx2 avx_vnni bmi2 f16c fma 

CPU CORE    MAXMHZ   MINMHZ       MHZ
  0    0 5000.0000 400.0000  527.9350
  1    0 5000.0000 400.0000  400.0000
  2    1 5000.0000 400.0000  400.0000
  3    1 5000.0000 400.0000  400.2960
  4    2 3700.0000 400.0000 2929.3650
  5    3 3700.0000 400.0000  399.1250
  6    4 3700.0000 400.0000 2972.0930
  7    5 3700.0000 400.0000 3178.4309
  8    6 3700.0000 400.0000 3311.1260
  9    7 3700.0000 400.0000 3483.5271
 10    8 3700.0000 400.0000 3457.2310
 11    9 3700.0000 400.0000 3393.6880
```

## 2. Memory Channels & Speed
```text
               total        used        free      shared  buff/cache   available
Mem:            31Gi        11Gi       680Mi       2.4Gi        22Gi        19Gi
Swap:           62Gi       6.0Gi        56Gi

Nov 24 10:26:29 omarchy kernel: DMI: SMBIOS 3.4 present.
Nov 24 10:26:29 omarchy kernel: DMI: Metabox Edge NL57AU/NLx0AU, BIOS 1.07.08TMB 04/12/2024
Nov 24 10:26:29 omarchy kernel: DMI: Memory slots populated: 2/2
(Run 'sudo dmidecode -t memory | grep -E "Size:|Speed:|Locator:"' to confirm DIMM MT/s directly)
```

## 3. Power Profile & Intel RAPL Limits
```text
Active power profile: performance
* performance:
    CpuDriver:	intel_pstate
    Degraded:   no

  balanced:
    CpuDriver:	intel_pstate
    PlatformDriver:	placeholder

  power-saver:
    CpuDriver:	intel_pstate
    PlatformDriver:	placeholder

RAPL long_term: 40.0 W (window: 27983872 us)
RAPL short_term: 44.0 W (window: 2440 us)
RAPL peak_power: 55.0 W (window: 0 us)
```

## 4. Intel iGPU (i915 / GuC / HuC / Clocks / Vulkan)
```text
Kernel cmdline: cryptdevice=PARTUUID=9b03b69f-88a8-4978-8f34-0df7c5b5016e:root root=/dev/mapper/root zswap.enabled=0 rootflags=subvol=@ rw rootfstype=btrfs resume=/dev/mapper/root resume_offset=1988709 systemd.tty.term.console=dumb initramfs_async=0 quiet splash loglevel=0 systemd.show_status=false rd.udev.log_level=0 vt.global_cursor_default=0
i915.enable_guc param: unknown (0 = kernel auto on Raptor Lake)
DRM device: card1
  RPn (min):   100 MHz
  RP1 (base):  300 MHz
  RP0 (max):   1300 MHz
  cur/boost:   300 / 1300 MHz

Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] Found alderlake_p/raptorlake_u (device ID a7a1) integrated display version 13.00 stepping E0
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] Finished loading DMC firmware i915/adlp_dmc.bin (v2.20)
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GuC firmware i915/adlp_guc_70.bin version 70.49.4
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: HuC firmware i915/tgl_huc.bin version 7.9.3
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: HuC: authenticated for all workloads
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: submission enabled
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: SLPC enabled
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: RC enabled
Nov 24 10:26:29 omarchy kernel: i915 0000:00:02.0: [drm] Protected Xe Path (PXP) protected content support initialized
Nov 24 10:26:30 omarchy kernel: mei_pxp 0000:00:16.0-fbf6fcf1-96cf-4e2e-a6a6-1bab8cbe36b1: bound 0000:00:02.0 (ops i915_pxp_tee_component_ops [i915])
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GuC firmware i915/adlp_guc_70.bin version 70.49.4
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: HuC firmware i915/tgl_huc.bin version 7.9.3
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: HuC: authenticated for all workloads
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: submission enabled
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: SLPC enabled
Dec 02 07:48:55 omarchy kernel: i915 0000:00:02.0: [drm] GT0: GUC: RC enabled
Dec 02 07:48:55 omarchy kernel: mei_pxp 0000:00:16.0-fbf6fcf1-96cf-4e2e-a6a6-1bab8cbe36b1: bound 0000:00:02.0 (ops i915_pxp_tee_component_ops [i915])

-rwxr-xr-x 1 root root 19630600 Oct 16 10:21 /usr/lib/libvulkan_intel_hasvk.so
-rwxr-xr-x 1 root root 26506112 Oct 16 10:21 /usr/lib/libvulkan_intel.so
lrwxrwxrwx 1 root root       14 Sep 29 18:44 /usr/lib/libvulkan.so -> libvulkan.so.1
lrwxrwxrwx 1 root root       20 Sep 29 18:44 /usr/lib/libvulkan.so.1 -> libvulkan.so.1.4.363
-rwxr-xr-x 1 root root   694272 Sep 29 18:44 /usr/lib/libvulkan.so.1.4.363
```
