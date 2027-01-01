# LFM3-1.7B & FITQ 2.0 on Apple Silicon Metal (M1 Max)

Verified on **Apple M1 Max** (32-core GPU, 64 GB unified memory, Metal 4, Blood 0.0.28) against our stacked `llama.blood` branches:

- `pr1-linux-vulkan-cpu` (`02d48f4`): Linux Vulkan 1.2 + CPU AVX2 backend
- `pr2-lfm3-arch` (`d89448a`): LFM3 tri-hybrid architecture (ShortConv + SWA + head-wise attention gate)
- `pr3-fitq2-native` (`519dfc2`): Native FITQ 2.0 loader + AVX2, Vulkan DP4A, and MSL 3.2 Metal kernels

## 1. Verification Gates (`pr3-fitq2-native` @ `519dfc2`)

| Check | PR2 (`d89448a`) | PR3 (`519dfc2`) |
|---|---|---|
| `FROZEN.sha256` | PASS (24/24) | PASS (24/24) |
| `blood check src` | PASS | PASS |
| Release CLI (`blood_cpp`) & server (`llama-blood-server`) | PASS | PASS |
| `tests/check_seal.sh` (0 CLI / 6 server network symbols, Metal/Foundation/libSystem/libobjc only) | PASS | PASS |
| `./blood_cpp selfcheck` (Metal MSL 3.2 compile & device probe) | PASS | PASS |
| Focused unit tests (`LFM3` 2/2, `FITQ` 4/4) | PASS | PASS |
| Full `blood test src` (0 non-fixture failures; 44 expected missing Llama 3.2 fixtures) | — | PASS (75/119) |
| `vectors_v2/single` & `vectors_v2/sharded` (23 packed tensors, cross-layout SHA-256) | — | PASS |
| `vectors_v2/e2e_256x512` (all 15 codes, decode + prefill vs `y_a8`) | — | PASS (15/15, `X_q` & `X_block_sum` exact, max abs err `1.907e-6`) |
| `LFM3-1.7B-FITQ2-3.0bpw` & `4.0bpw` manifest SHA-256 + signatures | — | PASS (384/384 each) |
| Cross-run & cross-backend output parity (`ZEPHYR-42`, `ORION-77`, `prime_29tok`, `rivers_15tok`) | PASS | PASS (32/32 byte-for-byte; matches Linux Vulkan) |

## 2. End-to-End Warm Decode Throughput (`LFM3-1.7B`)

Flags: `--chat --no-think --temp 0 --top-k 1 --repeat-penalty 1.0`.
PR3 (`519dfc2`) reports **median (best)** across 3 timed runs after 1 warmup.

| Prompt (chat tokens) | `QAD-Q4_0` (PR2 `d89448a`) | `FITQ2-3.0bpw` Initial (`b054ef5`) | `FITQ2-3.0bpw` Optimized (`519dfc2`) | `FITQ2-4.0bpw` Initial (`b054ef5`) | `FITQ2-4.0bpw` Optimized (`519dfc2`) |
|---|---:|---:|---:|---:|---:|
| `rivers_15tok` (20 -> 32) | 67.4 t/s | 20.5 t/s | **30.2** (32.3) t/s | 20.9 t/s | **32.0** (36.7) t/s |
| `prime_29tok` (33 -> 64) | 65.6 t/s | 21.0 t/s | **32.6** (33.1) t/s | 7.8 t/s* | **32.9** (33.5) t/s |
| `swa_503tok` (537 -> 31) | 61.4 t/s | 20.7 t/s | **33.1** (33.6) t/s | 19.8 t/s | **32.4** (32.6) t/s |
| `swa_1000tok` (1023 -> 24–64) | 60.6 t/s | 9.9 t/s* | **31.8** (31.9) t/s | 20.0 t/s | **32.0** (32.2) t/s |

\* Single-run timing jitter spike on initial `b054ef5` baseline; eliminated on `519dfc2` across all 24 timed runs.

### Key Metal Optimizations (`b054ef5` -> `519dfc2`)
1. **Per-code pipeline specialization (`FC_FITQ_CID [[function_constant(5)]]`)**: `BcFitqPipeSet` in `src/metal_bridge.m` specializes `fitq_mm_dec` and `fitq_mm_pre` across all 16 codes without breaking `check_seal.sh` (`memcmp` avoids `CoreFoundation` literal linkage).
2. **Spill-free `fitq_mm_dec` + coalesced `simd_shuffle` tile sharing + exact FP32 `dot(float4, float4)` FMA**: Eliminated dynamic-indexed register arrays, shared coarse ring words across half-simdgroups for all `V == 4` codes (`Wc <= 16` and `Wc == 20`), and folded K-splits with `simd_shuffle_xor`.
3. **Warp-level FWHT & concurrent QKV/FFN dispatch batching**: `simd_shuffle_xor` butterfly stages `1..16` in `fitq_rot_a8`/`fitq_unrot_out`, 256-thread prefill unpacking in `fitq_mm_pre`, and batched QKV + FFN `w1`/`w3` dispatches in `src/fitq_graph.blood` (cutting 40 barriers/token; also bumped Linux Intel Iris Xe Vulkan `prime_29tok` from 26.6 -> 27.1 t/s).

## 3. Metal Microbenchmark Comparison (`./blood_cpp fitq-bench --iters 50`)

Selected `fq4` (4.0 bpw) and `fq6` (6.0 bpw) rows comparing initial `b054ef5` vs optimized `519dfc2`:

| Case | Code | Weight MB | `b054ef5` `mm_ms` | `519dfc2` `mm_ms` | Speedup | `519dfc2` BW / GOPS |
|---|---|---:|---:|---:|---:|---:|
| `dec_2048x2048` | `fq4` | 2.1 | 0.915 ms | **0.082 ms** | **11.2x** | 25.4 GB/s / 101.4 GOPS |
| `dec_7680x2048` | `fq4` | 7.8 | 1.325 ms | **0.156 ms** | **8.5x** | 50.5 GB/s / 201.4 GOPS |
| `dec_2048x7680` | `fq4` | 7.8 | 0.710 ms | **0.193 ms** | **3.7x** | 40.7 GB/s / 162.9 GOPS |
| `dec_lmhead` | `fq2` | 66.0 | 5.225 ms | **1.103 ms** | **4.7x** | 59.8 GB/s / 475.0 GOPS |
| `dec_lmhead` | `fq6` | 197.1 | 6.189 ms | **2.334 ms** | **2.7x** | 84.4 GB/s / 224.6 GOPS |
| `pre512_7680x2048` | `fq6` | 11.8 | 7.404 ms | **4.792 ms** | **1.54x** | 3,360.4 GOPS |
| `pre512_2048x7680` | `fq2` | 3.9 | 5.758 ms | **4.409 ms** | **1.31x** | 3,652.4 GOPS |
| `pre512_2048x7680` | `fq6` | 11.8 | 6.955 ms | **4.607 ms** | **1.51x** | 3,495.9 GOPS |

Full 35-row CSV for `519dfc2`:

```csv
case,code,M,N,K,weight_mb,mm_ms,full_ms,bw_gbps,gops
dec_2048x2048,fq2,1,2048,2048,1.0,0.073,0.121,14.2,113.3
dec_2048x2048,fq3,1,2048,2048,1.5,0.081,0.116,19.5,103.4
dec_2048x2048,fq4,1,2048,2048,2.1,0.082,0.054,25.4,101.4
dec_2048x2048,fq5,1,2048,2048,2.6,0.089,0.116,29.5,94.1
dec_2048x2048,fq6,1,2048,2048,3.1,0.079,0.109,39.5,105.2
dec_7680x2048,fq2,1,7680,2048,3.9,0.150,0.204,26.3,209.4
dec_7680x2048,fq3,1,7680,2048,5.9,0.153,0.191,38.5,204.3
dec_7680x2048,fq4,1,7680,2048,7.8,0.156,0.195,50.5,201.4
dec_7680x2048,fq5,1,7680,2048,9.8,0.181,0.213,54.4,173.7
dec_7680x2048,fq6,1,7680,2048,11.8,0.173,0.217,68.1,181.3
dec_2048x7680,fq2,1,2048,7680,3.9,0.123,0.228,31.9,255.2
dec_2048x7680,fq3,1,2048,7680,5.9,0.175,0.232,33.6,179.2
dec_2048x7680,fq4,1,2048,7680,7.8,0.193,0.219,40.7,162.9
dec_2048x7680,fq5,1,2048,7680,9.8,0.224,0.280,43.8,140.2
dec_2048x7680,fq6,1,2048,7680,11.8,0.196,0.238,60.1,160.1
dec_lmhead,fq2,1,128000,2048,66.0,1.103,2.240,59.8,475.0
dec_lmhead,fq3,1,128000,2048,98.8,2.257,2.040,43.7,232.2
dec_lmhead,fq4,1,128000,2048,131.5,2.293,2.205,57.3,228.5
dec_lmhead,fq5,1,128000,2048,164.3,2.515,2.528,65.3,208.0
dec_lmhead,fq6,1,128000,2048,197.1,2.334,2.322,84.4,224.6
pre512_2048x2048,fq2,512,2048,2048,1.0,1.861,1.683,0.5,2307.7
pre512_2048x2048,fq3,512,2048,2048,1.5,1.566,1.939,1.0,2741.0
pre512_2048x2048,fq4,512,2048,2048,2.1,1.640,2.000,1.2,2618.1
pre512_2048x2048,fq5,512,2048,2048,2.6,2.065,2.171,1.2,2079.6
pre512_2048x2048,fq6,512,2048,2048,3.1,1.824,1.979,1.7,2354.6
pre512_7680x2048,fq2,512,7680,2048,3.9,4.815,5.342,0.8,3344.8
pre512_7680x2048,fq3,512,7680,2048,5.9,4.780,5.369,1.2,3369.2
pre512_7680x2048,fq4,512,7680,2048,7.8,5.521,5.244,1.4,2917.2
pre512_7680x2048,fq5,512,7680,2048,9.8,5.615,6.084,1.7,2868.1
pre512_7680x2048,fq6,512,7680,2048,11.8,4.792,5.525,2.4,3360.4
pre512_2048x7680,fq2,512,2048,7680,3.9,4.409,5.477,0.8,3652.4
pre512_2048x7680,fq3,512,2048,7680,5.9,4.508,5.088,1.3,3572.3
pre512_2048x7680,fq4,512,2048,7680,7.8,4.729,5.899,1.6,3405.7
pre512_2048x7680,fq5,512,2048,7680,9.8,6.302,6.328,1.5,2555.6
pre512_2048x7680,fq6,512,2048,7680,11.8,4.607,5.374,2.5,3495.9
```
