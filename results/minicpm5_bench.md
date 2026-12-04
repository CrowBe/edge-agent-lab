# MiniCPM5-15B-A2.5B Benchmark Report — Metabox Edge NL57AU-i7

Source: `minicpm5_llama_bench.jsonl` (28 benchmark records)

| Quant | Backend | Threads | KV (K/V) | FA | Test | Depth | Avg tok/s | StdDev | TTFT / Wall (ms) |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **174.61** | ±58.60 | 3107.1 |
| Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **10.05** | ±0.25 | 12734.1 |
| Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **68.89** | ±0.00 | 59454.4 |
| Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **7.73** | ±0.00 | 16561.2 |
| Q4_0 | Hybrid MoE (ncmoe=28) | 4 | q8_0/q8_0 | on | pp512 | 0 | **123.38** | ±0.00 | 4149.9 |
| Q4_0 | Hybrid MoE (ncmoe=28) | 4 | q8_0/q8_0 | on | tg128 | 0 | **7.20** | ±0.00 | 17770.8 |
| Q4_0 | Hybrid MoE (ncmoe=28) | 6 | q8_0/q8_0 | on | pp512 | 0 | **122.66** | ±0.00 | 4174.1 |
| Q4_0 | Hybrid MoE (ncmoe=28) | 6 | q8_0/q8_0 | on | tg128 | 0 | **7.46** | ±0.00 | 17160.2 |
| Q4_0 | CPU AVX2 | 4 | q8_0/q8_0 | on | pp512 | 0 | **117.41** | ±0.00 | 4361.0 |
| Q4_0 | CPU AVX2 | 4 | q8_0/q8_0 | on | tg128 | 0 | **6.98** | ±0.00 | 18326.4 |
| Q4_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **116.99** | ±0.00 | 4376.6 |
| Q4_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **7.31** | ±0.00 | 17499.7 |
| Q4_0 | CPU AVX2 | 8 | q8_0/q8_0 | on | pp512 | 0 | **113.61** | ±0.00 | 4506.5 |
| Q4_0 | CPU AVX2 | 8 | q8_0/q8_0 | on | tg128 | 0 | **7.08** | ±0.00 | 18079.0 |
| Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **113.93** | ±2.82 | 4495.4 |
| Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **11.44** | ±0.02 | 11191.0 |
| Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **62.51** | ±0.00 | 65529.5 |
| Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **7.84** | ±0.00 | 16329.0 |
| Q4_K_M | Hybrid MoE (ncmoe=28) | 4 | q8_0/q8_0 | on | pp512 | 0 | **93.82** | ±0.00 | 5457.5 |
| Q4_K_M | Hybrid MoE (ncmoe=28) | 4 | q8_0/q8_0 | on | tg128 | 0 | **8.36** | ±0.00 | 15319.4 |
| Q4_K_M | Hybrid MoE (ncmoe=28) | 6 | q8_0/q8_0 | on | pp512 | 0 | **93.04** | ±0.00 | 5502.8 |
| Q4_K_M | Hybrid MoE (ncmoe=28) | 6 | q8_0/q8_0 | on | tg128 | 0 | **8.80** | ±0.00 | 14551.0 |
| Q4_K_M | CPU AVX2 | 4 | q8_0/q8_0 | on | pp512 | 0 | **89.93** | ±0.00 | 5693.1 |
| Q4_K_M | CPU AVX2 | 4 | q8_0/q8_0 | on | tg128 | 0 | **7.94** | ±0.00 | 16116.9 |
| Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **89.14** | ±0.00 | 5743.6 |
| Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **8.25** | ±0.00 | 15515.4 |
| Q4_K_M | CPU AVX2 | 8 | q8_0/q8_0 | on | pp512 | 0 | **89.45** | ±0.00 | 5723.8 |
| Q4_K_M | CPU AVX2 | 8 | q8_0/q8_0 | on | tg128 | 0 | **8.05** | ±0.00 | 15900.3 |
