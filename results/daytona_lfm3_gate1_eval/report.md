# Daytona LFM3 Evaluation Matrix

Generated 2026-12-08T22:03:19.380900+00:00. Matrix wall time 1028.98s, estimated total $1.2615.

## Overall Comparison

| Target | Model / Shape | Thinking / Pi | Pi Pass Rate | Avg Tool Calls | Tool Errors | Avg Out Tok | Reasoning Tok | KV Cache Hit % | Avg Wall/Task | Hang Rate | gBench Golden Set | Sandbox Wall Time | Est. Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base_24l_qad_q4_0_b128` | `lfm3-24l-qad-q4_0` | concise (128) / low | 14/18 (77.8%) | 11.78 | 35 | 2412.3 | 0 | 95.0% | 32.47s | 22.2% | 12/14 (85.7%) | 649.63s | $0.0961 |
| `sft_24l_lora_q4_0_b128` | `LFM3-1.7B-24l-pi-sft-concise-lora-Q4_0.gguf` | concise (128) / low | 9/18 (50.0%) | 25.28 | 79 | 2371.6 | 0 | 97.2% | 46.21s | 38.9% | 13/14 (92.9%) | 894.15s | $0.1323 |
| `sft_24l_lora_q4_k_m_b128` | `LFM3-1.7B-24l-pi-sft-concise-lora-Q4_K_M.gguf` | concise (128) / low | 10/18 (55.6%) | 15.83 | 78 | 2854.9 | 0 | 95.9% | 46.05s | 38.9% | 13/14 (92.9%) | 902.77s | $0.1336 |
| `sft_24l_lora_q4_k_m_b256` | `LFM3-1.7B-24l-pi-sft-concise-lora-Q4_K_M.gguf` | concise (256) / low | 10/18 (55.6%) | 24.78 | 107 | 2035.2 | 0 | 97.3% | 43.83s | 38.9% | 13/14 (92.9%) | 879.62s | $0.1302 |
| `sft_24l_lora_q6_k_b128` | `LFM3-1.7B-24l-pi-sft-concise-lora-Q6_K.gguf` | concise (128) / low | 11/18 (61.1%) | 18.39 | 34 | 1896.9 | 0 | 96.0% | 42.19s | 38.9% | 12/14 (85.7%) | 844.54s | $0.1250 |
| `sft_24l_lora_q8_0_b128` | `LFM3-1.7B-24l-pi-sft-concise-lora-Q8_0.gguf` | concise (128) / low | 11/18 (61.1%) | 14.78 | 42 | 1849.1 | 0 | 95.0% | 39.93s | 27.8% | 12/14 (85.7%) | 794.93s | $0.1177 |
| `sft_28l_dus_lora_q4_k_m_b128` | `LFM3-1.7B-28l-dus-pi-sft-concise-lora-Q4_K_M.gguf` | concise (128) / low | 11/18 (61.1%) | 18.89 | 88 | 2126.6 | 0 | 96.4% | 42.86s | 38.9% | 12/14 (85.7%) | 853.18s | $0.1263 |
| `sft_28l_dus_lora_q8_0_b128` | `LFM3-1.7B-28l-dus-pi-sft-concise-lora-Q8_0.gguf` | concise (128) / low | 10/18 (55.6%) | 17.83 | 94 | 2307.7 | 0 | 95.6% | 52.17s | 44.4% | 12/14 (85.7%) | 1028.97s | $0.1523 |
| `sft_24l_full_q4_k_m_b128` | `LFM3-1.7B-24l-pi-sft-concise-full-Q4_K_M.gguf` | concise (128) / low | 12/18 (66.7%) | 12.17 | 23 | 1920.7 | 0 | 94.3% | 39.15s | 33.3% | 13/14 (92.9%) | 808.42s | $0.1196 |
| `sft_24l_full_q8_0_b128` | `LFM3-1.7B-24l-pi-sft-concise-full-Q8_0.gguf` | concise (128) / low | 10/18 (55.6%) | 14.11 | 49 | 2341.5 | 0 | 95.0% | 41.69s | 38.9% | 13/14 (92.9%) | 867.11s | $0.1283 |

## Category Pass Rates

| Category | `base_24l_qad_q4_0_b128` | `sft_24l_lora_q4_0_b128` | `sft_24l_lora_q4_k_m_b128` | `sft_24l_lora_q4_k_m_b256` | `sft_24l_lora_q6_k_b128` | `sft_24l_lora_q8_0_b128` | `sft_28l_dus_lora_q4_k_m_b128` | `sft_28l_dus_lora_q8_0_b128` | `sft_24l_full_q4_k_m_b128` | `sft_24l_full_q8_0_b128` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bugfix` | 4/5 (80.0%) | 2/5 (40.0%) | 3/5 (60.0%) | 3/5 (60.0%) | 5/5 (100.0%) | 4/5 (80.0%) | 2/5 (40.0%) | 2/5 (40.0%) | 4/5 (80.0%) | 4/5 (80.0%) |
| `create` | 2/3 (66.7%) | 1/3 (33.3%) | 2/3 (66.7%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) |
| `debug` | 2/3 (66.7%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 1/3 (33.3%) |
| `inspect` | 3/3 (100.0%) | 2/3 (66.7%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `refactor` | 3/4 (75.0%) | 3/4 (75.0%) | 1/4 (25.0%) | 2/4 (50.0%) | 1/4 (25.0%) | 2/4 (50.0%) | 3/4 (75.0%) | 2/4 (50.0%) | 2/4 (50.0%) | 1/4 (25.0%) |

## Per-Task Outcome Matrix

| Task | Category | `base_24l_qad_q4_0_b128` | `sft_24l_lora_q4_0_b128` | `sft_24l_lora_q4_k_m_b128` | `sft_24l_lora_q4_k_m_b256` | `sft_24l_lora_q6_k_b128` | `sft_24l_lora_q8_0_b128` | `sft_28l_dus_lora_q4_k_m_b128` | `sft_28l_dus_lora_q8_0_b128` | `sft_24l_full_q4_k_m_b128` | `sft_24l_full_q8_0_b128` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01_read_config_value` | `inspect` | PASS (2tc, 3.8s) | PASS (2tc, 3.4s) | PASS (2tc, 3.5s) | PASS (2tc, 3.6s) | PASS (2tc, 3.4s) | PASS (2tc, 4.0s) | PASS (2tc, 4.0s) | PASS (2tc, 5.1s) | PASS (2tc, 4.6s) | PASS (2tc, 4.6s) |
| `02_find_symbol_line` | `inspect` | PASS (4tc, 5.3s) | PASS (2tc, 3.4s) | PASS (2tc, 3.4s) | PASS (2tc, 3.4s) | PASS (2tc, 4.1s) | PASS (2tc, 4.0s) | PASS (3tc, 4.5s) | PASS (2tc, 4.9s) | PASS (2tc, 4.1s) | PASS (2tc, 4.4s) |
| `03_count_todo_tags` | `inspect` | PASS (5tc, 7.1s) | FAIL (2tc, 3.4s) | PASS (2tc, 3.4s) | PASS (2tc, 3.4s) | PASS (2tc, 4.1s) | PASS (2tc, 5.0s) | PASS (3tc, 5.3s) | PASS (3tc, 6.3s) | PASS (3tc, 4.8s) | PASS (2tc, 4.5s) |
| `04_fix_off_by_one` | `bugfix` | PASS (5tc, 8.0s) | PASS (6tc, 8.4s) | PASS (4tc, 6.1s) | PASS (4tc, 6.6s) | PASS (5tc, 10.6s) | PASS (6tc, 11.1s) | HANG (31tc, 90.0s) | PASS (5tc, 13.8s) | PASS (13tc, 24.3s) | PASS (11tc, 15.7s) |
| `05_fix_slugify_edge` | `bugfix` | PASS (4tc, 7.7s) | HANG (57tc, 90.0s) | PASS (4tc, 7.0s) | PASS (4tc, 6.7s) | PASS (6tc, 11.7s) | PASS (4tc, 7.9s) | PASS (10tc, 14.8s) | HANG (28tc, 90.0s) | PASS (4tc, 7.6s) | PASS (6tc, 10.6s) |
| `06_fix_json_merge` | `bugfix` | PASS (5tc, 8.4s) | PASS (21tc, 44.8s) | HANG (31tc, 90.0s) | PASS (4tc, 7.9s) | PASS (8tc, 15.2s) | PASS (8tc, 13.5s) | PASS (4tc, 8.7s) | HANG (30tc, 90.0s) | PASS (4tc, 9.8s) | PASS (4tc, 6.8s) |
| `07_fix_rate_limiter` | `bugfix` | HANG (30tc, 90.0s) | FAIL (38tc, 83.4s) | HANG (29tc, 90.0s) | FAIL (35tc, 87.7s) | PASS (9tc, 26.1s) | HANG (37tc, 90.0s) | HANG (28tc, 90.0s) | HANG (25tc, 90.0s) | HANG (30tc, 90.0s) | HANG (28tc, 90.0s) |
| `08_fix_csv_totals` | `bugfix` | PASS (8tc, 16.4s) | HANG (36tc, 90.0s) | PASS (26tc, 54.8s) | HANG (56tc, 90.0s) | PASS (6tc, 13.1s) | PASS (6tc, 15.2s) | HANG (33tc, 90.0s) | PASS (13tc, 31.9s) | PASS (8tc, 14.7s) | PASS (6tc, 15.2s) |
| `09_rename_function_across_files` | `refactor` | PASS (14tc, 16.8s) | PASS (10tc, 8.8s) | PASS (6tc, 7.2s) | PASS (5tc, 6.6s) | PASS (7tc, 10.7s) | PASS (7tc, 10.9s) | PASS (20tc, 27.3s) | PASS (15tc, 19.1s) | PASS (10tc, 11.5s) | PASS (12tc, 14.1s) |
| `10_add_cli_flag` | `refactor` | PASS (28tc, 71.0s) | PASS (4tc, 6.2s) | HANG (32tc, 90.0s) | HANG (27tc, 90.0s) | HANG (29tc, 90.0s) | PASS (6tc, 10.4s) | PASS (5tc, 9.3s) | PASS (22tc, 57.3s) | HANG (30tc, 90.0s) | FAIL (8tc, 15.6s) |
| `11_fix_cache_lru` | `refactor` | HANG (30tc, 90.0s) | HANG (37tc, 90.0s) | HANG (29tc, 90.0s) | HANG (57tc, 90.0s) | HANG (24tc, 90.0s) | FAIL (8tc, 25.9s) | HANG (53tc, 90.0s) | HANG (30tc, 90.0s) | HANG (20tc, 90.0s) | HANG (28tc, 90.0s) |
| `12_fix_env_parser` | `refactor` | PASS (11tc, 19.9s) | PASS (11tc, 17.2s) | HANG (32tc, 90.0s) | PASS (5tc, 9.1s) | HANG (29tc, 90.0s) | HANG (31tc, 90.0s) | PASS (5tc, 18.3s) | HANG (33tc, 90.0s) | PASS (7tc, 13.1s) | HANG (26tc, 90.0s) |
| `13_write_validator_module` | `create` | PASS (4tc, 9.8s) | HANG (54tc, 90.0s) | PASS (8tc, 14.1s) | HANG (60tc, 90.0s) | HANG (58tc, 90.0s) | FAIL (45tc, 87.3s) | HANG (41tc, 90.0s) | HANG (37tc, 90.0s) | HANG (29tc, 90.0s) | HANG (27tc, 90.0s) |
| `14_write_cli_stats` | `create` | PASS (4tc, 8.2s) | PASS (3tc, 6.6s) | PASS (3tc, 6.1s) | PASS (3tc, 6.5s) | PASS (3tc, 7.2s) | PASS (9tc, 21.8s) | PASS (3tc, 6.9s) | PASS (3tc, 11.4s) | PASS (3tc, 7.5s) | PASS (3tc, 7.2s) |
| `15_write_markdown_toc` | `create` | HANG (22tc, 90.0s) | HANG (74tc, 90.0s) | FAIL (36tc, 82.8s) | HANG (52tc, 90.0s) | HANG (59tc, 90.0s) | HANG (37tc, 90.0s) | HANG (50tc, 90.0s) | HANG (32tc, 90.0s) | HANG (23tc, 90.0s) | HANG (24tc, 90.0s) |
| `16_debug_pipeline_chain` | `debug` | PASS (10tc, 25.5s) | PASS (11tc, 16.1s) | PASS (7tc, 10.2s) | PASS (9tc, 17.2s) | PASS (9tc, 23.0s) | PASS (15tc, 51.8s) | PASS (8tc, 15.0s) | PASS (15tc, 50.8s) | PASS (8tc, 19.1s) | PASS (10tc, 21.7s) |
| `17_fix_interval_merger` | `debug` | PASS (7tc, 16.5s) | HANG (56tc, 90.0s) | HANG (24tc, 90.0s) | HANG (73tc, 90.0s) | HANG (52tc, 90.0s) | HANG (28tc, 90.0s) | PASS (14tc, 27.2s) | PASS (6tc, 18.5s) | PASS (17tc, 43.4s) | HANG (34tc, 90.0s) |
| `18_fix_expr_evaluator` | `debug` | HANG (19tc, 90.0s) | HANG (31tc, 90.0s) | HANG (8tc, 90.0s) | HANG (46tc, 90.0s) | HANG (21tc, 90.0s) | HANG (13tc, 90.0s) | HANG (27tc, 90.0s) | HANG (20tc, 90.0s) | HANG (6tc, 90.0s) | HANG (21tc, 90.0s) |
