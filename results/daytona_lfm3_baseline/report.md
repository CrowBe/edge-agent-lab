# Daytona LFM3 Evaluation Matrix

Generated 2026-12-07T10:17:00.271589+00:00. Matrix wall time 729.78s, estimated total $0.3903.

## Overall Comparison

| Target | Model / Shape | Thinking / Pi | Pi Pass Rate | Avg Tool Calls | Tool Errors | Avg Out Tok | Reasoning Tok | KV Cache Hit % | Avg Wall/Task | Hang Rate | gBench Golden Set | Sandbox Wall Time | Est. Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lfm3_24l_qad_q4_0_off` | `lfm3-24l-qad-q4_0` | off (0) / off | 11/18 (61.1%) | 19.33 | 55 | 1866.9 | 0 | 96.8% | 33.28s | 22.2% | 12/14 (85.7%) | 644.68s | $0.0954 |
| `lfm3_24l_qad_q4_0_concise` | `lfm3-24l-qad-q4_0` | concise (256) / low | 15/18 (83.3%) | 9.67 | 33 | 2258.7 | 0 | 93.0% | 29.63s | 16.7% | 12/14 (85.7%) | 580.41s | $0.0859 |
| `lfm3_24l_q8_0_off` | `lfm3-24l-q8_0` | off (0) / off | 13/18 (72.2%) | 11.89 | 36 | 1692.4 | 0 | 94.7% | 35.20s | 27.8% | 12/14 (85.7%) | 682.00s | $0.1009 |
| `lfm3_28l_dus_qad_q4_0_off` | `lfm3-28l-dus-qad-q4_0` | off (0) / off | 9/18 (50.0%) | 15.33 | 58 | 1909.4 | 0 | 95.6% | 37.50s | 27.8% | 12/14 (85.7%) | 729.76s | $0.1080 |

## Category Pass Rates

| Category | `lfm3_24l_qad_q4_0_off` | `lfm3_24l_qad_q4_0_concise` | `lfm3_24l_q8_0_off` | `lfm3_28l_dus_qad_q4_0_off` |
| --- | --- | --- | --- | --- |
| `bugfix` | 4/5 (80.0%) | 5/5 (100.0%) | 4/5 (80.0%) | 2/5 (40.0%) |
| `create` | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 1/3 (33.3%) |
| `debug` | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 (66.7%) | 0/3 (0.0%) |
| `inspect` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `refactor` | 1/4 (25.0%) | 3/4 (75.0%) | 2/4 (50.0%) | 3/4 (75.0%) |

## Per-Task Outcome Matrix

| Task | Category | `lfm3_24l_qad_q4_0_off` | `lfm3_24l_qad_q4_0_concise` | `lfm3_24l_q8_0_off` | `lfm3_28l_dus_qad_q4_0_off` |
| --- | --- | --- | --- | --- | --- |
| `01_read_config_value` | `inspect` | PASS (2tc, 3.2s) | PASS (2tc, 3.8s) | PASS (2tc, 4.2s) | PASS (2tc, 3.6s) |
| `02_find_symbol_line` | `inspect` | PASS (3tc, 3.7s) | PASS (4tc, 5.1s) | PASS (2tc, 3.9s) | PASS (4tc, 5.1s) |
| `03_count_todo_tags` | `inspect` | PASS (4tc, 4.5s) | PASS (6tc, 8.1s) | PASS (3tc, 6.9s) | PASS (6tc, 8.8s) |
| `04_fix_off_by_one` | `bugfix` | PASS (5tc, 6.0s) | PASS (5tc, 8.9s) | PASS (5tc, 9.9s) | PASS (5tc, 7.3s) |
| `05_fix_slugify_edge` | `bugfix` | PASS (5tc, 6.8s) | PASS (6tc, 11.7s) | PASS (5tc, 10.9s) | HANG (54tc, 90.0s) |
| `06_fix_json_merge` | `bugfix` | PASS (4tc, 5.9s) | PASS (4tc, 8.4s) | PASS (4tc, 9.6s) | PASS (4tc, 7.2s) |
| `07_fix_rate_limiter` | `bugfix` | FAIL (3tc, 20.8s) | PASS (15tc, 47.4s) | HANG (20tc, 90.0s) | HANG (35tc, 90.0s) |
| `08_fix_csv_totals` | `bugfix` | PASS (10tc, 18.3s) | PASS (8tc, 21.7s) | PASS (5tc, 27.8s) | FAIL (3tc, 25.7s) |
| `09_rename_function_across_files` | `refactor` | FAIL (17tc, 13.8s) | PASS (15tc, 15.9s) | PASS (7tc, 10.9s) | PASS (16tc, 17.9s) |
| `10_add_cli_flag` | `refactor` | HANG (65tc, 90.0s) | PASS (5tc, 8.9s) | PASS (4tc, 8.1s) | PASS (4tc, 7.1s) |
| `11_fix_cache_lru` | `refactor` | HANG (70tc, 90.0s) | HANG (23tc, 90.0s) | HANG (27tc, 90.0s) | HANG (34tc, 90.0s) |
| `12_fix_env_parser` | `refactor` | PASS (15tc, 24.2s) | PASS (5tc, 11.2s) | HANG (50tc, 90.0s) | PASS (6tc, 12.7s) |
| `13_write_validator_module` | `create` | PASS (4tc, 6.9s) | PASS (4tc, 9.8s) | PASS (4tc, 10.6s) | HANG (32tc, 90.0s) |
| `14_write_cli_stats` | `create` | PASS (4tc, 5.7s) | PASS (4tc, 9.6s) | PASS (5tc, 9.5s) | PASS (5tc, 7.2s) |
| `15_write_markdown_toc` | `create` | HANG (52tc, 90.0s) | HANG (21tc, 90.0s) | FAIL (3tc, 30.2s) | FAIL (7tc, 27.7s) |
| `16_debug_pipeline_chain` | `debug` | PASS (11tc, 33.4s) | PASS (10tc, 16.6s) | PASS (10tc, 41.1s) | FAIL (6tc, 29.8s) |
| `17_fix_interval_merger` | `debug` | HANG (54tc, 90.0s) | PASS (22tc, 76.1s) | PASS (36tc, 90.0s) | HANG (45tc, 90.0s) |
| `18_fix_expr_evaluator` | `debug` | FAIL (20tc, 85.9s) | HANG (15tc, 90.0s) | HANG (22tc, 90.0s) | FAIL (8tc, 64.9s) |
