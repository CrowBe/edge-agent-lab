# Daytona LFM3 Evaluation Matrix

Generated 2026-12-08T05:14:53.229447+00:00. Matrix wall time 877.13s, estimated total $1.0947.

## Overall Comparison

| Target | Model / Shape | Thinking / Pi | Pi Pass Rate | Avg Tool Calls | Tool Errors | Avg Out Tok | Reasoning Tok | KV Cache Hit % | Avg Wall/Task | Hang Rate | gBench Golden Set | gBench gorilla_apibench | gBench t_eval | Sandbox Wall Time | Est. Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lfm3_24l_qad_q4_0_off` | `lfm3-24l-qad-q4_0` | off (0) / off | 12/18 (66.7%) | 20.56 | 120 | 1965.0 | 0 | 97.0% | 36.47s | 27.8% | 12/14 (85.7%) | Error | Error | 877.11s | $0.1298 |
| `lfm3_24l_qad_q4_0_b128` | `lfm3-24l-qad-q4_0` | concise (128) / low | 15/18 (83.3%) | 9.89 | 20 | 2106.7 | 0 | 93.0% | 30.90s | 16.7% | 12/14 (85.7%) | Error | Error | 692.08s | $0.1024 |
| `lfm3_24l_qad_q4_0_b256` | `lfm3-24l-qad-q4_0` | concise (256) / low | 15/18 (83.3%) | 9.39 | 33 | 2234.7 | 0 | 92.1% | 30.85s | 16.7% | 12/14 (85.7%) | Error | Error | 721.40s | $0.1068 |
| `lfm3_24l_qad_q4_0_b512` | `lfm3-24l-qad-q4_0` | concise (512) / low | 15/18 (83.3%) | 8.67 | 28 | 2787.6 | 0 | 91.8% | 35.33s | 16.7% | 12/14 (85.7%) | Error | Error | 821.47s | $0.1216 |
| `lfm3_24l_qad_q4_0_b1024` | `lfm3-24l-qad-q4_0` | concise (1024) / medium | 13/18 (72.2%) | 7.94 | 22 | 3219.0 | 0 | 91.6% | 42.07s | 27.8% | 12/14 (85.7%) | Error | Error | 840.32s | $0.1244 |
| `lfm3_24l_q4_k_m_b256` | `lfm3-24l-q4_k_m` | concise (256) / low | 15/18 (83.3%) | 8.94 | 30 | 2254.7 | 0 | 91.6% | 29.02s | 11.1% | 12/14 (85.7%) | Error | Error | 606.10s | $0.0897 |
| `lfm3_24l_q5_k_m_b256` | `LFM3-1.7B-Q5_K_M.gguf` | concise (256) / low | 14/18 (77.8%) | 9.78 | 26 | 2496.3 | 0 | 92.9% | 34.60s | 22.2% | 12/14 (85.7%) | Error | Error | 755.83s | $0.1119 |
| `lfm3_24l_q6_k_b256` | `LFM3-1.7B-Q6_K.gguf` | concise (256) / low | 15/18 (83.3%) | 8.44 | 25 | 2036.0 | 0 | 91.8% | 29.00s | 16.7% | 12/14 (85.7%) | Error | Error | 622.24s | $0.0921 |
| `lfm3_24l_q8_0_b256` | `lfm3-24l-q8_0` | concise (256) / low | 14/18 (77.8%) | 7.44 | 21 | 1807.6 | 0 | 90.0% | 33.09s | 22.2% | 12/14 (85.7%) | — | — | 658.80s | $0.0975 |
| `lfm3_28l_dus_qad_q4_0_b256` | `lfm3-28l-dus-qad-q4_0` | concise (256) / low | 13/18 (72.2%) | 10.22 | 29 | 2720.3 | 0 | 93.2% | 38.72s | 27.8% | 12/14 (85.7%) | Error | Error | 801.35s | $0.1186 |

## Category Pass Rates

| Category | `lfm3_24l_qad_q4_0_off` | `lfm3_24l_qad_q4_0_b128` | `lfm3_24l_qad_q4_0_b256` | `lfm3_24l_qad_q4_0_b512` | `lfm3_24l_qad_q4_0_b1024` | `lfm3_24l_q4_k_m_b256` | `lfm3_24l_q5_k_m_b256` | `lfm3_24l_q6_k_b256` | `lfm3_24l_q8_0_b256` | `lfm3_28l_dus_qad_q4_0_b256` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bugfix` | 4/5 (80.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 4/5 (80.0%) | 4/5 (80.0%) | 5/5 (100.0%) | 4/5 (80.0%) | 4/5 (80.0%) |
| `create` | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 1/3 (33.3%) | 3/3 (100.0%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) |
| `debug` | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) |
| `inspect` | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| `refactor` | 2/4 (50.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 2/4 (50.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 2/4 (50.0%) |

## Per-Task Outcome Matrix

| Task | Category | `lfm3_24l_qad_q4_0_off` | `lfm3_24l_qad_q4_0_b128` | `lfm3_24l_qad_q4_0_b256` | `lfm3_24l_qad_q4_0_b512` | `lfm3_24l_qad_q4_0_b1024` | `lfm3_24l_q4_k_m_b256` | `lfm3_24l_q5_k_m_b256` | `lfm3_24l_q6_k_b256` | `lfm3_24l_q8_0_b256` | `lfm3_28l_dus_qad_q4_0_b256` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01_read_config_value` | `inspect` | PASS (2tc, 3.1s) | PASS (2tc, 4.1s) | PASS (2tc, 4.0s) | PASS (2tc, 4.1s) | PASS (2tc, 4.2s) | PASS (2tc, 4.1s) | PASS (2tc, 4.3s) | PASS (2tc, 4.3s) | PASS (2tc, 5.2s) | PASS (2tc, 4.5s) |
| `02_find_symbol_line` | `inspect` | PASS (3tc, 3.8s) | PASS (4tc, 5.6s) | PASS (4tc, 5.5s) | PASS (4tc, 5.4s) | PASS (4tc, 6.0s) | PASS (5tc, 6.7s) | PASS (8tc, 10.5s) | PASS (6tc, 7.4s) | PASS (5tc, 9.8s) | PASS (8tc, 11.3s) |
| `03_count_todo_tags` | `inspect` | PASS (4tc, 4.7s) | PASS (6tc, 8.0s) | PASS (5tc, 7.5s) | PASS (6tc, 6.8s) | PASS (6tc, 7.8s) | PASS (6tc, 9.8s) | PASS (4tc, 7.3s) | PASS (5tc, 7.5s) | PASS (5tc, 11.2s) | PASS (8tc, 16.2s) |
| `04_fix_off_by_one` | `bugfix` | PASS (5tc, 7.7s) | PASS (5tc, 8.4s) | PASS (7tc, 12.9s) | PASS (5tc, 10.9s) | PASS (5tc, 10.8s) | PASS (6tc, 15.6s) | PASS (6tc, 12.2s) | PASS (5tc, 10.4s) | PASS (5tc, 12.3s) | PASS (6tc, 12.0s) |
| `05_fix_slugify_edge` | `bugfix` | PASS (5tc, 7.3s) | PASS (8tc, 13.5s) | PASS (6tc, 16.3s) | PASS (5tc, 20.0s) | PASS (6tc, 31.1s) | PASS (6tc, 16.2s) | PASS (7tc, 19.5s) | PASS (6tc, 15.2s) | PASS (5tc, 20.5s) | PASS (10tc, 32.9s) |
| `06_fix_json_merge` | `bugfix` | PASS (4tc, 6.2s) | PASS (5tc, 10.9s) | PASS (5tc, 10.0s) | PASS (5tc, 11.7s) | PASS (5tc, 18.3s) | PASS (5tc, 10.1s) | PASS (5tc, 11.7s) | PASS (5tc, 10.4s) | PASS (5tc, 13.0s) | PASS (5tc, 12.8s) |
| `07_fix_rate_limiter` | `bugfix` | HANG (42tc, 90.0s) | PASS (15tc, 59.0s) | PASS (11tc, 37.9s) | PASS (11tc, 55.6s) | PASS (8tc, 50.1s) | HANG (16tc, 90.0s) | HANG (24tc, 90.0s) | PASS (10tc, 34.7s) | HANG (7tc, 90.0s) | HANG (17tc, 90.0s) |
| `08_fix_csv_totals` | `bugfix` | PASS (7tc, 14.7s) | PASS (12tc, 28.1s) | PASS (10tc, 31.5s) | PASS (9tc, 31.3s) | PASS (10tc, 56.8s) | PASS (9tc, 22.2s) | PASS (11tc, 35.8s) | PASS (12tc, 33.6s) | PASS (10tc, 38.3s) | PASS (11tc, 33.5s) |
| `09_rename_function_across_files` | `refactor` | PASS (13tc, 10.5s) | PASS (12tc, 13.7s) | PASS (13tc, 15.7s) | PASS (12tc, 14.2s) | PASS (8tc, 11.8s) | PASS (13tc, 15.7s) | PASS (8tc, 10.5s) | PASS (8tc, 10.4s) | PASS (8tc, 12.4s) | PASS (13tc, 17.5s) |
| `10_add_cli_flag` | `refactor` | HANG (76tc, 90.0s) | PASS (5tc, 9.7s) | PASS (5tc, 9.1s) | PASS (5tc, 9.2s) | HANG (18tc, 90.0s) | PASS (5tc, 9.7s) | PASS (5tc, 8.1s) | PASS (5tc, 9.8s) | PASS (5tc, 11.2s) | HANG (20tc, 90.0s) |
| `11_fix_cache_lru` | `refactor` | HANG (44tc, 90.0s) | HANG (22tc, 90.0s) | HANG (21tc, 90.0s) | HANG (17tc, 90.0s) | HANG (10tc, 90.0s) | HANG (19tc, 90.0s) | HANG (19tc, 90.0s) | HANG (20tc, 90.0s) | HANG (19tc, 90.0s) | HANG (18tc, 90.0s) |
| `12_fix_env_parser` | `refactor` | PASS (11tc, 18.6s) | PASS (9tc, 22.6s) | PASS (8tc, 25.0s) | PASS (9tc, 28.0s) | PASS (11tc, 39.8s) | PASS (8tc, 23.1s) | PASS (14tc, 44.6s) | PASS (6tc, 14.4s) | PASS (6tc, 16.6s) | PASS (6tc, 18.0s) |
| `13_write_validator_module` | `create` | PASS (4tc, 7.9s) | PASS (4tc, 9.3s) | PASS (11tc, 38.0s) | PASS (16tc, 86.7s) | HANG (15tc, 90.0s) | PASS (11tc, 37.2s) | PASS (4tc, 10.7s) | PASS (9tc, 33.4s) | PASS (4tc, 14.4s) | PASS (4tc, 13.9s) |
| `14_write_cli_stats` | `create` | PASS (5tc, 8.5s) | PASS (4tc, 8.7s) | PASS (5tc, 16.0s) | PASS (8tc, 20.9s) | PASS (3tc, 11.4s) | PASS (4tc, 11.4s) | PASS (3tc, 8.0s) | PASS (4tc, 11.1s) | PASS (3tc, 11.2s) | PASS (5tc, 16.0s) |
| `15_write_markdown_toc` | `create` | HANG (48tc, 90.0s) | HANG (24tc, 90.0s) | HANG (18tc, 90.0s) | HANG (11tc, 90.0s) | HANG (7tc, 90.0s) | PASS (8tc, 27.1s) | HANG (16tc, 90.0s) | HANG (18tc, 90.0s) | HANG (17tc, 90.0s) | HANG (20tc, 90.0s) |
| `16_debug_pipeline_chain` | `debug` | PASS (9tc, 30.3s) | PASS (12tc, 24.4s) | PASS (13tc, 23.9s) | PASS (15tc, 48.1s) | PASS (9tc, 28.4s) | PASS (11tc, 28.0s) | PASS (9tc, 17.7s) | PASS (13tc, 30.2s) | PASS (10tc, 31.7s) | PASS (12tc, 41.2s) |
| `17_fix_interval_merger` | `debug` | HANG (51tc, 90.0s) | PASS (14tc, 60.2s) | PASS (11tc, 32.1s) | PASS (5tc, 13.1s) | PASS (7tc, 30.6s) | PASS (19tc, 56.0s) | PASS (18tc, 61.9s) | PASS (7tc, 19.2s) | PASS (7tc, 27.9s) | PASS (6tc, 17.0s) |
| `18_fix_expr_evaluator` | `debug` | FAIL (37tc, 83.1s) | HANG (15tc, 90.0s) | HANG (14tc, 90.0s) | HANG (11tc, 90.0s) | HANG (9tc, 90.0s) | FAIL (8tc, 49.4s) | HANG (13tc, 90.0s) | HANG (11tc, 90.0s) | HANG (11tc, 90.0s) | HANG (13tc, 90.0s) |

## Target Diagnostics

### lfm3_24l_qad_q4_0_off (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_qad_q4_0_b128 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_qad_q4_0_b256 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_qad_q4_0_b512 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_qad_q4_0_b1024 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_q4_k_m_b256 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_q5_k_m_b256 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_24l_q6_k_b256 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)

### lfm3_28l_dus_qad_q4_0_b256 (failed)

- gBench gorilla_apibench exited 2 ([INFRA REQUIRED] gorilla_apibench cannot run and must not be skipped: the APIBench AST scorer needs tree_sitter, tree_sitter_python (pip install 'tree-sitter==0.21.3' 'tree-sitter-python==0.21.0'). Provision the prerequisites and re-run - see 'docs/evals/gorilla_apibench.md'.)
- gBench t_eval exited 2 (st not be skipped: requires sentence-transformers and networkx (not installed): the vendored T-Eval evaluators need sentence-transformers (+torch) for the canonical BERTScore semantic matching used by the Plan/Reason/Retrieve/Understand scorers and networkx for the plan graph matching (pip install sentence-transformers networkx). Provision the prerequisites and re-run - see 'docs/evals/t_eval.md'.)
