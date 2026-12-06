# 当前数据质量审计

> 生成时间：2026-12-06 11:09:01Z  
> 生成脚本：[scripts/audit_train_set_quality.py](../../scripts/audit_train_set_quality.py)  
> 完整 JSON：[data_quality_audit.json](../../train_set/data_quality_audit.json)

## 1. 当前口径

1. 当前 raw/curated manifests 已是严格的 145x4，shared_program_count=None。
2. 当前训练链路使用的 run_features 是过滤后的子集：572 runs、1706 pairs、423 anchors。
3. 当前过滤后仍只有 141 个完整四变体程序，另有 3 个程序缺至少一个 variant。

## 2. 语义过滤完整名单

1. 当前 curated 账本共 580 runs，其中 8 runs 被语义过滤，保留 572 runs。
2. 过滤原因里 `low_active_pid_count=8`，`nonpositive_cycles_per_iter=0`。
3. 完整名单在 [data_quality_audit.json](../../train_set/data_quality_audit.json) 的 `semantic_filter.filtered_runs`。

| Variant | Program | active_pid_count | cycles_per_iter | reasons |
| --- | --- | --- | --- | --- |
| O0 | Bullet | 4 | 45220618865.33 | low_active_pid_count |
| O0 | PAQ8p | 2 | 70092897166.50 | low_active_pid_count |
| O0 | SciMark2-C | 2 | 140425006179.00 | low_active_pid_count |
| O0 | mafft | 3 | 70178441802.00 | low_active_pid_count |
| O1 | PAQ8p | 4 | 105337092769.00 | low_active_pid_count |
| O1 | SciMark2-C | 4 | 23784664689.00 | low_active_pid_count |
| O2 | SciMark2-C | 4 | 23647065225.67 | low_active_pid_count |
| O3 | SciMark2-C | 4 | 47732323169.33 | low_active_pid_count |

## 3. 严格时间过滤与缺失基线

1. 当前 run_features 里有 5 runs 进不了 strict-time 输入，主要原因都是低 `active_window_ratio`。
2. 另有 9 条 run（分布在 4 个程序上）虽通过 strict 输入检查，但缺 strict O0 baseline。
3. 完整名单分别在 [data_quality_audit.json](../../train_set/data_quality_audit.json) 的 `strict_time_filter.filtered_runs`、`strict_time_filter.missing_strict_baseline_rows` 与 `strict_time_filter.missing_strict_baseline_programs`。

| Variant | Program | active_window_ratio | active_windows | windows | reasons |
| --- | --- | --- | --- | --- | --- |
| O0 | sim | 0.0368 | 2523 | 68535 | low_active_window_ratio |
| O1 | MiBench_consumer-typeset | 0.0571 | 2674 | 46851 | low_active_window_ratio |
| O1 | sim | 0.0252 | 1666 | 66124 | low_active_window_ratio |
| O2 | MiBench_consumer-typeset | 0.0803 | 3738 | 46558 | low_active_window_ratio |
| O2 | sim | 0.0366 | 2407 | 65710 | low_active_window_ratio |

### 3.1 缺失 strict O0 baseline 的程序

| Program | present_variants | strict_input_variants | missing_variants |
| --- | --- | --- | --- |
| Bullet | O1, O2, O3 | O1, O2, O3 | O0 |
| PAQ8p | O2, O3 | O2, O3 | O0, O1 |
| mafft | O1, O2, O3 | O1, O2, O3 | O0 |
| sim | O0, O1, O2, O3 | O3 |  |

### 3.2 缺失 strict O0 baseline 的 run

| Variant | Program | active_window_ratio | wall_time_sec |
| --- | --- | --- | --- |
| O1 | Bullet | 1.0000 | 60.05 |
| O1 | mafft | 1.0000 | 60.03 |
| O2 | Bullet | 0.9889 | 60.04 |
| O2 | PAQ8p | 0.9714 | 60.04 |
| O2 | mafft | 1.0000 | 60.03 |
| O3 | Bullet | 1.0000 | 60.08 |
| O3 | PAQ8p | 0.9714 | 60.07 |
| O3 | mafft | 1.0000 | 60.03 |
| O3 | sim | 0.1597 | 59.99 |

## 4. 过滤后覆盖缺口

1. 当前过滤后的 run_features 覆盖 144 个程序，其中完整四变体程序 141 个。
2. 不完整程序共有 3 个，完整名单在 [data_quality_audit.json](../../train_set/data_quality_audit.json) 的 `coverage_gaps.incomplete_programs`。

| Program | present_variants | missing_variants |
| --- | --- | --- |
| Bullet | O1, O2, O3 | O0 |
| PAQ8p | O2, O3 | O0, O1 |
| mafft | O1, O2, O3 | O0 |

## 5. O2/O3 难例与 tie 区间

1. O2/O3 是当前最难的近邻变体：test `acc_3cls=0.8182`，`aux_tie_recall=0.0000`。
2. 当前 O2/O3 全量程序里，repeat-timing 候选 2 个，tie/near-tie 阈值候选 25 个。
3. 完整名单在 [data_quality_audit.json](../../train_set/data_quality_audit.json) 的 `pair_difficulty.o2_o3_programs`。

| Pair | n_programs | tie_rate | median_|log_ratio| | test_acc_3cls | test_aux_tie_recall |
| --- | --- | --- | --- | --- | --- |
| O1-O2 | 143 | 0.1329 | 0.2935 | 0.5714 | 0.0000 |
| O1-O3 | 143 | 0.0490 | 0.4056 | 0.7619 | nan |
| O2-O3 | 144 | 0.0139 | 0.4187 | 0.8182 | 0.0000 |

### 5.1 O2/O3 样本分流建议

| Program | abs_log_ratio | label | action_bucket | O2_active_ratio | O3_active_ratio |
| --- | --- | --- | --- | --- | --- |
| VersaBench_bmm | 0.0208 | tie | tie_threshold_candidates | 1.0000 | 1.0000 |
| llubenchmark | 0.0400 | tie | tie_threshold_candidates | 1.0000 | 1.0000 |
| MiBench_consumer-jpeg | 0.0533 | i_better | near_tie_threshold_candidates | 0.6129 | 0.7665 |
| DOE-ProxyApps-C_CoMD | 0.0538 | j_better | near_tie_threshold_candidates | 0.9933 | 1.0000 |
| DOE-ProxyApps-C++_HACCKernels | 0.0591 | i_better | near_tie_threshold_candidates | 0.9945 | 1.0000 |
| FreeBench_pcompress2 | 0.0672 | i_better | near_tie_threshold_candidates | 0.9942 | 0.9991 |
| McCat_05-eks | 0.0744 | i_better | near_tie_threshold_candidates | 0.5742 | 0.6858 |
| mediabench_mpeg2_mpeg2dec | 0.0769 | i_better | near_tie_threshold_candidates | 0.8296 | 0.9984 |
| McCat_12-IOtest | 0.0819 | i_better | near_tie_threshold_candidates | 1.0000 | 0.9959 |
| MiBench_automotive-bitcount | 0.1013 | i_better | near_tie_threshold_candidates | 0.9971 | 0.9967 |
| Olden_treeadd | 0.1325 | i_better | near_tie_threshold_candidates | 0.9982 | 0.9983 |
| McCat_17-bintr | 0.1690 | i_better | near_tie_threshold_candidates | 0.9967 | 0.9973 |
| TSVC_Symbolics-dbl | 0.1809 | i_better | near_tie_threshold_candidates | 1.0000 | 0.9931 |
| Prolangs-C++_city | 0.1936 | i_better | near_tie_threshold_candidates | 0.7848 | 0.9978 |
| Fhourstones | 0.1957 | i_better | near_tie_threshold_candidates | 1.0000 | 0.9959 |

## 6. 建议的下一步

1. P1 - 优先补 run_features 过滤口径与文档同步：当前 curated 账本是 145x4，但进入训练链路的只剩 572 runs；语义过滤丢掉了 8 runs，必须以过滤后口径描述模型结果。
1. P2 - 优先补 strict-time 真值而不是继续扩样：严格时间口径先在输入阶段筛掉了 5 runs，另有 9 条 run（分布在 4 个程序上）缺 strict O0 baseline。
1. P3 - 把 O2/O3 难例拆成补采、调阈值、补时序特征三类处理：O2/O3 难例里 repeat-timing 候选 2 个，tie/near-tie 阈值候选 25 个；剩余 117 个更适合先查时序特征。
1. P4 - 把 10 个缺失变体程序从主评估口径里单列：当前只有 141 个程序保留了完整 O0/O1/O2/O3，仍有 3 个程序在过滤后缺变体。

