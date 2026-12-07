# 实验状态盘点与数据口径核查（Status & Data Lineage）

> 记录当前项目中哪些实验与模型已基于最新采集器完成、哪些基于旧版采集器（需注意数据口径或重跑），以及哪些尚未运行或待开发。

---

## 一、 基于最新优化版采集器的可用结果（可直接用于论文）

最新采集器核心特性：`perf_event_open` 真计数（`auto`）+ `tracepoint:exceptions:page_fault_user` + `SIGSTOP`/`SIGCONT` 冷启动同步 + 内核态 Per-CPU 加权 IP 聚合 + `4000 Hz` 频率采样 + `/proc/kallsyms` & 用户态过滤符号化（已剥离 LBR）。

| 实验项目 | 结果目录 / 文件 | 核心可用数据 |
| :--- | :--- | :--- |
| **测量正确性对齐**（`bench_mem -r 160`） | `results/correctness_optimized_fixed/`<br>`results/correctness_optimized_agg/`<br>`results/correctness_optimized_hotspot/` | • `minor_faults` vs `/proc/<pid>/stat`：误差 **0.0042%**（比值 `1.0000`）<br>• `instructions` vs `perf stat`：误差 **2.00%**（比值 `0.9800`）<br>• `cycles` vs `perf stat`：误差 **5.79%**（比值 `0.9421`）<br>• 函数热点归因：`<unknown>` **0%**，Top-1 匹配 **100%**（`workload_random_llc` @ `bench_mem.c:25`） |
| **跨工具性能与存储横评**（`bench_mem -r 80`，5 轮均值） | `results/cross_tool_benchmark/cross_tool_overhead.md` | • Baseline：`4765.41 ± 76.16 ms` (`+0.00%`)<br>• `perf stat`：`4740.70 ± 79.69 ms` (`-0.52%`, `0.25 KB`)<br>• `perf record (-g)`：`4587.79 ± 102.56 ms` (`-3.73%`, `1740.70 KB`)<br>• `eBPF (WindowSnapshot)`：`4602.70 ± 106.41 ms` (`-3.41%`, `4.84 KB`)<br>• `eBPF (Event Attribution)`：`4814.64 ± 37.89 ms` (`+1.03%`, `38.57 KB`) |
| **微基准访存方向验证** | `results/micro_bench_20261122_224921/` | 顺序基线、随机 LLC Miss、跨页 dTLB Miss（激增 12.5 倍）、高密缺页 4 类模式趋势全部符合预期 |
| **参数敏感性与稳定性** | `results/sensitivity_20261128_203823/`<br>`results/stability_20261128_205452/` | 10 轮重复运行核心指标变异系数 `CV < 0.8%` |
| **XSBench 科学计算案例** | `results/case_study_xsbench/`<br>`docs/xsbench_case_study_report.md` | `O0/O2/O3` 自动切分 `init`/`steady`，定位 `dTLB MPKI` 升至 `21.22` 与头号热点 `grid_search` |
| **新版 `O0~O3` 全量数据集与特征工程** | `data/llvm_test_suite/manifest_bcc_{O0,O1,O2,O3}.jsonl`<br>`train_set/run_features*.parquet`<br>`train_set/pairs*.parquet` | • 新版采集器（`--track-children --pmu-backend bcc` + `4000 Hz` + `tracepoint` 缺页）采集 `O0~O3` 共 `580` 条运行（保留 `572` 条，覆盖 `144` 个程序，`1,706` 条配对，`log_ratio` 标准差 `1.1696`）<br>• `llc_mpki`/阶段 LLC 特征在无 `llc_load_misses` 时回退至 `cache-misses` 代理（`llc_store_misses`），`samples_per_ms` 与 `win_*_min` 补充 `log1p` 变换，剔除 4 个零方差特征后保留 **50 维有效特征** |
| **主线 `PairTransformer` 重训与调优** | `train_set/model_transformer.pt`<br>`train_set/model_transformer_eval.json`<br>`train_set/score_eval.json`<br>`train_set/score_time_eval.json` | • 针对 `O0~O3` 全量数据集调优配置（`d_model=64, nlayers=3, ffn=256, dropout=0.20, wd=3e-4, huber_delta=0.40, batch=32, noise=0.012`，`178,436` 参数）<br>• Val 集（22 程序 / 252 对）：`MAE=0.3274`、`R²=0.8011`、`dir_acc=0.9407`、`acc_3cls=0.865`<br>• Test 集（22 程序 / 254 对）：`MAE=0.2984`、`R²=0.8405`、`dir_acc=0.9016`、`acc_3cls=0.839`、`aux_acc_3cls=0.831`（其中 `O0-O1/O2/O3` 方向准确率 `95.24%/95.24%/90.48%`，`O1-O3` `90.48%`，`O2-O3` `85.71%`）<br>• 单程序锚点打分（`O0` 为基准，`423` 锚点，已按新口径重调 `score_tune_fine_variant_best.json`）：`MAE=0.1411`、`Pearson r=0.9733`、非基准方向准确率 **`98.94%`**、四档位准确率 **`81.80%`**<br>• 真实时间外部验证（`strict 419/423`）：模型分数 vs `score_time` `Pearson r=0.8832`、方向一致率 **`94.98%`**、档位一致率 **`83.29%`** |
| **目标函数消融与数据质检** | `train_set/objective_ablation.md`<br>`train_set/data_quality_audit.json`<br>`docs/new-repo-plan/current-data-quality-audit.md` | • 目标函数消融（120 epochs）：`reg_ce`（`aux_class_lambda=0.05`）综合最优（`score=4.8497`，`aux_3cls=0.8110`，`O2-O3 tie recall=1.0000`）<br>• 数据质检审计：580 条运行保留 572 条（过滤 8 条低迭代），`O0~O3` 全口径对齐 |
| **汇总对比报告** | `docs/perf_comparison_and_validation_report.md` | 已更新并同步至 `mem-ebpf/实验评测-perf对比测试与正确性验证报告.md` |

---

## 二、 历史消融与旧版口径产物（供参考）

以下扩展实验文件仍保留了早先 4 变体（`O0~O3`，509 runs / 1494 pairs）旧口径快照：

| 项目 | 位置 | 说明 |
| :--- | :--- | :--- |
| **方法学开销历史实验** | `results/overhead_20261122_230543/` | 旧版 kprobe 时代测试，开销数据已被 `cross_tool_benchmark/` 替代 |
| **扩展 Token 分支与旧校准对比** | `train_set/category_token*`, `hotspot_token*`, `fixed_work_*`, `uncertainty_anchor_weighting_comparison.md` | 基于旧版 4 变体数据集的输出 |

---

## 三、 BOLT 独立扩展实验（与 `O0~O3` 主线完全隔离）

- **BOLT 独立目录与调参配置**：
  - 数据与中间产物隔离至 `data/bolt_case_study/` 与 `train_set_bolt/`，不覆盖 `O0~O3` 主数据集（`data/llvm_test_suite/`）及主模型产物（`train_set/`）。
  - `experiments/llvm_test_suite/bolt_optimize.sh`：LLVM BOLT 二进制代码重排对比案例（对应论文 5.4.2 节；默认读取/输出至 `data/bolt_case_study/`，支持 `-F <程序列表>` 过滤）。
  - `experiments/llvm_test_suite/run_bolt_pipeline.sh`：BOLT 独立特征提取、配对、锚点、校准、精调与打分流水线（`--variants O2-bolt,O2-bolt-opt,O3-bolt,O3-bolt-opt` + `--config bolt_transformer`）。
- **BOLT 全量实测与调参结果**（`train_set_bolt/`）：
  - **样本规模**：`O2-bolt` / `O2-bolt-opt` / `O3-bolt` / `O3-bolt-opt` 各采集 174 个基准，语义过滤后保留 `692` 条运行（每变体 173）、`173` 个程序、`2,076` 个配对样本。
  - **PairTransformer (`bolt_transformer`, 2 层 / FFN 128 / dropout=0.15 / wd=2e-4 / huber_delta=0.25)**：Test `MAE=0.1235`、`R²=0.5319`、`dir_acc=88.42%`、`acc_3cls=71.5%`。
  - **参考锚点评分 (`score_program.py`, 基线 `O2-bolt`)**：`MAE(score_log)=0.0537`、`Pearson r=0.9195`、排除基线方向准确率 `82.08%`（死区三态一致率 `80.78%`）、档位准确率 `63.73%`。
- **BOLT 6 变体联合实验**（`data/bolt_6variants/` → `train_set_bolt_6v/`，含 `O2, O2-bolt, O2-bolt-opt, O3, O3-bolt, O3-bolt-opt`）：
  - **样本规模**：`980` 条运行记录（`O2`/`O3` 各 `144` 条，4 个 BOLT 变体各 `173` 条）、`173` 个程序、`4,668` 个配对样本。
  - **PairTransformer (`bolt_transformer`)**：Test `MAE=0.1442`、`R²=0.6641`、`dir_acc=91.13%`、`acc_3cls=76.58%`（其中 `O2-bolt` vs `O2-bolt-opt` `dir_acc=82.35%`，`O3-bolt` vs `O3-bolt-opt` `dir_acc=100.0%`）。
  - **参考锚点评分 (`score_program.py`, 基线 `O2`)**：`MAE(score_log)=0.0623`、`Pearson r=0.9567`、排除基线方向准确率 `99.17%`（全量 `92.94%`，死区三态一致率 `87.50%`）、档位准确率 `72.45%`。
