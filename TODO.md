# `scManifold-NMF` (v5) 顶刊重构与实验推进 TODO

> 分支：`refactor/v5-clean`（`main` 与 `results_v3` 冻结保护）

## 阶段一：工程重构与第一性原理定型
- [x] **1.1** 安全快照备份 `v4` 工作区并新建 `refactor/v5-clean` 分支
- [x] **1.2** 抽离标准 Python 包 `src/scmanifold_nmf/`（`graph.py`, `init.py`, `model.py`），归档废弃探针至 `legacy/`
- [x] **1.3** 编写并通过数学与工程不变量自测 `tests/test_invariants.py`（非负性、本底包络、KKT 梯度、OOS 单细胞一致、CSR 精度等价）
- [x] **1.4** 完成 RTX 4050 A/B 验证：砍掉 `loss_geo` 彻底斩断 Goodhart 循环论证，同时提升 `knn_pres`/`ora_uniq` 且速度翻倍
- [x] **1.5** 诊断并精修组成型本底 $b$（升级为无魔数闭式岭回归初始化 $b_g^{(0)}=\bar{x}_g/(1+\lambda_b r_g^2)$ 与自然代数上界包络，取消 `q10` 启发式截断，`pbmc68k` 漏网 `hk4` 从 6 降至 2 且不伤害 `paul15`/`pancreas`）

## 阶段二：生物学深度 Case Study（顶刊胜负手）
- [x] **2.1** `pancreas`（小鼠 E15.5 胰腺内分泌发育）：完整剥离 S 期（*Mcm/Pcna*）、G2/M 期（*Top2a/Cdk1*）、*Neurog3+* 过渡态与 Beta/Alpha/Epsilon 分支，本底 $b$ 无监督吸收外分泌环境 RNA（*Ctrb1/Clps/Pnliprp1*）及核糖体本底；同框暴露 `cNMF`（9/10 程序被 *Ctrb1* 污染、丢失 S 期）与 `scPNMF`（浪费 1 个潜维吸收垃圾本底、丢失 *Ins1/Ins2* 与 *Gcg/Ghrl* 分化）的失败模式
- [x] **2.2** `kang2018_donor`（跨供体 IFN-$\beta$ 免疫刺激）：在未见供体（101 & 107）上实现 `IFN AUC = 0.9986` 与极低谱系泄漏 `eta2 = 0.0718`（比 `cNMF`/`NMF-CD` 的 `0.6340` 干净近 9 倍），同时将单核特异性趋化因子（*CXCL10/CCL8/CCL2*）独立剥离为 P5
- [x] **2.3** 生成可直接用于论文 Fig 4 的高分辨对比图（`figures/Fig4_v5_case_studies.png/.pdf`）与可追溯基因程序表（`results_v5_case_studies/`）

## 阶段三：完整 3 种子基准、消融与新基线补齐（脚本就绪，终端运行中）
- [ ] **3.1** 补齐原生计数非负基线 **`scHPF`**（GPU 精确 2D-GEMM CAVI；4 套 NB 合成基准已落盘 `sim_v5_summary.csv`，等待真实数据集完成）
- [ ] **3.2** 跑满 `v5`（无 `loss_geo`、纯 3 超参）在 7 个核心真实基准与 4 套 NB 合成集上的 3 种子结果
- [ ] **3.3** 重跑干净的 **5 行结构化消融表**（`w/o KKT`、`w/o Manifold`、`w/o Ortho`、`w/o Basal`、`w/o SPA`）+ $T \in \{0,1,2,4,6\}$ 敏感性曲线 + 无监督选秩 $K$ 指南
- [ ] **3.4** 补齐“统一球面归一化 vs 原生坐标”双口径公平性附录审计

## 阶段四：叙事与文档定稿
- [x] **4.1** 同步重写 `核心叙事.md` 与新增 `README.md`，与 `src/scmanifold_nmf/` 代码和已验证 `v5` 实测表 100% 对齐
- [x] **4.2** 新增一键汇总脚本 `experiments/summarize_v5_results.py`（待第三步 CSV 落盘后一键生成 `STEP3_SUMMARY_TABLES.md` 并合并回 `main`）
