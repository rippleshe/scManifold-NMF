# 单细胞基因程序分解相关文献核验清单

> **来源说明**：以下文献的标题、作者、期刊、发表年份与 DOI 均于 2026-12-24 通过 OpenAlex 接口逐条核验，结构化记录见 [source_manifest.json](source_manifest.json)。

---

## 一、相关方法定位对比

| 编号 | 方法与作者 | 年份与期刊 | DOI 或链接 | 核心机制 | 与 scManifold-NMF 的主要差异 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| E001 | cNMF（Kotliar 等） | 2019，*eLife* | https://doi.org/10.7554/elife.43803 | 多次随机重启聚类共识与方差缩放基因谱 | 无细胞流形正则与前向编码器；未见细胞需重新求解非负回归，物理字典串扰与看家污染偏高 |
| E002 | scHPF（Levitin 等） | 2019，*Mol Syst Biol* | https://doi.org/10.15252/msb.20188557 | 层级伽马-泊松变分推断（原始计数输入） | 无流形保持项与单次前向编码器，跨种子一致性偏低，跨供体刺激程序中谱系方差偏高 |
| E003 | scPNMF（Song 等） | 2021，*Bioinformatics* | https://doi.org/10.1093/bioinformatics/btab273 | 硬绑定投影非负分解（$W = H^\top$）与基向量筛选 | 强制编码与字典转置一致，正交性强但在重叠连续轨迹和高背景条件下易丢失因子 |
| E004 | GNMF（Cai 等） | 2010/2011，*IEEE TPAMI* | https://doi.org/10.1109/tpami.2010.231 | 训练期图拉普拉斯正则非负分解 | 属于直推式建模，测试期须放弃细胞图退回固定字典非负回归，连续轨迹测地保真回落且跨供体波动较大 |
| E005 | LDVAE（Svensson 等） | 2020，*Bioinformatics* | https://doi.org/10.1093/bioinformatics/btaa169 | 神经网络编码器与无非负约束的线性解码负二项变分自编码器 | 支持原生计数与单次前向编码，但缺少非负约束导致跨种子旋转不一致、串扰偏高及刺激与谱系混淆 |
| E012 | Spectra（Kunes 等） | 2023/2024，*Nat Biotechnol* | https://doi.org/10.1038/s41587-023-01940-3 | 结合细胞类型注释与先验基因集的半监督因子分解 | 依赖已有细胞注释与先验通路知识库；scManifold-NMF 全程无监督从头发现程序 |
| E013 | starCAT（Kotliar 等） | 2025，*Nat Methods* | https://doi.org/10.1038/s41592-025-02793-1 | 通过固定字典非负回归将查询细胞映射至参考程序 | 侧重将新细胞注释到既有参考字典，测试端仍使用迭代非负最小二乘 |
| E014 | scArches（Lotfollahi 等） | 2021/2022，*Nat Biotechnol* | https://doi.org/10.1038/s41587-021-01001-7 | 基于适配层微调的深度非线性参考图谱迁移 | 面向跨队列批次整合与细胞映射，不以无监督加性基因字典分解为目标 |
| E010 / E011 | LISTA（Gregor & LeCun）；算法展开综述（Monga 等） | 2010，*ICML*；2021，*IEEE SPM* | https://openalex.org/W2118103795 ；https://doi.org/10.1109/msp.2020.3016905 | 将迭代优化步骤展开为可微前向计算层 | 通用稀疏编码框架；本文将其引入单细胞非负分解，构造四步近端 KKT 展开层并结合批内球面概率散度与相对离散度加权闭式本底 |
| E034–E036 | ONMF（Ding 等）；vMF 球面聚类（Banerjee 等）；SNE（Hinton & Roweis） | 2006，*KDD*；2005，*JMLR*；2002，*NeurIPS* | https://doi.org/10.1145/1150402.1150420 ；https://openalex.org/W2145001205 ；https://openalex.org/W2157444450 | 非负软正交乘性步与球面条件概率 KL 对齐 | 本文直接将上述经典组件与近端 KKT 展开、相对离散度加权本底统一于免预构全局 kNN 图的归纳分解框架 |

---

## 二、基础方法、公开基准与先验库链接

- **基础非负分解与初始化**：Lee & Seung（1999，*Nature*，https://doi.org/10.1038/44565）；Lee & Seung（2000，*NeurIPS*，https://openalex.org/W2135029798）；Boutsidis & Gallopoulos（2007/2008，*Pattern Recognition*，https://doi.org/10.1016/j.patcog.2007.09.010）；Yang & Oja（2010，*IEEE TNN*，https://doi.org/10.1109/tnn.2010.2041361）。
- **单细胞软件与可视化基础设施**：Wolf 等（2018，*Genome Biology*，Scanpy，https://doi.org/10.1186/s13059-017-1382-0）；Bergen 等（2020，*Nat Biotechnol*，scVelo，https://doi.org/10.1038/s41587-020-0591-3）；Gayoso 等（2022，*Nat Biotechnol*，scvi-tools，https://doi.org/10.1038/s41587-021-01206-w）；Pedregosa 等（2011，*JMLR*，scikit-learn，https://openalex.org/W2997591727）；McInnes 等（2018，*arXiv*，UMAP，https://doi.org/10.48550/arxiv.1802.03426）。
- **专用原始计数环境 RNA 去污染工具（互补定位）**：Young & Behjati（2020，*GigaScience*，SoupX，https://doi.org/10.1093/gigascience/giaa151）；Yang 等（2020，*Genome Biology*，DecontX，https://doi.org/10.1186/s13059-020-1950-6）；Fleming 等（2023，*Nature Methods*，CellBender，https://doi.org/10.1038/s41592-023-01943-7）。
- **八套公开真实单细胞数据集**：Paul 等（2015，*Cell*，https://doi.org/10.1016/j.cell.2015.11.013）；Bastidas-Ponce 等（2019，*Development*，https://doi.org/10.1242/dev.173849）；Setty 等（2019，*Nat Biotechnol*，https://doi.org/10.1038/s41587-019-0068-4）；Kang 等（2017/2018，*Nat Biotechnol*，https://doi.org/10.1038/nbt.4042 ，原始数据 https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583）；Zheng 等（2017，*Nat Commun*，https://doi.org/10.1038/ncomms14049）；Szabo 等（2019，*Nat Commun*，https://doi.org/10.1038/s41467-019-12464-3）；Haber 等（2017，*Nature*，https://doi.org/10.1038/nature24489）。
- **通路先验库与多重检验**：Müller-Dott 等（2023，*Nucleic Acids Research*，CollecTRI，https://doi.org/10.1093/nar/gkad841）；Liberzon 等（2015，*Cell Systems*，MSigDB Hallmark，https://doi.org/10.1016/j.cels.2015.12.004）；Benjamini & Hochberg（1995，*JRSS-B*，https://doi.org/10.1111/j.2517-6161.1995.tb02031.x）。
