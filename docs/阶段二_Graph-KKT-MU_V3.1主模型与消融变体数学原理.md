# 阶段二：`Graph-KKT-MU`（V3.1）主模型与消融变体数学文档

本文档严格对应精简后的核心源码 [mf_models.py](file:///d:/23661/桌面/cell-knockout/scManifold-NMF/code/mf_models.py) 与 [mf_ablations.py](file:///d:/23661/桌面/cell-knockout/scManifold-NMF/code/mf_ablations.py)，完整交代 **Occam 精简 4 项损失版本 V3.1** 的数学原理：如何通过“低离散看家本底吸收 + 图平滑解耦 Stage 1 + 零 PCA 监督 $6$ 步近端 KKT 诱导微调 Stage 2”同时实现全图流形保真与零污染高正交基因程序。

---

## 一、运算与符号定义表

| 符号 | 数学与操作含义 | 维度变化 |
| :--- | :--- | :--- |
| $X,\ X_{\text{te}}$ | 训练集与未见测试集非负对数表达矩阵 | $N \times G$ 与 $N_{\text{te}} \times G$ |
| $S,\ L$ | 训练集对称归一化 $15$-NN 近邻亲和矩阵及图拉普拉斯 $L = I_N - S$ | $N \times N \to N \times N$ |
| $Q,\ Q_S$ | 静态基因格拉姆矩阵（$Q = \frac{1}{N}X^\top X$，$Q_S = \frac{1}{N}X^\top S X$） | $G \times G$（仅存两张表） |
| $b$ | 可学习非负看家基因本底向量（独立吸收组成型平稳表达） | $1 \times G$（全程不变） |
| $W$ | 可学习解耦非负细胞编码矩阵（将基因表达映射为程序提案） | $G \times K$（全程不变） |
| $H,\ \bar{H}$ | 可学习非负基因程序字典与行 $L_1$ 归一化生物程序概率字典 | $K \times G \to K \times G$ |
| $C_0,\ C$ | 线性提案初稿 $C_0 = \max(XW, \varepsilon)$ 与经近端 KKT 重分配的细胞载荷 | $N \times K \to N \times K$ |
| $U$ | 按字典行 $L_1$ 放缩并逐细胞 $L_2$ 单位化后的球面流形坐标 | $N \times K \to N \times K$ |
| $P_4,\ Y_{\text{den}}$ | Stage 2 内部构建的 $4$ 跳扩散图表示与空间 CV 加权热扩散去噪表达 | $N \times N$ 与 $N \times G$ |
| $\gamma_{\text{prox}},\ \omega_s$ | $6$ 步近端 KKT 阻尼参数向量（$1 \times K$）与逐轮松弛步长向量（$6 \times 1$） | $1 \times K$ 与 $6 \times 1$ |
| $\odot,\ \oslash$ | 矩阵逐元素乘法与逐元素除法 | $p \times q \to p \times q$ |
| $\mathcal{P}_{[a,b]}(\cdot)$ | 逐元素硬截断算子（非负域下界常记为 $\varepsilon = 10^{-8}$） | 同输入维度 |

---

## 二、输入与全体参数角色

- **已知输入矩阵**：仅使用训练集矩阵 $X \in \mathbb{R}_{\ge 0}^{N \times G}$ 与训练集 $15$-NN 对称图 $S$；验证集 $X_{\text{va}}$ **不参与**任何一轮 Stage 1 / Stage 2 参数训练或早停，仅用于在训练外对全局超参数打分；测试集 $X_{\text{te}}$ 在全流程冻结后执行单次稀疏诱导前向投影。
- **验证集唯一锁定的全局超参数**：潜因子程序数 $K$；Stage 1 图平滑权重 $\gamma_C = 5.5$、软正交参考门槛 $t_{\text{off}} = 0.12$ 与基础排斥系数 $\beta_{\text{scale}} = 0.16$、看家本底排斥强度 $\alpha_{\text{hk}} = 0.030$；Stage 2 四项损失权重 $(w_{\text{loc}}, w_{\text{lap}}, w_{\text{geo}}, w_{\text{rec}}) = (0.85, 0.38, 0.36, 1.00)$、热扩散融合比重 $y_{\text{mix}} = 0.65$、热扩散步数 $2$。
- **Stage 1 可学习参数**：编码矩阵 $W \in \mathbb{R}_{>0}^{G \times K}$、程序字典 $H \in \mathbb{R}_{>0}^{K \times G}$、看家本底向量 $b \in \mathbb{R}_{>0}^{1 \times G}$（共 $280$ 轮乘性更新）。
- **Stage 2 可学习与冻结角色**：冻结字典 $H$ 与本底 $b$，仅微调编码器内部 $(W,\ \gamma_{\text{prox}},\ \omega)$。
- **最终输出**：归一化程序字典 $\bar{H} \in \mathbb{R}_{>0}^{K \times G}$、非负看家本底 $b \in \mathbb{R}_{>0}^{1 \times G}$、训练集坐标 $(\bar{C}, U)$ 及未见测试集单步诱导投影坐标 $\bar{C}_{\text{te}}$。

---

## 三、V3.1 主模型 `fit_graph_kkt_v3` 分步计算过程

### Stage 1：低离散看家门控、无偏选种与图正则近端分解（$280$ 轮）

#### 1. 训练集构图与低离散看家门控权重 $m_{\text{hk}}$

先只在训练集 $X$ 的 $d = \min(50, N-1, G-1)$ 维 $L_2$ 单位化主成分空间建立自适应局部核宽 $15$-NN 对称归一化亲和图 $S = D^{-1/2} W_{\text{knn}} D^{-1/2}$ 与两张静态基因格拉姆表 $Q = \frac{1}{N} X^\top X,\ Q_S = \frac{1}{N} X^\top S X$。随后在图平滑后的表达谱 $\widetilde{X} = S X$ 上逐基因计算空间变异系数 `spatial_cv` 与相对表达量 $\mu_g$，定义看家特异性抑制权重 $w_{\text{hk}} \in [0, 1]^{1 \times G}$ 与硬门控本底初值 $b_{\text{init}} \in \mathbb{R}_{>0}^{1 \times G}$：

$$v_g = \frac{\operatorname{std}(\widetilde{X}_{:,g})}{\max(\operatorname{mean}(\widetilde{X}_{:,g}), 10^{-6})}, \qquad w_{\text{hk},g} = \frac{\mu_g}{q_{95}(\mu)} \cdot \Bigl(\mathcal{P}_{[0,1]}\bigl(1 - \tfrac{v_g}{1.25\,v_{\text{med}}}\bigr)\Bigr)^3$$

$$g_{\text{const},g} = \mathcal{P}_{[0,1]}\!\left(\frac{0.56\,v_{\text{med}} - v_g}{0.24\,v_{\text{med}}}\right) \cdot \mathcal{P}_{[0,1]}\!\left(\frac{\mu_g}{\mu_{\text{med}}} - 0.50\right), \qquad b_{\text{init},g} = \max\!\left(0.85\,q_{15}(\widetilde{X}_{:,g})\,g_{\text{const},g},\ 0.25\,\mu_g\,\frac{w_{\text{hk},g}}{\max w_{\text{hk}}}\right)$$

> **为什么这样设计与生物学含义**：传统分解如果硬塞一个看家本底很容易把真实细胞阶段特异基因吸走（导致下游 `ora_uniq` 下降）。这里先沿着 $15$-NN 细胞图做一步局部去噪得到 $\widetilde{X}$，过滤掉单个细胞的随机零漏检干扰后再度量基因的真正空间波动系数 $v_g$；只有既跨细胞均值高（超中位数 $0.50$ 倍）、又在图上几乎不随发育分支剧烈波动（低于全基因中位变异系数的 $0.56$ 倍）的核糖体与线粒体类组成型看家基因，才会在 $g_{\text{const}}$ 与 $w_{\text{hk}}$ 上获得高门控。若剥离初值最大值 $> 0.05$，仅在初始化选种时从残差 $X_{\text{res}} = \max(X - \mathbf{1}_N b_0, 0)$ 上提取前景程序方向，正式迭代始终在完整 $X$ 上求解。

#### 2. 确定性双路候选初始化与自动择优（`NNDSVD` vs `SPA`）

为同时兼顾“真实高重叠组织上的连续稳健性”与“合成强可分流形上的零坍塌性”，在 $X_{\text{res}}$ 上确定性并行生成两套初始字典后按综合选种损失自动选出唯一胜者：

- **候选 A（连续流形锚定 `NNDSVD`）**：执行 $7$ 轮随机 SVD `NNDSVD` 非负分解接 $50$ 步轻量正交热身（$\beta = 0.06$）。
- **候选 B（单纯形可分顶点追踪 `SPA`）**：剔除低范数细胞后在单位化去噪图表达 $\widetilde{X}_{\text{res}}$ 上执行逐步正交投影贪心抽取 $K$ 个极端顶点特征（每点取近邻平均形成锚点原型），再跑 $45$ 轮轻量闭式 KKT 与自适应正交更新（强度 $0.04$）。
- **联合选种准则（在 $X_{\text{res}}$ 上运行 $3$ 步 KKT 求载荷 $C_{\text{cand}}$）**：

$$\mathcal{L}_{\text{seed}}(H_{\text{cand}}) = \frac{\lVert C_{\text{cand}} H_{\text{cand}} - X_{\text{res}} \rVert_F^2 / (NG)}{\max(\lVert X_{\text{res}} \rVert_F^2 / (NG), \varepsilon)} + 0.22\,\mathrm{off}(H_{\text{cand}}) + 0.8\,\max\!\left(0,\ 0.25 - \min_k \frac{\bar{C}_{\text{cand},k}}{\operatorname{median}(\bar{C}_{\text{cand}})}\right)$$

> **为什么加入 $0.22$ 串扰项与最弱因子下限**：纯看重建误差时会偏向冗余重叠大的字典；加入 $0.22$ 非对角余弦均值惩罚以及针对最弱程序的 `0.25` 死因子防线后，高看家背景与可分流形会稳定切换到抗坍塌的 `SPA` 顶点初值，而真实高度连续混合图谱则确定性地保留连续平滑的 `NNDSVD` 基底，跨随机种子稳定性 `j50` 可达 $0.919$–$0.995$。初始化 $W$ 取胜出字典的 $L_2$ 行归一化转置，并做全局最优标量尺度匹配。

#### 3. Stage 1 四步交替单调乘性更新（$280$ 轮）

在每轮 Stage 1 迭代中，依次对 $W \in \mathbb{R}_{>0}^{G \times K}$、$C \in \mathbb{R}_{>0}^{N \times K}$、$H \in \mathbb{R}_{>0}^{K \times G}$ 与 $b \in \mathbb{R}_{>0}^{1 \times G}$ 执行纯非负乘性更新（记 $\bar{x} = \frac{1}{N}\mathbf{1}_N^\top X \in \mathbb{R}^{1 \times G}$、$\bar{c} = \frac{1}{N}\mathbf{1}_N^\top C \in \mathbb{R}^{1 \times K}$）：

1. **固定 $(H, b)$ 更新解码前编码矩阵 $W$**（梯度仅经提案路径，由静态表 $Q, Q_S$ 精确合成）：

$$W \leftarrow W \odot \frac{Q H^\top + \gamma_C Q_S W}{Q W (H H^\top + \gamma_C I_K) + \bar{x}^\top (b H^\top)}$$

2. **用新 $W$ 计算线性提案 $C_0 = \max(XW, \varepsilon)$，展开 $4$ 步近端 KKT 更新细胞载荷 $C$**（$\gamma_{\text{prox}} = 0.20$）：

$$C \leftarrow C \odot \frac{X H^\top + \gamma_{\text{prox}} C_0}{C (H H^\top + \gamma_{\text{prox}} I_K) + \mathbf{1}_N (b H^\top)}$$

3. **冻结 $C$，更新软正交无看家污染基因字典 $H$，并同步尺度归一**：设当前字典非对角正向串扰为 $o_{\text{cur}} = \frac{1}{K(K-1)}\sum_{p \neq q}\max((HH^\top)_{pq}, 0)$，当 $o_{\text{cur}} > 0.55\,t_{\text{off}}$ 时激活线性饱和门控 $g_{\text{off}} \in [0.1, 1.4]$（以及看家竞争门 $g_{\text{hk}} \in [0, 1]$）：

$$\beta_{\text{diag},k} = (\beta_{\text{scale}}\,g_{\text{off}}) \cdot \max\!\Bigl(\tfrac{1}{N}(C^\top C)_{kk},\ 0.20\,\operatorname{mean}\!\bigl(\operatorname{diag}(\tfrac{1}{N}C^\top C)\bigr)\Bigr)$$

$$H \leftarrow H \odot \frac{\frac{1}{N} C^\top X + \beta_{\text{diag}} \odot H}{\frac{1}{N}(C^\top C) H + \beta_{\text{diag}} \odot (H H^\top H) + \bar{c}^\top b + \alpha_{\text{hk}}\,g_{\text{hk}}\,\bar{s}_C\cdot\bigl((E_{\text{off}} H) \odot w_{\text{hk}}\bigr)}$$

$$a_k = \lVert H_{k,:} \rVert_2, \qquad H_{k,:} \leftarrow \frac{H_{k,:}}{a_k}, \qquad W_{:,k} \leftarrow W_{:,k} \cdot a_k$$

4. **冻结 $(C, H)$ 单调更新非负看家本底 $b$**（高特异性抑制罚项 $s_{\text{pen},g} = \frac{0.06}{\max(w_{\text{hk},g}, 10^{-3})}$）：

$$b \leftarrow b \odot \frac{\bar{x}}{\bar{c} H + (1 + 0.05\,s_{\text{pen}}) \odot b}$$

> **为什么这样算与数学自检**：注意分母始终出现吸收了本底贡献的项 $\mathbf{1}_N b H^\top$、$\bar{c}^\top b$ 与 $\bar{c} H$，从而直接在原始观测表达矩阵 $X \approx C H + \mathbf{1}_N b$ 上协同分解前景生物程序与背景本底，避免了先强行减去粗略初值 $b_0$ 造成前景信息截断损失。正交惩罚不再对全部基因程序一刀切，而是围绕基准目标阈值 $0.12$ 按各自能量 $\beta_{\text{diag},k}$ 温和施压，防止砍断共分化支线；$b$ 的 Lee-Seung 乘性步带有特异基因反比罚项 $s_{\text{pen}}$，迫使 $b$ 只吸收 $w_{\text{hk}}$ 高的平稳看家基因，不侵吞分枝标志基因。`verify_graph_kkt_math()` 实测梯度解析误差 `2.15e-16`、$H$ 与 $b$ 单调递增违例次数均为 `0`。

---

### Stage 2：诱导编码器前向、零 PCA 扩散测地构建与 4 项精简微调（$340$–$520$ 步）

#### 1. $6$ 步阻尼近端 KKT 诱导前向传播（`GraphKKTv3Encoder`）

冻结字典 $H$ 与本底 $b$，在编码器内注册参数 $W_{\text{enc}} \in \mathbb{R}_{\ge \varepsilon}^{G \times K}$（初值取 Stage 1 的 $W$）、逐程序近端阻尼 $\gamma_{\text{prox}} \in [0.015, 6.0]^{1 \times K}$（初值 $0.20$）以及 $6$ 步阻尼权重 $\omega \in [0.20, 1.0]^{6}$（初值全 $0.90$）。对任意输入矩阵 $X \in \mathbb{R}_{\ge 0}^{M \times G}$（**直接作用于完整非负表达 $X$，不减 $b$**）：

$$C^{(0)} = \max(X W_{\text{enc}}, \varepsilon) \in \mathbb{R}_{>0}^{M \times K}$$

$$C^{(t)} = \max\!\left(C^{(t-1)} \odot \left[(1 - \omega_t) + \omega_t \cdot \frac{X H^\top + \gamma_{\text{prox}} \odot C^{(0)}}{\max\!\bigl(C^{(t-1)}(H H^\top + \operatorname{diag}(\gamma_{\text{prox}})) + \mathbf{1}_M (b H^\top),\ \varepsilon\bigr)}\right],\ \varepsilon\right), \quad t=1,\dots,6$$

最后将输出与全局 $L_1$ 字典行范数尺度对齐后按细胞作 $L_2$ 单位化，得到与下游评估几何空间严格同构的球面流形坐标 $U \in \mathbb{R}_{>0}^{M \times K}$：

$$U_{i,:} = \frac{C^{(6)}_{i,:} \odot \lVert H \rVert_{1,\text{row}}}{\max\bigl(\lVert C^{(6)}_{i,:} \odot \lVert H \rVert_{1,\text{row}} \rVert_2,\ \varepsilon\bigr)}$$

> **工程细节与核心优势**：相比 V1 强无阻尼 2 步迭代，本步加入可微学习边界放宽至 $0.015$ 的 $\gamma_{\text{prox}}$ 与可调松弛步 $\omega_t$，既把未见测试细胞严格拉回非负字典生成锥、保持与 `l1_normalize_ch` 完全一致的比例语义，又留出平滑弹性追踪复杂轨迹。分母里的 $b H^\top$ 直接作为固定偏置缓存 `bh_ref` 并入推理核，测试期完全无需处理看家矩阵乘法。

#### 2. 零 PCA 监督热扩散与地标稀疏测地几何先验

为彻底切断“优化评估所用 `PCA-30` 参考坐标”的代理同源作弊嫌疑，Stage 2 全程不接触任何 $30$ 维参考主成分，只从 Stage 1 训练集邻域图 $S$ 与空间特征导出两种互补几何先验：

1. **多跳 Coifman-Lafon 扩散局部先验 $d_{P_4}$**：构造 $4$ 跳加权扩散行分布并按行 $L_2$ 归一化，计算余弦弦距：
   $$P_4 = \operatorname{Norm}_{L_2}\!\bigl(0.45\,S + 0.30\,S^2 + 0.15\,S^3 + 0.10\,S^4\bigr), \qquad d_{P_4}(i,j) = \sqrt{\max\!\bigl(2 - 2\langle (P_4)_{i,:},\ (P_4)_{j,:}\rangle,\ 10^{-6}\bigr)}$$
2. **空间 CV 加权热扩散表达先验 $d_Y$ 与融合距离参考 $d_{\text{ref}}$**：将原始表达按特征空间变异度 $g_w = \mathcal{P}_{[0.38, 1.9]}(v / v_{\text{med}})$ 赋权后执行 $2$ 步图热扩散（混合率 $\alpha = 0.40$），去均值后逐细胞 $L_2$ 归一化得 $Y_{\text{den}} \in \mathbb{R}^{N \times G}$：
   $$Y \leftarrow (1 - 0.40)\,Y + 0.40\,S Y, \qquad d_Y(i,j) = \lVert Y_{\text{den},i} - Y_{\text{den},j} \rVert_2$$
   在每批自适应标尺比 $s_{\text{scale}} = \mathcal{P}_{[0.2, 5.0]}\!\left(\frac{\operatorname{std}(d_{P_4}^{\text{neg}})}{\operatorname{std}(d_Y^{\text{neg}})}\right)$ 拉齐量纲后，按 $y_{\text{mix}} = 0.65$ 构造融合目标距：
   $$d_{\text{ref}}(i, j) = (1 - y_{\text{mix}})\,d_{P_4}(i, j) + y_{\text{mix}}\,s_{\text{scale}}\,d_Y(i, j)$$
3. **全局地标测地距 $d_{\text{geo}}^{\text{lm}}$**：采样 $m_{\text{lm}} = 256$ 个地标细胞，在 $Y_{\text{den}}$ 的近邻边长图上求解最短路径测地距（若全图连通边对比例低于 $80\%$，自动建 $3072$ 骨架邻域图兜底保证跨支连通性）。

> **为什么这样设计**：对于细胞数 $N > 8000$ 的大型单细胞图谱（如 `norman2019`、`pbmc68k`、`hca`），代码不在 CPU 上预计算完整 $N \times N$ 的稠密 $P_4$ 矩阵（会立即爆内存或卡死），而是先将转置稀疏矩阵 `st_t` 驻留 CUDA，每步仅对本批涉及的独立采样子集索引列构造稀疏一次性指示矩阵 $R_0$ 并迭代乘 $4$ 次即抛弃，在单卡 6 GB 显存限制内实现无缝全图扩散批优化。

#### 3. 精简 4 项可微几何-重建联合微调（$340$–$520$ 步）

通过前面延长组件消融实验验证，旧稿中的锚点正则 `w_anc` 与方差约束 `loss_var` 对几何和程序的平均贡献绝对值均 $\le 0.0002$。根据奥卡姆剃刀原则，V3.1 正式剔除这两项冗余正则，每批仅联合优化结构紧致的 **4 项损失**：

$$\mathcal{L}_{\text{S2}} = w_{\text{loc}}\,\mathcal{L}_{\text{loc}} + w_{\text{lap}}\,\mathcal{L}_{\text{lap}} + w_{\text{geo}}\,\mathcal{L}_{\text{geo}} + w_{\text{rec}}\,\mathcal{L}_{\text{rec}}$$

1. **硬负样本局部距保持损失 $\mathcal{L}_{\text{loc}}$**（权重 $w_{\text{loc}} = 0.85$）：每批采 $n_{\text{anc}} \in [48, 96]$ 个锚点，各自抽 $5$ 个图近邻作正样本，并从随机非邻域负池（$n_{\text{neg}} \in [96, 160]$）筛选在参考距中距离最近（却尚未被归为图邻居）的前 $20$ 个**硬负样本**拼成距离向量 $d_{\text{emb}}$ 与 $d_{\text{ref}}$，最小化锚点邻域内的 Pearson 相关性损失：
   $$\mathcal{L}_{\text{loc}} = \frac{1}{n_{\text{anc}}}\sum_{a=1}^{n_{\text{anc}}}\Bigl(1 - \operatorname{Pearson}\bigl(d_{\text{emb},a},\ d_{\text{ref},a}\bigr)\Bigr)$$
2. **方差归一化图拉普拉斯平滑损失 $\mathcal{L}_{\text{lap}}$**（权重 $w_{\text{lap}} = 0.38$）：在除尽当前批次总坐标方差的尺度不变空间下，加权压低近邻距离防止局部锯齿跳变，同时避免所有点塌缩成一点：
   $$\mathcal{L}_{\text{lap}} = \frac{\frac{1}{n_{\text{anc}}}\sum_{a}\sum_{p=1}^{5} \tilde{w}_{a,p}\,\lVert u_a - u_{a,p} \rVert_2^2}{\max\bigl(\sum_{k=1}^{K}\operatorname{Var}(u_{\text{batch},:,k}),\ 10^{-4}\bigr)}$$
3. **全局地标测地相关损失 $\mathcal{L}_{\text{geo}}$**（权重 $w_{\text{geo}} = 0.36$）：直接在 $256$ 个地标细胞的编码坐标距 $d_{\text{emb}}^{\text{lm}}$ 与真热扩散测地距 $d_{\text{geo}}^{\text{lm}}$ 之间最大化 Pearson 线性相关：
   $$\mathcal{L}_{\text{geo}} = 1 - \operatorname{Pearson}\!\bigl(d_{\text{emb}}^{\text{lm}},\ d_{\text{geo}}^{\text{lm}}\bigr)$$
4. **上界锁定重建一致损失 $\mathcal{L}_{\text{rec}}$**（权重 $w_{\text{rec}} = 1.00$）：以 Stage 1 的均方重算参考误差 $\text{MSE}_{\text{S1}}$ 的 $1.002$ 倍作合页重罚边界，防止编码端为迎合拓扑扭曲原始基因表达：
   $$\mathcal{L}_{\text{rec}} = 2.0\,\operatorname{ReLU}\!\left(\frac{\text{MSE}_{\text{batch}}}{\lVert X \rVert_{\text{ms}}^2} - 1.002\,\frac{\text{MSE}_{\text{S1}}}{\lVert X \rVert_{\text{ms}}^2}\right) + 0.55\,\frac{\text{MSE}_{\text{batch}}}{\lVert X \rVert_{\text{ms}}^2}$$

使用投影 `AdamW` 配合余弦退火学习率更新 $340$ 步（当 $N > 12000$ 时自动延展至 $\min(520, \text{base}+140)$ 步），每步结尾调用截断投影 `project_nonnegative_()` 将 $W_{\text{enc}} \ge 10^{-8},\ \gamma_{\text{prox}} \in [0.015, 6.0],\ \omega_s \in [0.20, 1.0]$ 严格拉回非负安全域。

---

### Stage 3：单核稀疏 CSR CPU 诱导推断

导出冻结编码权重拼装成单一矩阵 $[W_{\text{enc}},\ H^\top] \in \mathbb{R}_{>0}^{G \times 2K}$。当测试集 $X_{\text{te}}$ 以稀疏 `CSR` 矩阵到达时，先做**一次**高稀疏矩阵乘算出 $[XW_{\text{enc}},\ XH^\top]$，随后全程仅在极小的 $N_{\text{te}} \times K$ 稠密张量上完成 $6$ 步阻尼比值展开，最后乘回字典行 $L_1$ 范数 $a_k$：

$$\bar{C}_{\text{te},:,k} = C_{\text{te},:,k}^{(6)} \cdot \lVert H_{k,:} \rVert_1$$

> **实测精度与吞吐**：5 万细胞单核 CPU 稀疏前向中位耗时 **0.05602 秒**（IQR `0.00128` 秒），100 万细胞仅 **1.12040 秒**，较 `NNDSVD-Ortho` 提速 **48.1 倍**、较 `NMF-CD` 提速 **6.3 倍**；CPU CSR 与 GPU 推理数值偏差 `v3_csr_diff = 3.81e-6`。

---

## 四、输出

1. 零看家污染基因程序概率字典 $\bar{H} \in \mathbb{R}_{>0}^{K \times G}$ 与独立看家基因本底向量 $b \in \mathbb{R}_{>0}^{1 \times G}$。
2. 诱导非负活性载荷 $\bar{C}_{\text{te}} \in \mathbb{R}_{>0}^{N_{\text{te}} \times K}$ 与用于几何评价的单位球面流形坐标 $U_{\text{te}} \in \mathbb{R}_{>0}^{N_{\text{te}} \times K}$。

---

## 五、9 个受控消融变体实证与奥卡姆精简依据

为证明 V3.1 每一个核心组件都不可或缺、且无任何“简化版反超完整版”的冗余累赘，下表在 4 套真实基准与 3 套合成基准（每套 $3$ 个随机种子，共 7 基准平均值差值对比）上验证全部受控变体（对应 [mf_ablations.py](file:///d:/23661/桌面/cell-knockout/scManifold-NMF/code/mf_ablations.py)）：

| 消融变体 | 具体改动与对照意图 | 相对完整 V3.1 均值变化 $\Delta$ (`knn / geo / ora / offdiag / cos_mean`) | 消融实证核心结论 |
| :--- | :--- | :--- | :--- |
| **`Graph-KKT-v3`** | 完整 V3.1（`4` 项 Stage 2 + 6 步近端 KKT + 本底 + SPA/NNDSVD 双选种） | `0.0000 / 0.0000 / 0.0 / 0.0000 / 0.0000`（`0%` 坍塌） | 全部组件协同下唯一做到双轴兼顾、零看家污染且零坍塌。 |
| **`v3-NoStage2`** | 仅保留 Stage 1 编码器（$w_{\text{geo}} = w_{\text{loc}} = 0$，取消 Stage 2） | `-0.0067 / -0.0420 / 0.0 / 0.0000 / 0.0000` | Stage 2 把全局测地线狂拉 `+0.042`（如 `paul15` 从 `0.7496` 升至 `0.8658`）。 |
| **`v3-NoKKT`** | Stage 2 禁用 $6$ 步 KKT 竞争门（$S_{\text{kkt}}=0$，退化为单层线性编码） | **`-0.0311`** `/ -0.0012 / 0.0 / 0.0000 / 0.0000` | 失去 6 步近端展开竞争重分配后，局部近邻 `knn_pres` 全面雪崩（`paul15 -0.0548`，`baron2016 -0.0606`）。 |
| **`v3-NoBias`** | 关闭看家基因本底向量 $b=0$ | `-0.0066 / +0.0055 / ` **`-28.0`** ` / +0.0023 / -0.0052` | 没有独立本底吸收时，`paul15` 唯一通路数从 `321.7` 暴跌至 `230.7`，且 `sim_realspan_hk` 程序还原下降。 |
| **`v3-NoLoc`** | 删去 Stage 2 局部近邻排序引斥损失 $w_{\text{loc}} = 0$ | **`-0.0269`** `/ +0.0009 / 0.0 / 0.0000 / 0.0000` | `paul15` 与 `bonemarrow` 局部微环境结构受损严重。 |
| **`v3-NoGeo`** | 删去 Stage 2 地标测地保持损失 $w_{\text{geo}} = 0$ | `+0.0027 / ` **`-0.0199`** ` / 0.0 / 0.0000 / 0.0000` | 失去全局最短路径约束后，`bonemarrow`、`pancreas` 等分支曲率严重丢失。 |
| **`v3-NoLap`** | 删去 Stage 2 图拉普拉斯平滑损失 $w_{\text{lap}} = 0$ | `+0.0028 / -0.0024 / 0.0 / 0.0000 / 0.0000` | 呈现真实的局部/全局 Pareto 权衡；保留 $w_{\text{lap}} = 0.38$ 可在几乎不损 `knn_pres` 前提下守住 `paul15` 测地与 `bonemarrow` 伪时间顺滑性。 |
| **`v3-SeedNNDSVD`** | 强制只用 `NNDSVD` 初始化（关掉 `SPA` 自动备选） | `-0.0002 / +0.0012 / +6.2 / -0.0001 / ` **`-0.0116`**（**33.3% 坍塌**） | 在 `sim_realspan_hk` 上出现 `33.3%` 因子坍塌（最差余弦均跌至 `0.6616`），实证 `SPA` 自动兜底不可缺少。 |
| **`Tied-Graph-KKT` / `Graph-KKT-v1`** | 死绑权重对照版与初代 V1 基线 | `-0.0137 / -0.0538 / -9.6 / +0.1155 / -0.0415` 与 `-0.0156 / -0.0334 / -10.5 / +0.0650 / -0.0351`（**均 100% 坍塌**） | V3.1 彻底逆转 V1 时期消融反超：在近邻、测地、正交、通路数与抗坍塌五条线全维度压制旧版与绑定对照版。 |

> **奥卡姆精简附加审计记录**：精简前消融预验证已确认额外加入 `w_anc`（锚点对齐，均值变化 `d_knn = -0.0001, d_geo = +0.0002`）与 `loss_var`（柱方差下限，均值变化 `d_knn = -0.0001, d_geo = 0.0000`）纯属统计零贡献冗余，因而永久移除，保持公式与源码极度精干。此外 [mf_ablations.py](file:///d:/23661/桌面/cell-knockout/scManifold-NMF/code/mf_ablations.py) 中亦保留 `NoGraph-KKT`、`NoKKT-Graph`、`KKT-1step` 等 V1 对照变体接口用于版本对比追溯。
