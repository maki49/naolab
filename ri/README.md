# 周期 RI 积分与交换收缩

[安装积分库](../ao/README.md#安装)时启用 `ModuleRI`。普通 AO 和[对称适应基](../symbasis/README.md)共用本模块。占据、自旋权重、杂化比例、对称轨道与最终的 MPI 归约由调用方处理。

## 从几何到带对顶角

1. [网格检查](../periodic/mesh.py)确定 Born–von Kármán 周期。[`ri_options`](options.py)从基态输入恢复库仑核、截断和拟合参数。
2. [积分与折叠](integrals.py)逐原子行生成 $C,V$ 和可选的位移导数。先合并等价平移，再按阈值筛选。实空间交换使用 `density_blocks` 把未加权的 $P(k)$ 变到 $P(0,R)$。
3. [`PairProducts`](products.py)保留三中心顶角的半变换和按动量转移索引的库仑矩阵。它可从折叠后的积分块构造，也可由 `fit` 完成拟合。调用方可选 AO、KS 或对称适应的轨道系数。

使用本仓库固定版本的 `pyabacus-int` 时，多进程 DFT、有限 $Q$ LR、分布式 $\Gamma$ 点 LR 和 GW-BSE 的内存拟合会在同一通信器的每个节点上共享一份 RI 径向表及其导数。请让 mpi4py、pyabacus 和 pylri 使用同一 MPI 实现。更新子模块后需重新安装扩展，旧版仍使用进程私有表。

[`fit_periodic`](integrals.py) 的所有进程按相同顺序建表和释放，包括没有分到原子行的进程。$C,V$ 和导数块仍按原子行分配，离开拟合上下文后继续有效。单进程、仅根进程拟合和独立执行的 DFPT 使用私有表。可运行 `mpiexec -n 4 .venv/bin/python -m unittest ri.test.test_ri` 检验子通信器、空分区和共享表释放。

## 低秩 RI 交换

[共用收缩](low_rank.py)接受[周期 RI 半变换](products.py)和各 $k$ 点未加权的密度因子 $P_k=L_k\Sigma_k R_k^\dagger$。厄米密度取 $R_k=L_k$，用特征值符号保留负权重。有向跃迁密度可直接传入两组列，或用薄 SVD 取得。默认仅去掉数值零空间，判据是最大绝对特征值或奇异值乘以矩阵较大维度和双精度机器精度。物理上的 RI 筛选阈值仍作用在折叠后的积分块上。

| 入口 | 用途与约定 |
|---|---|
| `RIBlocks.force(P)` | 一次性求力。先分解密度，只为所需列生成半变换。 |
| `RIBlocks.products()` | 固定几何下反复作用。用 AO 单位变换缓存半变换和 $V(q)$。传入轨道系数时使用指定框架。 |
| `exchange_matrix(products, factors)` | 返回含负号的单位交换比例算符 $K[P]$，单位为 Ry。可指定 $k\mapsto k+Q$ 及两个带窗，或用 `tangent` 计算固定厄米密度下的方向导数。 |
| `exchange_force(products, left, right)` | 返回 $-\partial_u\sum_k\operatorname{Re}\operatorname{Tr}(A_k^\dagger K[B]_k)/N_k$，单位为 Ry/Bohr。省略右侧时取 $B=A$。 |

矩阵作用让密度因子先进入三中心顶点，只保留一个自由输出轨道指标和一条秩指标。计算力时两个轨道指标都先收缩到因子上，同一原子对的不同周期像复用这次乘法。两者均按列分条，无需四指标交换核或其导数。自旋、杂化比例和能量中的 $1/2$ 由调用方处理。矩阵按动量对分工，力按首原子持有的梯度分工，调用方负责最后一次归约。

各工作流的 `low_rank_exchange` 默认值为 `"off"`，保持原有路径。`"force"` 选用低秩力，`"all"` 还选用低秩矩阵作用。只算矩阵的命令只提供 `off` 与 `all`。新收缩使用 CPU。每个进程保留完整的半变换和按动量转移存储的库仑矩阵，后者的规模为 $O(N_q N_{\rm aux}^2)$。普通 AO 路径没有总内存上限。占据秩小、反复使用同一几何时值得比较。密度接近满秩、原子对很稀疏或相容超胞很大时，应同时测试原生实空间收缩的时间和峰值内存。

[DFT](../dft/README.md#hf-和杂化泛函) · [DFPT](../dfpt/README.md#闭壳层-pbe0-和固定比例-ddh) · [Γ 点激发态力](../lr-mbpt/HSE_FORCE.md#运行) · [有限动量 TDA](../lr-mbpt/FINITE_Q_TDA.md#固定比例的介电依赖杂化泛函) · [有向密度与差分检验](test/test_low_rank.py)
