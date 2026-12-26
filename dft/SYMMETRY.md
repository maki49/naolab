# LCAO 基态的对称性

在完整 KPT 上指定 `symmetry 1`，或调用 `run_scf(case, symmetry=1)`。空间群模式需要 spglib。`symmetry 0` 只检查时间反演，`-1` 关闭约化（缺省）。例如

```bash
.venv/bin/python -m dft dft/examples/si --symmetry 1
.venv/bin/python -m unittest dft.test.test_symmetry
```

[Symmetry](src/symmetry.py) 保留置换整个加权 $k$ 网格且精确置换 FFT 网格的操作。偏移、非等权重、各向异性的网格或不相容的分数平移可能降低有效对称性。使用列向量约定，$W$ 为分数坐标旋转，$Q=A^T W A^{-T}$，晶格矩阵 $A$ 每行一个基矢。$a=1$ 表示反幺正操作。

$$
W\tau_i+t=\tau_{p_i}+n_i,\qquad
k'=(-1)^a W^{-T} k \pmod{\mathbb Z^3}.
$$

[SCF](src/scf.py) 只在代表点构造单粒子矩阵和对角化。用星内权重和算占据、带能和代表点加权密度。普通 AO 路径每次迭代用全部操作投影[密度](src/density.py)，包括原子分数平移。MPI 用 `Alltoallv` 在各自的实空间分片间交换格点。最后以极矢量规则平均原子力。

[原子旋转矩阵](../symbasis/group.py) $O_i(Q)$ 是各径向通道的实球谐旋转矩阵按轨道顺序排列的直和。在胞相位约定下，跨胞相位取目标波矢

$$
U_{p_i,i}(g,k')=e^{-2\pi i k'\cdot n_i}O_i(Q),\quad
C(k')=U C(k)^{*a},\quad P(k')=U P(k)^{*a} U^\dagger.
$$

$*a$ 表示只在 $a=1$ 时取复共轭。[EXX](src/exchange.py) 先对代表点未乘权重的 $P$ 做小群平均，每个其余点用一个陪集代表恢复，再按原始全网格傅里叶变换。波函数用单个操作恢复，保留代表点本征矢的规范。简并子空间可与全网格独立求解相差幺正旋转，验证时比较 $C f C^\dagger$。

返回值的波矢、权重、轨道、占据、能量和可选的 XC 对角元沿用输入顺序。`irreducible_indices` 给出代表点在全网格的下标，`k_to_irreducible` 把每个原始点映射到代表点列表中的位置，`irreducible_weights` 为各星的总权重。索引从零开始。

## 磁群与 SOC

空间群模式用 STRU 的初始磁矩选择保持磁结构的操作。SCF 保持这些约束，研究自发降对称时请调整初始磁矩或关闭对称性。

- 共线自旋使用标量磁矩。每个自旋通道的实空间哈密顿量均可取实，允许各自做 $k\to-k$ 和复共轭。把初始磁矩全部反号的空间操作还需交换上下自旋，包括占据和 EXX 矩阵。非零 `nupdown` 排除这种交换。
- 旋量使用轴矢量磁矩。令 $A_g=\det(Q)Q$，实空间磁化密度按 $(-1)^a A_g$ 旋转。只保留 $m_z$ 时要求旋转保持 $z$ 轴所在直线。无 SOC 的非共线体系也使用这组相容操作，未穷举独立自旋旋转。
- 旋量轨道的 $U$ 左侧自旋空间因子为 $S(A_g)(i\sigma_y)^a$。对四元数 $(x,y,z,w)$，$S=wI-i(x\sigma_x+y\sigma_y+z\sigma_z)$。反幺正操作对整个轨道共轭。这个表示也用于投影自旋密度矩阵，之后才拆出 Pauli 分量做交换收缩。
- 纯时间反演在磁性旋量中一般不成立。`symmetry 0` 在有初始磁矩的旋量计算中保留完整网格。反幺正操作与空间操作的组合由 `symmetry 1` 检查。

[回归测试](test/test_symmetry.py)包括半胞平移互换自旋的反铁磁链、固定磁矩的共线 H₃、沿 $y$ 轴磁化的旋量 H₃ 和全相对论 Si。HSE 格点势按 ABACUS 的 `cal_sgn_vxc` 在密度或梯度太小时屏蔽梯度项，避免驻点处的舍入误差被放大。

## 实空间交换约化

使用本分支重新编译的 [pylri](../pybind11/README.md)。在 HF、PBE0 或 HSE 的 `INPUT` 中加上以下两行，或在 Python 中传入相应关键字。实空间约化默认关闭，可以单独检查 $k$ 点约化。

```text
symmetry 1
exx_symmetry_realspace 1
```

```python
from dft import run_scf

state = run_scf(case, symmetry=1, exx_symmetry_realspace=True, exx_backend="gdla")
print(state["irreducible_exchange_blocks"], state["exchange_blocks"])
```

[ExchangeStars](src/exchange_stars.py) 对**有向**原子对和晶胞平移取轨道。令 $B$ 为各方向原生 Born–von Kármán 周期组成的对角矩阵。只有 $B^{-1}WB$ 为整数矩阵的操作能置换这套剩余类。对半步偏移的轴，$B$ 取实际采样数的两倍，密度矩阵的反周期符号已含在傅里叶变换里。

$$
P_{ij}(R)=\sum_k w_k e^{-2\pi i k\cdot R}P_{ij}(k),\qquad
(i,j,R)\mapsto(p_i,p_j,R'),\quad R'=WR+n_j-n_i\pmod{B\mathbb Z^3}.
$$

对每个轨道仅把一个代表交给原生后端做输出筛选。输入仍包含所有必要的 $C,V,P(R)$。原生收缩得到的 $K$ 先恢复为复矩阵，再联合变换自旋分量

$$
K^{u}_{p_i p_j}(R')=\sum_v M_{uv}(g)\,O_i(Q)
     [K^v_{ij}(R)]^{*a} O_j(Q)^T.
$$

标量 $M=1$，共线时 $M$ 选择保持或交换通道，旋量时 $M=\operatorname{diag}(1,(-1)^a A_g)$ 作用在电荷和三个 Pauli 分量上。MPI 只把代表块发给需要它的第一原子行所属进程。每个进程恢复本地行，再按 $e^{2\pi i k\cdot R}$ 折回代表 $k$ 点。这个映射用于采样网格上的 $K(k)$，不提供速度对易子所需的最近镜像力臂。

- [LibRI](../pybind11/libri/exchange.cpp) 在 `cal_Hs` 期间用 `set_symmetry`，调用结束恢复原过滤条件。
- [LibGDLA](../pybind11/libgdla/gdla.cpp) 用同一个 `PeriodicEXX` 完成全量和约化交换。两者均调用 `apply(P, 0.)`，通过 `PeriodicCWCG` 收缩 $C_a V_{a_0 b_0} C_b P_{a_i b_j}$，$i,j\in\{1,2\}$。约化时由 `set_symmetry` 指定输出块。交换负号、单位和自旋因子保持一致。
- 约化只作用于交换矩阵。固定密度矩阵下的交换力和应力复用同一份 $C,V$，计算完整收缩。当前 SCF 仍在每个进程恢复全网格 $P(k)$，输出也会汇集所有能带和轨道。这里节省的是对角化与交换收缩工作量。

### 验证与计时

[LibGDLA PR #40](https://github.com/userchba/LibGDLA/pull/40) 对应的新绑定在 2 个 CPU 进程上复核了 Si SZ 的 $3^3$ 网格。计算 108 个块中的 10 个并恢复后，$K(R)$、$K(k)$ 和交换能相对完整 LibRI 参考的最大绝对差均小于 $1.4\times10^{-15}$ Ry。以下计时和单卡数据保留自重构前的版本。

[回归测试](test/test_symmetry.py)用全网格 SCF 检验实空间约化，另用任意对称投影后的旋量矩阵逐块检验恢复。偏移 $2^3$ 的 Si 中，$k$ 点从 8 个减到 2 个，原生周期为 $4^3$，256 个有向块只收缩 40 个。在 Fisherd，CPU 全网格 LibRI 和单卡两种约化后端的 SZ 基组 HSE 自洽均用 9 步。相对 CPU 参考，总能绝对差小于 $1.1\times10^{-12}$ Ry，最大力分量差小于 $9\times10^{-14}$ Ry/Bohr。

[计时脚本](test/benchmark_exchange.py)固定同一份收敛的 Si PBE 单自旋密度，使用 HSE 的 $C,V$，将两项几何筛选阈值设为零。表内是从本地 $P(R)$ 到代表点 $K(k)$ 的墙钟时间中位数，单位 ms。包括绑定转换、原生收缩、块通信、按需恢复、折叠和 MPI 归并。制备密度、拟合、初始化、$P(k)$ 变换和求力都在计时之外。每个配置预热两次，轮换顺序运行 11 次，MPI 每步取最慢进程。最后一列为约化后 LibRI 时间除以 LibGDLA 时间。

| 设备和 MPI × OMP | 基组 | Γ 中心网格 | LibRI 全块 | LibRI 约化 | LibGDLA 全块 | LibGDLA 约化 | 约化后加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU 1 × 1 | SZ | $3^3$ | 38.87 | 9.81 | 23.46 | 9.26 | 1.06 |
| CPU 1 × 1 | SZ | $4^3$ | 105.04 | 24.41 | 51.91 | 18.90 | 1.29 |
| CPU 2 × 2 | SZ | $3^3$ | 29.48 | 7.50 | 34.29 | 12.25 | 0.61 |
| CPU 2 × 2 | SZ | $4^3$ | 74.16 | 15.66 | 78.07 | 27.26 | 0.57 |
| CPU 1 × 1 | DZP | $3^3$ | 2670.20 | 433.94 | 766.90 | 250.37 | 1.73 |
| CPU 2 × 2 | DZP | $3^3$ | 818.48 | 146.07 | 447.13 | 110.69 | 1.32 |
| RTX 3090 1 × 4 | SZ | $3^3$ | 13.81 | 12.63 | 18.24 | 8.36 | 1.51 |
| RTX 3090 1 × 4 | SZ | $4^3$ | 25.58 | 23.76 | 37.42 | 17.14 | 1.39 |
| RTX 3090 1 × 4 | DZP | $3^3$ | 245.74 | 97.81 | 196.76 | 59.39 | 1.65 |
| RTX 3090 1 × 4 | DZP | $4^3$ | 494.17 | 185.60 | 417.14 | 118.10 | 1.57 |

本地 CPU 为 Core Ultra 9 285H，使用 OpenBLAS。单卡为 Fisherd 的 RTX 3090，使用 CUDA 12.4 和 MKL。BLAS 均为单线程。$3^3$ 和 $4^3$ 分别保留 10/108 和 18/256 个实空间块。所有计时配置中 $K(R)$、$K(k)$ 和交换能相对完整 LibRI 参考的最大差均小于 $4\times10^{-13}$ Ry。SZ 小体系双进程下 LibRI 更快。DZP 的单卡 $4^3$ 约化中，LibGDLA 原生调用占 109.15 ms，恢复占 4.29 ms。更换体系或并行布局需要重新计时。

```bash
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0
OMP_NUM_THREADS=1 .venv/bin/python -m dft.test.benchmark_exchange --size 3 --basis dzp --repeats 11
OMP_NUM_THREADS=2 mpiexec -n 2 .venv/bin/python -m dft.test.benchmark_exchange --size 3 --basis dzp --repeats 11
OMP_NUM_THREADS=4 .venv/bin/python -m dft.test.benchmark_exchange --size 4 --basis dzp --device cuda --repeats 11
```

## 在代表点内部对角化

`run_scf(case, symmetry_basis=True)` 或 `python -m dft CASE --symmetry-basis` 在标量闭壳层的各代表点上进一步按幺正小群分块。此选项启用空间群对称性，需要 stateid 的小表示依赖。保留普通 AO 路径作为默认。显式指定 `symmetry=0` 或 `-1` 时不能同时要求分块。磁性和 SOC 仍用原路径。

每个原子轨道块按胞相位和实球谐旋转变换。对每个小表示求独立交织映射，再在各自重数空间用 $S$ 的 Cholesky 分解正交化，所有伙伴共用同一变换。每轮 SCF 只解一个伙伴的本征问题，恢复全部伙伴后按能量合并，再截断到所需带数。占据、额外验隙带、混合、力与原有输出顺序共享普通 SCF 实现。输出的 `max_symmetry_block` 为最大重数块维数。简并空间内的轨道规范可以改变，比较密度矩阵或整个子空间。

## 固定几何下复用格点与交换积分

格点和交换可以独立选择。任一项选用非 `ao` 值时自动启用上述单粒子分块。两项都用 `ao` 时，可单独加 `--symmetry-basis` 检验对角化。下面的输入使用完整等权的 Γ 中心网格。

```bash
python -m dft dfpt/examples/h2-ddh --output scf.npz \
    --symmetry-grid auto --symmetry-exchange auto --symmetry-memory-mib 1024
```

| `run_scf` 参数 | 可选值与行为 |
|---|---|
| `symmetry_grid` | 默认 `"ao"`。使用 `"table"` 缓存代表格点上的密度表，使用 `"orbitals"` 只保存轨道采样。`"auto"` 依次尝试密度表、轨道采样和 AO |
| `symmetry_exchange` | 默认 `"ao"`。使用 `"matrix"` 预先构造不变密度空间的交换矩阵，或用 [`"ri"` 或 `"ri-aux"`](../symbasis/README.md) 保留 RI 因子、逐轮收缩。三种方式均需要有精确交换且网格为 Γ 中心等权直积。`"auto"` 在偏移网格或预算不足时沿用 AO 交换 |
| `symmetry_memory_mib` | 每进程的积分缓存预算，默认 1024 MiB。显式格点请求优先于自动交换。先准备交换，再用剩余空间准备格点。只有 `matrix` 在建表前释放 RI 半变换。显式指定的缓存超出预算会报错 |

启用缓存选项时，结果中的 `symmetry_grid` 与 `symmetry_exchange` 给出实际选择。有缓存时还会输出 `invariant_density_size`。内存预算涵盖交换矩阵和 RI 半变换，以及轨道采样与密度表。轨道基、稀疏映射、原生积分、FFT、求解器和临时收缩数组另占空间。自动选择只考虑支持范围和内存。小体系、低对称性体系或迭代次数很少时，建表开销可能超过节省的时间。

### 两条路径如何共用 SCF

单粒子分块给出每个幺正星代表 $r$ 上的 $Z_{r\sigma\beta}$，满足 $Z^\dagger S Z=I$。$\sigma$ 标记小表示，$\beta$ 遍历它的 $d_\sigma$ 个伙伴，每个伙伴包含 $m_{r\sigma}$ 个独立列。即使只求部分能带，缓存也用完整的固定 $Z$。令 $P_r=C_r f_r C_r^\dagger$ 含两自旋占据，尚未乘星权重 $\omega_r$。每轮只需打包一次

$$
p_{r\sigma}=\sqrt{\frac{\omega_r}{d_\sigma}}
\sum_{\beta} (S_r Z_{r\sigma\beta})^\dagger P_r (S_r Z_{r\sigma\beta}),
\qquad M=\sum_{r\sigma}m_{r\sigma}^2 .
$$

[不变密度映射](../symbasis/invariant.py)把 $p$ 中每个重数块复制给各伙伴，按 $\sqrt{w_k/(\omega_r d_\sigma)}$ 缩放，并将行列 $(a,i)$ 放到带对 $(i,a)$。因此可直接复用[有限 Q 响应](../lr-mbpt/FINITE_Q_TDA.md)的格点与 RI 收缩。格点表 $T$ 在代表点上作用，$E$ 把场恢复到原 FFT 网格。格点势的伴随回投包含体积元 $\Delta V$。交换矩阵 $K$ 已含负号、混合系数、闭壳层因子及 Hartree 到 Ry 的换算。

$$
\begin{aligned}
  p &\xrightarrow{T} \rho_{\rm rep} \xrightarrow{E} \rho
     \xrightarrow{\rm KS} v_{\rm loc}
     \xrightarrow{\Delta V\, T^\dagger E^\dagger} y_{\rm loc},\\
  p &\xrightarrow{K} y_{\rm x}.
\end{aligned}
$$

时间反演若联系两个幺正星，在打包密度、还原势时分别处理复共轭和权重。对同一幺正星内的反幺正约束作平均。两个积分分支各自把结果还原为代表点 AO 势。整个 SCF 共用原有的占据、能量、Pulay 混合、残差和结果输出。

### 收敛后的解析力

`run_scf(case, forces=True, symmetry_grid="orbitals", symmetry_exchange="ri")` 让两项[显式导数](../symbasis/derivatives.py)共用收敛密度 $p$ 的带符号分解。各项也可独立启用。

| 实际选择 | 收敛后怎样求力 |
|---|---|
| 格点 `table` 或 `orbitals` | 把局域势按格点轨道求和，在代表点收缩移动 AO 的梯度。`orbitals` 复用轨道值，`table` 逐片重建。两者都不缓存整网格梯度 |
| 交换 `ri` 或 `ri-aux` | 用同一次拟合得到 $C,V$ 与相对中心梯度，按占据列分条求交换力。各进程保留本地导数行，按最大分片计入缓存预算 |
| 交换 `matrix` | 收敛后重新拟合带导数的 RI 积分，调用原生 AO 交换力 |
| 任一项 `ao` | 沿用该项的原生收缩。`exx_backend` 和 `exx_symmetry_realspace` 只控制原生 AO 交换路径 |

双中心、重叠、离子和芯密度项沿用原实现。最后对总力同时作原子置换和笛卡尔旋转平均。只在标量、固定晶格的基态总能量求导中使用这些约化。

[串行与 MPI 对照](test/test_symbasis.py)覆盖随机厄米矩阵、时间反演、势与密度的伴随关系、Γ 点与偏移网格、部分能带、内存回退、完整 SCF、解析力和输出势。

```bash
python -m unittest dft.test.test_symbasis
mpirun -n 2 python -m unittest dft.test.test_symbasis lr.test.test_symmetry
```
