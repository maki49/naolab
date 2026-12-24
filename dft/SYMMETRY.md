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

[SCF](src/scf.py) 只在代表点构造单粒子矩阵和对角化。用星内权重和算占据、带能和代表点加权密度。每次迭代用全部操作投影[密度](src/density.py)，包括原子分数平移。MPI 用 `Alltoallv` 在各自的实空间分片间交换格点。最后以极矢量规则平均原子力。

[实球谐旋转](../ao/harmonics.py) $O_i(Q)$ 包含所有径向通道。在胞相位约定下，跨胞相位取目标波矢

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
- [LibGDLA](../pybind11/libgdla/gdla.cpp) 的完整收缩用 `PeriodicEXX`。当前版本 5b2187a 通过 `PeriodicGW` 开放输出筛选。两者的底层 `PeriodicLoop3` 都收缩 $C_a V_{a_0 b_0} C_b P_{a_i b_j}$，$i,j\in\{1,2\}$。筛选路径设置 $W=V$、$G=P$，无需频率积分。交换负号、单位和自旋因子由两条路径共用。
- 约化只作用于交换矩阵。固定密度矩阵下的交换力及绑定中的交换应力仍做完整收缩。LibGDLA 在装入几何导数时才初始化独立的 `PeriodicEXX` 导数计算，保留了指向原始 $C,V$ 存储的引用。当前 SCF 仍在每个进程恢复全网格 $P(k)$，输出也会汇集所有能带和轨道。这里节省的是对角化与交换收缩工作量。

### 验证与计时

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
