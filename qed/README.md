# 激子极化激元

`qed` 连接 [LR-TDA](../lr-mbpt/FINITE_Q_TDA.md) 的标量闭壳层单重态与腔模。两条路线都用 Hartree 原子单位。`TDARoots.energies_ry`、`FiniteQTDA.gaps` 和 `apply` 保留仓库的 Ry 约定，在模块内部转成 Ha。

| 入口 | 计算内容 |
|---|---|
| [`optical_pairs`、`plane_wave_kinetic`](src/vertices.py) | 同 $k$ 吸收偶极和电流，跨 $k$ 发射算符的动能项 |
| [`exciton_m`、`finite_m`、`density_m`](src/excitons.py) | 调用 [LR 的裸激子投影](../lr-mbpt/src/excitons.py)，把发射动量 $q$ 转为传递动量 $-q$，处理偏振及 $A^2$ 的基态密度背景 |
| [`polariton_h`、`plane_wave_h`](src/fock.py) | 含反旋转项和局域 $A^2$ 项的稠密直积基哈密顿量 |
| [`casida_action`、`dense_casida`](src/casida.py) | 联合电子与光子响应的矩阵向量乘和稠密求解 |

## 单个长波线偏振模

按 [Latini 等式 (1)–(4)](https://doi.org/10.1021/acs.nanolett.9b00183) 先求裸激子。以下函数接受 `PeriodicOrbitals(case)` 或 `PeriodicOrbitals.from_scf(state)`，可复用一次求出的裸根和 $M$ 扫描 `omega`、`a0` 与 `nph`。

```python
import numpy as np
from lr.finite_q import FiniteQTDA
from qed import exciton_m, polariton_h

def spectrum(g, omega, a0, *, ncells, nexc, nph):
    roots = FiniteQTDA(g, [0, 0, 0]).solve(nexc)
    M = exciton_m(roots, [1, 0, 0], ncells=ncells)
    H = polariton_h(roots.energies_ry, M, omega, a0, 2*ncells*g.no,
                    nexc=nexc, nph=nph)
    energy, y = np.linalg.eigh(H)
    C = y.reshape(nph+1, nexc+1, -1).transpose(1, 0, 2)
    return energy-energy[0], C
```

- `nexc` 为保留的裸激子根数。第 0 行是电子基态，每个激子只含一对电子和空穴。`nph` 为允许的最大光子数。矩阵按光子数分块，维数为 $(N_{\rm exc}+1)(N_{\rm ph}+1)$。`C[n, gamma, I]` 是联合态 $I$ 在 $|U_n;\gamma\rangle$ 上的系数。
- `ncells` 为量子化面积中的物理原胞数，独立于积分网格密度。基态与激子之间的矩阵元含 $\sqrt{N_{\rm cells}}$，激子间的散射没有这个因子。`a0` 是同一量子化体积中的实单光子矢势幅度。`ne` 是该模型的总电子数，含跃迁窗口外的占据带。
- $M$ 乘光子产生算符，$M^\dagger$ 乘湮灭算符，均未乘 `a0`。投影扣除基态电流，适用于无平衡电流的体系。`exciton_m` 默认调用 [`ks_velocity`](../lr-mbpt/src/velocity.py)，可传入 `velocity=...` 复用同一轨道基的速度。内存 SCF 的位置积分默认取 `lcao_ecut=ecutrho/4`、`lcao_dk=lcao_dr=0.01`，特殊网格可在 `g.input` 中指定。

## 多模与有限动量

`plane_wave_h` 接收同一份轨道、相同能带窗口下各动量的裸根，每个动量出现一次。物质基先排唯一的基态，再依次排各组根。`q` 和 `total_q` 都是倒格分数坐标，`pol` 是湮灭项的单位偏振，允许复数。`nph` 限制所有模的**总**光子数。可按 $\mathbf P=[\mathbf Q+\sum_\alpha\gamma_\alpha\mathbf q_\alpha]$ 选择子空间。返回的 `basis[row]` 是 `(物质下标, 各模光子数元组)`。

```python
from qed import PlaneWaveMode, plane_wave_h, plane_wave_kinetic

def momentum_block(g, roots, q, omega, a0, *, ncells, nph, total_q):
    pol = [0, 1, 0]  # 示例取 q 沿 x
    p = plane_wave_kinetic(g, q, pol)
    mode = PlaneWaveMode(omega, a0, q, pol, vertex=p)
    return plane_wave_h(roots, [mode], ncells=ncells, nph=nph, total_q=total_q)
```

`vertex[k,i,j]` 为从 $|j,k\rangle$ 到 $|i,[k-q]\rangle$ 的发射矩阵元，含偏振的复共轭和空间相位，场幅在组装时乘一次。此时初态激子动量 $Q$ 变成 $[Q-q]$。同一组块也包含基态和激子的相互转换。可参照 [Troisi 等的有限动量耦合](https://www.nature.com/articles/s41467-025-67570-2) 选择可达激子态，同时检查电子网格、裸根和光子数截断的收敛。

[密度和动量矩阵元](src/vertices.py)先在 [AO 层](../ao/README.md#有限动量的原胞积分)投影完整光场，再用 $C([k-q])^\dagger V_{[k-q],k}C(k)$ 变换到能带表象，并对各 MPI 分片求和。发射对应的动量转移为 $-q$。胞内场 $e^{-2\pi i q\cdot r}$ 使用未折叠的 $q$，因而 $q$ 与 $q+G$ 可有不同的矩阵元。

平面波默认在原胞格点上积分。给 `density_vertex`、`plane_wave_kinetic` 或 `density_m` 传入非负整数 `rayleigh_lmax` 可改用双中心 Rayleigh 展开。要同时用于一次和二次项，在构造 `mode.vertex` 时给 `plane_wave_kinetic` 传入该参数，并给 `plane_wave_h` 也传入该参数。后者只控制 $A^2$ 项的密度。请按包括 $q_\alpha+q_\beta$ 在内的最大完整波矢检查角动量截断收敛。

**适用范围**　均匀模可省略 `vertex`。有限动量必须显式提供矩阵元。上例 `plane_wave_kinetic` 只算动能贡献，使用非局域赝势或交换时还需提供相应的电流修正。内置二次项采用局域最小耦合，投影 $q_\alpha-q_\beta$ 和 $q_\alpha+q_\beta$ 处的密度，包含基态背景。没有实现非局域势的二阶场导数。若输入光子频率已吸收抗磁项，需要先处理重复计数。

## 联合 Casida 响应

[按 Flick 等式 (43)–(49)](https://doi.org/10.1021/acsphotonics.9b00768) 采用实单 Γ 点、RPA 或绝热 LDA/PBE 密度核及光子平均场。电子块含偶极自能，未加入光子交换关联核或频率依赖。`d` 已包含自旋和积分权重，`omega` 形状为 `(nmodes,)`，实长度规范耦合向量 `lam` 形状为 `(nmodes, 3)`。

```python
from qed import casida_action, dense_casida, optical_pairs

def response(sector, omega, lam):
    d, _ = optical_pairs(sector)
    return dense_casida(sector, d, omega, lam)
```

返回正激发能（Ha）、电子振幅、光子振幅和平方频率矩阵（Ha²）。大体系可用 `casida_action(sector, d, omega, lam)` 返回的函数逐列计算。振幅用于构造响应，透射强度还需给定激励和探测端口。MPI 下各进程须以相同顺序进入 LR、积分和矩阵向量乘。

## 验证

在仓库根目录用已配置 LR 和 DFT 的 Python 环境运行。测试使用自带 H₂ 输入和临时目录，无需预生成波函数。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m unittest discover -s qed/test -v
```

[H₂ 算例](test/test_h2.py) 比较原胞与三倍超胞、双光子反冲、总动量分块和一阶、二阶 Casida 谱。[行列式投影](test/test_excitons.py)、[光子数截断](test/test_fock.py) 和[单振子极限](test/test_casida.py) 独立核对符号、系数与适用条件。
