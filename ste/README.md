# 自陷激子与激子极化子

从原胞的有限动量裸激子与谐振声子出发，在全部激子动量上自洽求解单个激子与静态晶格畸变。采用 [Dai 等，PRL 132, 036902，式 (5)–(10)](https://arxiv.org/pdf/2401.09363#page=2) 的复相位约定，能量与位移可用于分析 [Bai 等，PRL 133, 046903，式 (3)–(6)](https://www.iop.cas.cn/xwzx/kydt/202410/P020241022361532146213.pdf#page=2) 的形成能、Stokes 位移和空间局域化。接口使用 Ry、Bohr 和原胞倒格矢分数坐标。

## 从 TDA 和 DFPT 开始

在仓库根目录用已配置 [DFT](../dft/README.md) 和 [DFPT](../dfpt/README.md) 的 Python 环境运行。这个 H₂ 测试晶胞有虚频，仅为验证接口显式忽略虚频。真实材料默认拒绝虚频，应先检查平衡结构、数值收敛和动力学稳定性。

```python
import numpy as np

from dft import run_scf
from dfpt.ground import GroundState
from dfpt.run import calculate
from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals
from ste import from_dfpt, carrier_densities, displacements_bohr

state = run_scf("lr-mbpt/examples/bse_h2")
g = PeriodicOrbitals.from_scf(state)
ground = GroundState.from_scf(state)
roots = [FiniteQTDA(g, Q).solve(3) for Q in g.k]
model = from_dfpt(roots, (calculate(ground, q) for q in g.k), skip_imaginary=True)
s = model.solve()
print(s.iterations, s.residual_ry, s.energy_ry, s.formation_ry, s.distortion_ry)

cells = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
u = displacements_bohr(model, s.b, cells)
electron, hole = carrier_densities(roots, s.a, cells)
print(electron.sum(axis=1)*g.dv, hole.sum(axis=1)*g.dv)
scales = np.linspace(0., 1.5, 31)
gs, excited = model.energy_surface(s.b, scales, nroots=2)
```

[投影入口](src/projection.py)逐个读取 `calculate` 结果，按裸根的 $Q$ 顺序重新排列 $q$。两套动量使用同一个等权、加法封闭网格。每个 $Q$ 的根数相同，$k$ 网格须在所有动量平移下封闭。各动量共用一份 `PeriodicOrbitals`、相同的带窗口和一份 SCF 波函数。程序可检查网格、能量和几何，跨计算的轨道相位及简并子空间仍需调用方对齐。

[lr.excitons](../lr-mbpt/src/excitons.py) 将单电子算符从 $k\to k+q$ 投影到 $Q\to Q+q$。导带散射减去价带散射，保留复振幅。共线自旋守恒时按各通道的带窗口收缩后相加。`g_Ry` 已含零点振幅，TDA 振幅已含积分权重。`valid_mode` 为假的模在模型里以零频、零耦合占位。正频模能量由 `2*np.sqrt(omega2_au)` 转成 Ry。

使用 [GW–BSE](../lr-mbpt/BSE.md) 时，将上例从 `state` 到 `model` 的部分换成下面的代码。`ExcitonSector.from_bse` 选取最低若干根并将 Ha 转为 Ry。要求全带窗口的共振 TDA，不能直接丢弃完整 BSE 的 $Y$ 振幅。各 $Q$ 应选择同一自旋多重度。

```python
from lr.bse import GWScreening
from lr.excitons import ExcitonSector

state = run_scf("lr-mbpt/examples/bse_h2", project_vxc=True)
g = PeriodicOrbitals.from_scf(state)
ground = GroundState.from_scf(state)
gw = GWScreening(state)
qp = gw.g0w0()["qp"]
roots = [ExcitonSector.from_bse(g, states, 3)
         for states in gw.solve_many(qp, g.k, tda=True)]
model = from_dfpt(roots, (calculate(ground, q) for q in g.k), screening=gw, skip_imaginary=True)
```

含 SOC 时，`GWScreening` 自动选择 `spinor` 通道。`ExcitonSector.from_bse` 使用一套旋量带和一组 `X[root,k,v,c]` 振幅。`PeriodicOrbitals.from_scf` 的旋量系数 `c` 形状为 `(k, 2, AO, band)`。两个旋量分量共用同一组激子振幅，计算密度时对 AO 密度矩阵的自旋指标求迹。只做耦合投影时可将 `gw.g` 传给 `from_bse`。

对保持时间反演的非磁绝缘体，可将上例的输入换成 [Si SOC 全带算例](../dfpt/examples/si-soc)，让 GW–BSE 和 [DFPT](../dfpt/README.md#非磁-soc) 共用同一次 SCF 的旋量波函数。每个 $q$ 的 [`calculate`](../dfpt/src/run.py) 结果保留 `nspin=4`，`g_Ry` 的轴为 `(mode, k, bra, ket)`。每个矩阵元已经包含两个旋量分量，无需额外的自旋轴或简并因子。该算例的粗网格会产生负的 BSE 激发能，仅用于检验投影与自洽接口。

## 展开阶数、AO 移动响应与价导带混合

`from_dfpt` 用 `order` 选择对静态位移的展开阶数，用 `level` 选择保留哪些 AO 移动项。两者独立指定。`level` 默认为 0。`second_order` 提供二阶数据，接受位移对象或已算好的二阶结果。省略 `order` 时，沿用已有脚本的约定，有 `second_order` 数据就取 2，否则取 1。显式指定 `order` 时，只有二阶模型需要且接受这些数据。

| `level` | 单粒子一阶输入 | 二阶输入的 `vertex` | 核的 AO 与辅助基 |
|---|---|---|---|
| 0 | `g_Ry` | `fixed` | 固定 |
| 1 | `g_pulay_Ry` | `transport` 或 `corrected` | 固定 |
| 2 | `g_pulay_Ry` | `transport` 或 `corrected` | 随原子移动 |

`interband_mixing=True` 默认开启，独立于 `level` 和 `order`。下表列出开启时各级保留的修正。单粒子一阶顶角只取价带、导带各自的对角块，价导带转动从二阶才改变它们。电子–空穴核在一阶就有转动贡献。

| 修正 | L0 | L1 | L2 |
|---|:---:|:---:|:---:|
| 单粒子 AO Pulay | — | ✓ | ✓ |
| 核 AO Pulay | — | — | ✓ |
| 单粒子价导带混合（二阶） | ✓ | ✓ | ✓ |
| 核价导带混合（一、二阶） | ✓ | ✓ | ✓ |
| 核 AO 导数与价导带转动的交叉项（二阶） | — | — | ✓ |

各级都冻结实空间相互作用。L0 和 L1 对核只转动平衡轨道，两者分别从固定端点和含 Pulay 的单粒子导数计算转动生成元。L1 和 L2 使用相同的生成元。因此在同一组输入上，L2 减 L1 的一阶顶角给出核的 AO 导数，二阶顶角之差还含交叉项。

设为 `interband_mixing=False` 时，保留所选 `level` 的全部 AO 移动响应，去掉价导带转动及其与 AO 导数的交叉项。可复用位移 SCF 缓存或完整的二阶电子矩阵元。若 `responses` 是一次性迭代器，每次调用前需重新创建。

要单独提取核的显式交叉项，先设 `sternheimer=False`。令 $G_{\ell,b}$ 为同一规范下级别 $\ell$、混合开关取 $b=0,1$ 的顶角。对 `quadratic_ry` 计算 $(G_{2,1}-G_{1,1})-(G_{2,0}-G_{1,0})$ 即得二阶交叉项。对 `coupling_ry` 做同样的差应为零。此关系适用于自洽求解前的顶角矩阵。

从归档重建 LR 根时，开启混合、选用 L2 或补偿截断激子响应都需提供核。使用与原计算相同的泛函和带窗，为每个 `ExcitonSector` 传入对应的 `tda=FiniteQTDA(g, Q, ...)`，可以复用保存的振幅和能量。GW–BSE 则传入 `screening=gw`。L0 和 L1 同时关闭两种修正后可只提供能量、振幅和单粒子数据。

两种设置均使用全带 DFPT 顶角。开启混合时，价带与导带之间须有正能隙。不要把分别输运后的差分或能级曲率直接作为 `g2_Ry`，以免重复计算。

二阶模型保留同一 `level` 的一阶项。程序检查二阶数据的 `vertex` 与 `level` 是否匹配。缺少 `vertex` 标记的旧文件按 `fixed` 处理。

## 一阶模型的 AO 移动响应

在上面的 LR-TDA 例子中，改用下面的投影即可。固定比例 DDH 也使用这个入口，保持 `FiniteQTDA` 与 DFPT 的 PBE0 混合比例一致。

```python
responses = (calculate(ground, q) for q in g.k)
model = from_dfpt(roots, responses, level=2, skip_imaginary=True)
s = model.solve()
```

标量闭壳层的 LR-TDA 可以分别开启 DFPT 和核导数的空间群约化。下面沿用 H₂ 测试的虚频设置。实际材料应去掉 `skip_imaginary=True`。

```python
from dfpt.run import calculate_many

responses = calculate_many(ground, [r.sector.q for r in roots], symmetry=True)
model = from_dfpt(roots, responses, level=2, kernel_symmetry=True, skip_imaginary=True)
```

`kernel_symmetry=True` 需要 `spglib` 和 `stateid`。程序取保持电子、FFT 和激子网格的空间群操作，检查带窗和激子子空间的封闭性。AO 导数和二阶转动乘积按 $Q$ 星约化局域项。转动生成元的线性映射使用完整 $Q$ 网格。杂化交换的导数将 $(Q',k)$ 与 $(Q,l)$ 同时旋转，合并厄米共轭方向，再按激子与原子位移的表示还原完整顶角。简并根须整组保留。此处的约化不限制最终的自陷畸变。

对上面的 GW–BSE 例子，需要同时传入生成这些根的 `GWScreening` 对象。它提供平衡态的 $W$ 和重建 RI 导数所需的积分参数。

```python
responses = (calculate(ground, q) for q in g.k)
model = from_dfpt(roots, responses, level=2, screening=gw, skip_imaginary=True)
```

核响应支持 `FiniteQTDA` 的标量、共线自旋通道及闭壳层杂化核，也支持 `ExcitonSector.from_bse` 的单重态、三重态或旋量通道。BSE 要求所有根使用同一自旋通道和同一网格的屏蔽数据，暂不支持插值屏蔽。L0、L1 复用平衡态 RI 积分和 $W$，可使用外部 `integrals=`。L2 需要内部 RI 拟合以重建积分导数。BSE 仍用 DFT 的电声顶角，未求 GW 自能的位移导数。二阶模型还需满足单粒子 Pulay 路径的限制，当前 `FiniteDisplacements` 只为标量绝缘体生成这两种二阶单粒子顶角。

### 核导数与投影

令 $I$ 指定原子和笛卡尔方向，$P_k=\Phi_k S_k^{-1}\Phi_k^\dagger$ 是全 AO 空间的正交投影。对 $k\to k+q$ 的位移扰动，分块平行输运的轨道导数为

$$
Z_{nk}^{qI}=(1-P_{k+q})\,\delta_{qI}\Phi_k\, C_{nk}
+\sum_{r\in\bar s}\psi_{r,k+q}
\frac{D^{qI}_{rn}(k)}{\epsilon_{nk}-\epsilon_{r,k+q}} .
$$

在核响应中，第一项仅用于 L2，第二项由 `interband_mixing` 控制。第一项是 [AO 层](../ao/transport.py)用单侧重叠导数得到的几何响应。第二项中 $n$ 属于价带或导带扇区 $s$，$\bar s$ 是相反扇区。$D$ 为所选级别的全带单粒子导数。即使 LR 只保留部分能带，求和也遍历整个相反扇区。对电子–空穴基 $T_Q=|c,k+Q\rangle\otimes|v,k\rangle^*$，右侧导数分别把电子换成 $Z_c^{qI}$、把空穴换成 $(Z_v^{-qI})^*$。记 $Q'=[Q+q]$，则

$$
D^K_{qI}(Q',Q)=X_{Q'}^\dagger\left[
(\delta_{-qI}T_{Q'})^\dagger K T_Q
+T_{Q'}^\dagger K\,\delta_{qI}T_Q
\right]X_Q.
$$

[`kernel_basis_response(roots, screening=None, symmetry=False)`](../lr-mbpt/src/kernel_motion.py) 默认返回只含几何响应的部分，轴为 `[q, 3*atom+axis, Q, final, initial]`，单位 Ry/Bohr。`return_rotation=True` 额外返回[核对价导带转动的线性映射](../lr-mbpt/src/kernel_rotation.py)。开启价导带混合时，L2 使用两部分的和。L0 和 L1 直接用 [`kernel_rotation_response`](../lr-mbpt/src/kernel_rotation.py) 构造同一个线性映射，只需平衡态的格点积分和 RI 积分。

局域项沿用各个 $Q$ 的 LR 跃迁势。L2 的杂化交换和 BSE 还要求 [RI 带对积分](../ri/motion.py) 的导数。令 $F$ 为平衡辅助基，$V=F^\dagger v F$，$W$ 为同一基上的屏蔽矩阵。对于移动后的辅助基 $F_u$，取 $V_{u0}=F_u^\dagger vF$，把冻结的屏蔽修正按库仑度量投影到两侧，

$$
W_{uu}=V_{uu}+V_{u0}V^{-1}(W-V)V^{-1}V_{0u}.
$$

这项延拓要求 $V$ 可逆。程序解析求导 RI 拟合系数、辅助基两端和轨道输运系数，保留裸库仑项的完整中心导数。实空间的介电屏蔽和 XC 核本身保持固定。RI 路径按电子动量对做 MPI 分工，各进程保留原胞的 RI 半变换和动量度量。大带窗时，单个带对导数块的内存随原子数、辅助基数和两条带窗宽度的乘积增长。

最终将 $D^K$ 与 DFPT 相同的零点位移收缩，加到所选级别的单粒子投影上。复声子本征矢取正相位，排除的模保持零耦合。电子方程和晶格方程共用这一份 `model.coupling_ry`，无需再给力添加修正。

### Li₂O₂ 一阶模型对照

下表记录引入价导带混合前的历史结果，对应 `interband_mixing=False`。表中 Level 2 仅含核的 AO 几何响应。

六方 Li₂O₂ 的 DDH 算例使用 $\alpha=0.32$、SG15 DZP、$4\times4\times2$ 电子网格、18 条占据带和 62 条空带。$Q,q$ 共用 $2\times2\times1$ 网格，对应 32 原子的畸变周期。每个 $Q$ 取最低 16 个单重 TDA 根，共用 93 个正频声子模式。两个代表 $q$ 各计算六个独立扰动。24 个空间群操作与厄米关系把交换核的 16,384 组动量对约化为 833 组。

| 一阶模型 | 形成能 / eV | 弹性能 / eV | 垂直能隙 / eV | Stokes 位移 / eV | 最长 O–O / Å |
|---|---:|---:|---:|---:|---:|
| Level 0 | −2.11103 | 2.46999 | 0.20546 | 4.58102 | 1.95294 |
| Level 1 | −1.72767 | 2.08161 | 0.97721 | 3.80928 | 1.91393 |
| Level 2 | −1.83397 | 2.18970 | 0.76281 | 4.02367 | 1.92499 |

表中取八组相同初值中的最低解。各级均有六组到达该分支，两个纯 $\Gamma$ 初值停在较高能量的分支。两组自洽方程的残差均小于 $10^{-9}$ Ry。平衡 O–O 键长为 1.50148 Å。形成能以最低自由激子为零点，吸收参考取最低 $\Gamma$ 双重态，两者在此网格上均为 4.78648 eV。未计算发射振子强度。

在 Level 1 的畸变上加入核的 AO 移动响应并重新求解激子，垂直能隙降低 0.10487 eV。进一步弛豫晶格使能隙再降低 0.10952 eV。这些差值只反映上述基组、畸变周期与激子窗口中的一阶模型。

## 二阶激子–声子耦合

沿用上面的有限 $Q$ TDA 或 GW–BSE 输入和 `roots`。二阶模型的单粒子势保留基态电子自洽屏蔽。三个级别都按上表保留核矩阵的一阶和二阶响应。以下代码沿用标量 LR-TDA 根，使用 GW–BSE 根时给每次 `from_dfpt` 调用加上 `screening=gw`。只需要激子耦合时，将 `FiniteDisplacements` 直接传给 `from_dfpt`，一阶响应可用生成器逐个提供。

```python
from dfpt.second_order import FiniteDisplacements

fd = FiniteDisplacements(ground, g.k, step=.003)  # Bohr, H₂ 验收步长
responses = (calculate(ground, q) for q in g.k)
model = from_dfpt(roots, responses, order=2, level=0, second_order=fd, skip_imaginary=True)
s = model.solve(tol=1e-11)
print(fd.scf_count, s.energy_ry, s.formation_ry, s.distortion_ry, s.emission_ry)
```

要计算 Level 1 的[二阶单粒子 Pulay 顶角](../dfpt/README.md#pulay-顶角与旧缓存)，可用 `vertex="transport"` 对全带哈密顿量做平行输运差分，或用 `vertex="corrected"` 解析补齐固定端点结果。后者另需一阶屏蔽场，允许复用同一设置下的固定端点 SCF 缓存。

```python
fd = FiniteDisplacements(ground, g.k, step=.003, vertex="corrected", cache_dir="fd-cache")
responses = (calculate(ground, q, save_fields=True) for q in g.k)
model = from_dfpt(roots, responses, order=2, level=1, second_order=fd, skip_imaginary=True)
```

Level 2 仍然使用相同的位移对象和缓存。需要带 AO 分块 Hessian 的新版 `pyabacus-int`，杂化核和 BSE 还需编译 RI 模块。

```python
responses = (calculate(ground, q, save_fields=True) for q in g.k)
model = from_dfpt(roots, responses, order=2, level=2, second_order=fd, skip_imaginary=True)
```

旧的一阶数据若只有 `g_Ry`，传入位移对象时可从平衡态积分恢复一阶单粒子 Pulay 差值。传入已保存的二阶结果时，需要先用 `dfpt.pulay.pulay_modes(ground, response)` 恢复 `g_pulay_Ry` 或使用新版一阶结果。

标量闭壳层可在构造 `FiniteDisplacements` 时传入 `symmetry=True` 合并等价构型，或使用 `symmetry_directions=True` 进一步约化方向对。先读取 `fd.planned_scf_count` 可以估算代价。两者都在平衡 KS 规范中恢复电子矩阵元，再投影到给定的激子态，无需对激子根构造表示。混合方向的步长误差见[二阶差分约定](../dfpt/README.md#有限位移的对称性)。

长作业可以在构造 `FiniteDisplacements` 时加入 `cache_dir="fd-cache"`，中断后用同样的参数重新运行。`from_dfpt` 会从[位移组缓存](../dfpt/README.md#按位移组断点续算)读取电子响应，补齐剩余构型，再投影到当前的激子态。也可以先用 `python -m dfpt.second_order` 的 `--cache-dir` 选项 预计算这些组。变更保留的激子根时，保持平衡 KS 波函数和位移计算设置一致即可复用，不需要先展开完整电子张量。

若需要完整电子矩阵元，仍可单独调用 [`dfpt.second_order.calculate`](../dfpt/README.md#二阶电子声子矩阵元)，再把其返回字典或 `with np.load("second.npz") as second:` 内的 `second` 传给 `second_order`。两条路线可共用同一 `cache_dir`。两次响应中的 $q$ 点可以各自排序，须保留同一组声子本征矢和电子波函数。直接投影沿用一阶响应的声子模，已有电子结果还会检查两阶声子规范、频率、模式筛选及电子动量伙伴。`skip_imaginary=True` 仅用于这个测试晶胞，例子中的虚频不参与任一阶的投影。

令 $\lambda=(q,\nu)$，$\eta=(p,\mu)$。`g2_Ry` 将电子从 $k$ 散射至 $[k+q+p]$。给定含零点位移的一阶电子矩阵 $g_\lambda$，令跨扇区矩阵 $(A_\lambda)_{ir}=(g_\lambda)_{ir}/(\epsilon_r-\epsilon_i)$，同一扇区内部取零。投影前 [Interband](src/interband.py) 将全带二阶系数的对角块修正为

$$
\widetilde g^{(2)}_{s,\lambda\eta}
=g^{(2)}_{s,\lambda\eta}
+\tfrac14\big([g_\lambda,A_\eta]+[g_\eta,A_\lambda]\big)_{ss},\qquad s=v,c.
$$

每个乘积先作用右侧矩阵，再按其动量转移选取左侧矩阵的输入动量。以 $X_Q$ 表示 TDA 振幅矩阵，每列为一个裸激子，在包含所有电子动量的电子–空穴基上有

$$
G^{(2),\rm sp}_{\lambda\eta}([Q+q+p],Q)
=X_{[Q+q+p]}^\dagger
\left[\widetilde g^{(2)}_{c,\lambda\eta}\otimes 1_v
-1_c\otimes(\widetilde g^{(2)}_{v,\lambda\eta})^{T}\right] X_Q .
$$

对固定 $t=[q+p]$，上式关于输入的二阶电子矩阵元是线性的。[直接投影](src/projection.py)对每组 $(R,I,J)$ 先调用 `ExcitonBasis.scattering`，把携带 $t$ 的二阶势导数投影到 $Q\to[Q+t]$，再累加 $e^{2\pi i q\cdot R}$ 和交换两条声子腿的贡献。最后按 $(q,p)$ 分块，原位将两个笛卡尔指标变换到声子模。程序按模对另加一阶矩阵的双线性项。开启混合时，一阶模型只缓存一阶跨带块，三个级别的二阶模型都还需缓存一阶带内块，以构造二阶转动生成元。直接路径不保存全网格电子 Hessian。相同子空间下两种投影顺序等价。

空穴项交换价带指标并取负号。$g^{(2)}$ 和 $G^{(2)}$ **均已含两个零点振幅和泰勒系数 $1/2$**，与 [Dai 和 Giustino 式 (6)–(9)](https://arxiv.org/pdf/2609.17433#page=3) 的约定相同。L1 和 L2 的单粒子哈密顿量中已包含 Fock 交换的端点修正。电子–空穴核的直接二阶导数另行投影。沿用上面的 $T$ 表示输运的电子–空穴基，$\hat K$ 为冻结的实空间核。对两个实位移，

$$
K_{\rm eh}^{IJ}=\mathcal S\left(T_0^\dagger\hat K T^{IJ}+(T^I)^\dagger\hat K T^J\right),
\qquad \mathcal S(A)=A+A^\dagger .
$$

同端的 $T^{IJ}$ 包含电子和空穴各求一次导数的两项。局域核的跨端项在中间动量 $[Q+p]$ 或 $[Q+q]$ 作用于一阶跃迁密度。L0、L1 保留转动的二阶生成元、归一化项及两条一阶转动的乘积。L2 加入 AO 几何导数和交叉项。杂化交换和 BSE 在 L2 还需计算 [RI 拟合系数与辅助基度量](../ri/curvature.py)的二阶导数。BSE 此时沿用一阶的冻结屏蔽延拓，包含移动与平衡辅助函数的交叉度量曲率。以上均不对 XC 核或介电函数本身求导。

[`kernel_basis_hessian(roots, screening=None, symmetry=False)`](../lr-mbpt/src/kernel_hessian.py) 默认返回纯 AO 几何项投影到激子态的笛卡尔导数，轴为 `[q,p,I,J,Q,final,initial]`，单位 $\mathrm{Ry}/\mathrm{Bohr}^2$。`return_first=True` 同时返回一阶和二阶结果，复用平衡 RI 拟合。L2 开启价导带混合时，`from_dfpt` 还传入 `rotations`，得到 AO 一阶导数、含一阶转动及其乘积的二阶导数和核的线性映射。该映射分别作用于一阶和二阶转动生成元，后者还需要 `g2_Ry` 的跨带块。`kernel_symmetry=True` 时，在初末激子之外还要分别还原两条位移腿。`from_dfpt` 做双声子投影后将修正加到 `model.quadratic_ry`，无需额外的位移 SCF。保留态之间的一阶顶角混合仍通过对角化处理。若激发态晶格 Hessian 非正定，二次模型可能没有稳定极小值。

## 截断激子空间的二阶修正

`from_dfpt(..., sternheimer=True)` 默认在二阶补上同一 LR 带窗中被截掉的激子响应。一阶模型和保留全部跃迁的二阶模型不做额外求解。该开关独立于 `level` 和 `interband_mixing`。比较两种效应时可在同一批 DFPT 和位移数据上切换下表中的参数。

| `interband_mixing` | `sternheimer` | 显式 AO 项之外的修正 |
|---|---|---|
| False | False | 无 |
| True | False | 价导带混合 |
| False | True | 截断激子响应 |
| True | True | 用含价导带混合的一阶顶角计算截断响应 |

对于初态 $X_i$ 和声子 $(q,\nu)$，在 $J=[Q_i+q]$ 的完整跃迁基上构造 $f_i=V_{q\nu}X_i$。$V$ 包含所选级别的单粒子项和[核的一阶作用](../lr-mbpt/src/kernel_columns.py)。令 $X_J$ 的各列为 $J$ 处全部保留根，$A_J$ 为平衡 TDA 算符。程序将同一个 $f_i$ 分成保留态顶角与外部响应的源项。

$$
G_{q\nu,:,i}=X_J^\dagger f_i,\qquad R_J=1-X_J X_J^\dagger,\qquad
R_J(A_J-E_i)R_J y_i=-R_J f_i,\qquad X_J^\dagger y_i=0 .
$$

沿一个实位移方向，把到达同一中间动量的列组成 $F$ 和 $Y$，则增加的二阶泰勒系数为
$$
\Delta U=\tfrac12(F^\dagger Y+Y^\dagger F).
$$
一般的两个声子指标还需反转左腿的动量、用 $e(q)^T e(-q)$ 还原声子规范，再对两种声子顺序取平均。保留态不进入分母，后续 STE 对角化不会重复计数。不同修正共用一阶顶角，两项曲率一般不能直接相加。

[求解器](src/sternheimer.py) 按中间动量分批，用 GMRES 迭代，仅用能隙作预条件。默认相对残差阈值为 $10^{-9}$。若截断处存在简并或近共振，宜扩大每个 $Q$ 的保留态数，保持整个简并子空间。未收敛会报错。GW–BSE 需要原 `GWScreening` 和 `solve_many` 返回的准粒子跃迁能隙 `gaps_ry`。补偿范围限于原有的占据带和空带窗口。只给出激子空间内的 $G$ 或 `STEModel` 无法重建外部响应。

若只考察一个方向，`ste.projected_response(apply, energies_ry, retained, columns, diagonal_ry=gaps)` 接受平衡算符的向量作用、初态能量、形状为 `(transition, retained root)` 的保留态矩阵，以及 `(..., initial root, transition)` 的 $f_i$，返回同形状的 $y_i$。[完整谱求和测试](test/test_sternheimer.py) 覆盖独立的复声子规范、不同初末态分母、DDH 和共振 BSE。

## 直接输入模型

[STEModel](src/solver.py) 也接受已投影的数据。令 $N$ 为 $Q$ 点数，等于相容 Born–von Kármán 超胞的原胞数。下面使用平坦激子带、无色散的单支光学声子和常数耦合。局域解的畸变能为 $g^2/w$。设带底为亮态，Stokes 位移为 $2g^2/w$。

```python
import numpy as np
from ste import STEModel

N = 5
q = np.arange(N)[:, None] * np.array([[1/N, 0., 0.]])
E = np.full((N, 1), 1.5)
w = np.full((N, 1), .02)
G = np.full((N, 1, N, 1, 1), .06)
s = STEModel(q, E, w, G).solve()
print(s.formation_ry, s.distortion_ry, s.stokes_shift_ry(1.5))  # -0.18, 0.18, 0.36 Ry
```

| 数组 | 含义 |
|---|---|
| `q[N,3]` | 两个动量轴使用同一顺序，允许倒格矢折回 |
| `energies_ry[Q,n]` | 未畸变晶格的裸激子能量 |
| `phonon_ry[q,nu]` | $w_{q\nu}=\hbar\omega_{q\nu}$，零值对应的耦合必须为零 |
| `coupling_ry[q,nu,Q,m,n]` | 连接初态 $(Q,n)$ 与末态 $([Q+q],m)$ 的矩阵元，省去其余零块 |
| `quadratic_ry[q,p,nu,mu,Q,m,n]` | 可选的 $G^{(2)}$，末态为 $([Q+q+p],m)$，传入所有有序声子对 |
| `eigenvectors[q,3*atom+axis,nu]`、`masses_u[atom]` | 可选的质量加权正交声子本征矢与原子质量，重建位移时需要两者 |

程序校验 $q$ 与 $-q$ 的耦合互为伴随。二阶项还检查同时反转两个动量的伴随关系及交换两个声子标签的对称性。提供本征矢时，通过两组模的重叠矩阵处理独立相位和简并子空间的酉旋转。省略时要求负动量模已经逐支配对，满足 $e_{-q,\nu}=e_{q,\nu}^*$。

## 自洽与性质

对实笛卡尔位移 $u$，用未吸收 $1/2$ 的激子 Hessian $D^{(2)}_{IJ}$ 写出两条方程

$$
\begin{aligned}
\left(H_0+\sum_I D_Iu_I+\frac12\sum_{IJ}D^{(2)}_{IJ}u_Iu_J\right)a &= \varepsilon a,\\
\sum_J\left(C_{IJ}+a^\dagger D^{(2)}_{IJ}a\right)u_J &= -a^\dagger D_I a .
\end{aligned}
$$

二阶导数关于 $I,J$ 对称，对位移求导后 $1/2$ 消去。程序沿用单位归一化 $a_{Qn}=A_{nQ}/\sqrt{N}$ 和 Dai 的 $B_\lambda$。取 $S_\lambda=a^\dagger G_\lambda a$，$L_{\lambda\eta}=a^\dagger G^{(2)}_{\lambda\eta}a$，在保留的模空间中交替求解

$$
\begin{aligned}
w_\lambda B_\lambda+\frac{4}{N}\left(\sum_\eta L_{\lambda\eta}B_\eta\right)^*
  &= S_\lambda^*,\\
\left[E-\frac{2}{N}\sum_\lambda B_\lambda G_\lambda
+\frac{4}{N^2}\sum_{\lambda\eta}B_\lambda B_\eta G^{(2)}_{\lambda\eta}\right]a
  &= \varepsilon a .
\end{aligned}
$$

实畸变要求 $B^*=PB$，其中 $P_{q,-q}=e(q)^T e(-q)$。于是声子方程可用 Hermitian 矩阵 $K=\operatorname{diag}(w)+4P^\dagger L/N$ 联立求解。固定 $a$ 时若保留模上的 $K$ 非正定，求解器报告最小本征值并停止。此时二次模型无法给出唯一稳定的晶格极小值。纯一阶模型仍逐模计算 $B_\lambda=S_\lambda^*/w_\lambda$。

`solve(initial=None, mixing=1., tol=1e-10, maxiter=500)` 默认在每个 $Q$ 选最低根等幅叠加。可传入复数 `initial[Q,n]`，程序归一化后开始迭代。`mixing` 为更新 $B$ 时新解的比例。要求声子方程最大绝对残差和用更新后 $B$ 计算的电子本征对残差均不超过 `tol`，超出迭代上限抛出异常。可用多个初猜比较总能及局域化程度，单动量初猜可能保持平移对称性。相位约定改变时也应相应变换初猜。

| 返回值 | 定义 |
|---|---|
| `s.a`、`s.b` | $a_{Qn}$、$B_{q\nu}$，保留输入规范。`abs(s.a)**2` 和 `abs(s.b)**2` 给出各模式的权重 |
| `s.mode_energy_ry`、`s.distortion_ry` | $w_{q\nu}|B_{q\nu}|^2/N$ 和其总和 $E_{\rm dist}$ |
| `s.energy_ry` | $E_{\rm STE}=\varepsilon+E_{\rm dist}$，以平衡基态能量为零。仅含一阶耦合时可化简为 $a^\dagger Ea-E_{\rm dist}$ |
| `s.free_ry`、`s.formation_ry` | 最低裸激子能量 $E_{\min}$ 及有符号的 $E_{\rm STE}-E_{\min}$，负值表示降能 |
| `s.emission_ry` | $\varepsilon=E_{\rm STE}-E_{\rm dist}$，畸变构型的垂直跃迁能 |
| `s.stokes_shift_ry(absorption_ry)` | $E_{\rm abs}-\varepsilon$。显式给定亮态吸收能以计入亮暗态能差。这里未计算发光概率或线形 |

`energy_surface` 在缩放因子 $x$ 下重新对角化 $E+xV^{(1)}+x^2V^{(2)}$，返回基态弹性能和包含弹性能的最低若干条绝热势能面，按能量排序。[实空间性质](src/properties.py)中 `u[cell,atom,axis]` 使用 $-2 B_{q\nu}e_{q\nu}\exp(2\pi i q\cdot R)/N$ 乘以零点位移并求和。

`carrier_densities` 将 $[X_i(k)]_{vc}=\sum_n a_{Q_i n}X^{nQ_i}_{kvc}$ 视为行标为 $v$、列标为 $c$ 的矩阵。对每个 $q=Q_i-Q_j$，电子和空穴的约化密度矩阵分别累加

$$
\begin{aligned}
D_e(p,q)&=\sum_{i,j:\,Q_i-Q_j=q}X_i(p-Q_j)^T X_j(p-Q_j)^*,\\
D_h(p,q)&=\sum_{i,j:\,Q_i-Q_j=q}X_j(p+q)^* X_i(p)^T .
\end{aligned}
$$

两式左侧的第一个参数都是右端动量 $p$。用导带或价带系数构造 $C(p+q)D(p,q)C(p)^\dagger$，再由 [`PeriodicGrid.density`](../ao/README.md#有限动量的原胞积分) 收缩到原胞格点。振幅已含 $k$ 权重。各胞的密度为 $\rho(r+R)=N_Q^{-1}\sum_q e^{2\pi i q\cdot R}\rho_q(r)$，保留了不同 $Q$ 之间的干涉。共轭的一对 $q,-q$ 仅积分一侧，$2q=G$ 的项只计一次。返回形状为 `(cell, local_grid_point)`，单位为 Bohr⁻³。完整周期的两种积分各为 1，允许格点积分误差。

基态弹性能保持谐性。若每个 $Q$ 保留 $S$ 根、每个 $q$ 有 $M$ 个模，一阶和二阶稠密耦合分别占 $N^2MS^2$ 和 $N^3M^2S^2$ 个复数。每步对角化 $NS$ 维激子矩阵，启用二阶时还需求解至多 $NM$ 维的晶格方程。有限网格上的能量降低还需结合密度、位移随网格的收敛来判断是否自陷。

## 测试

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest discover -s ste/test -v
```

[解析模型](test/test_solver.py)检查归一化、平移、简并模和复耦合。[投影测试](test/test_projection.py)将双自旋密度与显式双粒子波函数比较。[H₂ 测试](test/test_h2.py)从 SCF 开始，将重建的位移代入力常数核对畸变能。含 GW 的测试需要可选的 `pylri.mbpt`。

[移动核测试](test/test_kernel_motion.py)在三原胞 H₂ 超胞中分别施加单原子位移和跨原胞的混合位移，用跨构型重叠做极分解对齐，差分冻结核的整个 $9\times9$ 矩阵。覆盖 LDA、固定比例 DDH、BSE 单重态与三重态，另检验共线自旋和旋量极限。另用[独立分块输运](test/interband_reference.py)对六带哈密顿量施加带有复相位的一阶和二阶扰动，分别对齐价带、导带，在固定核 AO（L0、L1）与移动核 AO（L2）下差分完整矩阵。[真实位移 SCF](test/test_h2.py)覆盖由三个 $q$ 组成的单原子扰动。RI 验证需要启用 `pyabacus.ModuleRI`。

[二阶测试](test/test_quadratic.py)覆盖解析局域解、两条方程的独立残差、复简并模和不稳定曲率。运行 `.venv/bin/python -m ste.test.verify_quadratic_h2` 可从头执行 [GW–BSE 全流程验收](test/verify_quadratic_h2.py)。直接投影和完整电子矩阵元路线各做 217 次超胞 SCF，对比二阶激子耦合和自洽能量。此脚本还用笛卡尔导数在完整电子–空穴基中独立计算随机实畸变和自洽畸变下的九个能级。

使用 L0 和默认的价导带混合，此测试在 0.003 Bohr 步长下得到 $E_{\rm STE}=1.41233600$ Ry，$E_{\rm dist}=0.04592885$ Ry，$\varepsilon=1.36640714$ Ry。该小晶胞有虚频，数值只供回归测试。
