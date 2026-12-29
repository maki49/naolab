# LCAO 基态自洽计算

[Si](examples/si) · [Si SOC](examples/si-soc) · [共线 H₃](examples/h3) · [输入](src/inputs.py) · [自洽循环](src/scf.py) · [对称性和 EXX 计时](SYMMETRY.md) · [与 ABACUS 的功能差距及优先级](ROADMAP.md)

`run_scf` 从结构、轨道、赝势和 $k$ 点出发求解 Kohn–Sham 方程。运行时只使用输入文件和本地库，无需 ABACUS 可执行文件、已有密度或波函数。支持中性的非磁、共线及非共线磁性体系，可选自旋轨道耦合（SOC）、固定占据或展宽，并可计算解析力。

## 运行

按 [AO 安装说明](../ao/README.md#安装) 初始化子模块并安装 `pyabacus-int` 和 SciPy。还需要能加载的 Libxc 动态库，MPI 或 CUDA 运行需安装 `mpi4py`。从仓库根目录运行 Si 原胞的 $2\times2\times2$ Monkhorst–Pack 算例。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dft dft/examples/si --output si.npz
mpiexec -n 2 .venv/bin/python -m dft dft/examples/si --output si-mpi.npz
# 在编译了 CUDA Gint 的环境中运行
mpiexec -n 2 .venv/bin/python -m dft dft/examples/si --device cuda --output si-gpu.npz
```

`--libxc /path/to/libxc.so` 可以指定动态库。运行设备由 `--device` 指定。只有 rank 0 写文件。超过迭代上限时仍保留最后一步，命令行退出码为 1。Python 接口直接返回数组，使用前检查 `converged`。

```python
from dft import run_scf

state = run_scf("dft/examples/si", device="cpu", verbose=True)
if not state["converged"]:
    raise RuntimeError(state["residual"])
print(state["energy_Ry"], state["eigenvalues_Ry"])
```

## 内存接口

`dft.read_system(case)` 读取一次 INPUT、STRU 和 KPT。已有解析好的字典时也可用 `System(inputs=inp, structure=stru, kpoints=(k, weights), base=directory)`，输入结构采用 `abacus_io.read_stru` 的格式，路径相对 base 解析，省略 kpoints 时取单个 Γ 点。传入完整 $k$ 网格。用 `run_scf(system.with_positions(sites), forces=True)` 在新的笛卡尔坐标（Bohr）求解，保留原始结构和完整采样。[结构优化](../relax/README.md)在此基础上管理电子初猜和径向表。

`run_scf(..., return_potential=True)` 返回 `local_potential_Ry`。含精确交换时另有已乘杂化比例的 AO 矩阵 `exchange_potential_Ry` 和同一组 $k$ 点上的重叠矩阵 `overlap`。它们供[二阶电子–声子有限位移](../dfpt/README.md#二阶电子声子矩阵元)在位移前后的 AO 基之间投影交换算符。计算投影前先确认 `converged`。

[GW 和 BSE](../lr-mbpt/BSE.md) 用 `run_scf(case, project_vxc=True)` 额外计算 `vxc_Ry`。它是最终 KS 轨道上的交换关联势对角元，包含空带，与 `eigenvalues_Ry` 的轴序相同。

从 [H₃ 算例](examples/h3) 一次求得上下自旋分别有 2 条和 1 条占据带的基态，直接进行自旋守恒的 LR-TDA 和静态 DFPT。下列命令对应单进程 Python 程序。

```python
from dft import run_scf
from lr.finite_q import FiniteQTDA
from dfpt.ground import GroundState
from dfpt.response import WaveVector
from dfpt.run import calculate

state = run_scf("dft/examples/h3")
q = [1/3, 0., 0.]
roots = FiniteQTDA.from_scf(state, q).solve(nroots=3)
print(roots.energies_ry, roots.spin_amplitudes[0].shape)

ground = GroundState.from_scf(state)
response = WaveVector(ground, q).solve(atom=0, axis=0)
print(response.D.shape)  # (2, 3, 3, 3)
phonons = calculate(ground, q)
print(phonons["signed_frequency_THz"])
```

[共用入口](../io/scf.py)复用 SCF 的能带、系数、占据、几何和网格。两个求解器仍按结果中保存的绝对路径读取 `.orb` 和 UPF 来初始化积分，无需写出或重读 `OUT.*`。同样可以传入 `np.load("scf.npz", allow_pickle=False)` 的结果。多次计算不同 $q$ 时，复用 `PeriodicOrbitals.from_scf(state)` 或 `GroundState.from_scf(state)`。LR 可用 MPI 切分格点，DFPT 在单进程内计算。MPI 基态完成后，可让 rank 0 单独进入 DFPT。

两个入口都检查基态收敛、绝缘带隙、整数占据和空带，并要求 $k\mapsto k+q$ 保持采样权重。DFPT 需要全带基态，标量和共线每通道 `nbands=nao`，[非磁 SOC](../dfpt/README.md#非磁-soc) 需要 `nbands=2*nao`。`FiniteQTDA` 仍限标量和共线自旋守恒跃迁。两个入口均不计算金属费米面响应。H₃ 是非平衡的回归构型，可出现虚频。

## 输入与范围

- 每次 `run_scf` 只求一个几何，`INPUT` 接受 `calculation scf` 或 `relax`、`basis_type lcao`、`nspin 1`、`2` 或 `4`。支持 `dft_functional lda`（PZ81）、`pbe`、`hf`、`pbe0` 和 `hse`（或 `hse06`），缺省读取 UPF 头。`pseudo_dir` 和 `orbital_dir` 相对算例目录解析。`STRU` 指向数值原子轨道和模守恒 UPF 2。支持含 `PP_NLCC` 的赝势。
- `KPT` 支持 Gamma 和 MP 网格（含偏移）或带正权重的 Direct 点列，`gamma_only 1` 直接取 $\Gamma$。手工点列须给出实际采样点，**不能用仅含不可约点和星权重的点列替代完整采样**。[对称性](SYMMETRY.md)由 `symmetry` 控制，缺省 -1 关闭，0 只检查时间反演，1 通过 spglib 约化。输出恢复为输入的完整网格。
- 电荷截断用 `ecutrho`（Ry），默认 $4\,\mathrm{ecutwfc}$。可显式给出 `nx ny nz`，省略时按倒空间截断选取 FFT 友好的尺寸。与 ABACUS 逐点比较时应指定相同的网格。
- `nbands` 默认取 AO 数，旋量计算时取其两倍。默认 `smearing_method fixed`，标量每点前 $N_e/2$ 条带双占据，共线时每条自旋带满占据为 1。基组有空带时，收敛后检查间接带隙，即使只请求占据带也会多求一条用于检查。没有空带时无法验证带隙。这个检查只覆盖给定的 $k$ 点。
- [展宽占据](src/occupations.py)支持 `fd`、`gauss`、`mp`、`mp2` 和 `mv`。用 `smearing_sigma`（默认 0.015 Ry）或 `smearing_sigma_temp`（按 ABACUS 的温度换算）指定宽度。全网格求费米能，允许奇数电子。应检查最高带占据、空带数和展宽收敛。
- `nspin 2` 读取 `STRU` 中每种元素的初始磁矩，单原子的 `mag` 或 `magmom` 可覆盖它。展宽时默认两通道共享费米能。`nupdown` 非零时固定 $N_\uparrow-N_\downarrow$，分开求费米能，空通道用 $-\infty$ 表示。固定占据要求 $(N_e\pm\mathrm{nupdown})/2$ 为整数。两通道共用 Hartree 势，XC 读取完整的自旋密度及 PBE 交叉梯度，非磁芯在每个通道各加一半。
- [芯修正](../xc/core.py)按 UPF 径向网格积分，在倒空间乘结构因子。`nlcc` 标记有无芯修正。芯电荷只进入 XC 能、势及梯度，输出密度、Hartree 势和电子数均只含价电子。
- 初猜为周期高斯电荷，混合使用最近六步的 Pulay 历史和 `mixing_beta`。`scf_thr` 控制 $\Delta V\sum_r|\rho_{\rm out}-\rho_{\rm in}|/N_e$，`scf_nmax` 限制迭代次数。只读取上述计算选项及输入路径等少量字段，原生求解器、混合算法和输出控制字段不会改变这里的求解流程。

## 计算与数据约定

1. [双中心积分](../ao/velocity.py) 一次性形成 $S(k)$、$H_0(k)=T(k)+V_{\rm nl}(k)$。`LocalIonicPotential` 生成周期局域离子势，[Ewald 求和](../periodic/ewald.py)给出含自能和均匀补偿背景的 $E_{\rm ion}$。
2. `run_scf` 用 [FFT](../periodic/bloch.py) 求 Hartree 势，令 $G=0$ 分量为零。[Libxc](../xc/libxc.py) 给出每电子能与一阶导数。PBE 通过散度项组成局域势，低密度和小梯度区采用 [ABACUS 的梯度修正规则](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/source/source_hamilt/module_xc/xc_gga_wrap.cpp#L46)。势与能量从 Hartree 转成 Ry。
3. `_Orbitals.project` 用 Gint 积分 $V_{\rm ion,loc}+V_H+V_{\rm xc}$，多 $k$ 点时用 `fold_blocks` 按 $e^{2\pi i k\cdot R}$ 折叠。`solve` 缓存 $S=LL^\dagger$ 的变换 $X=L^{-\dagger}$，对角化 $X^\dagger H X$ 后返回 $C= XU$。
4. [`Density`](src/density.py) 把 $P_k=w_k C_k f_k C_k^\dagger$ 交给 [`pack_density`](../ao/grid.py) 反变换，再用 Gint 收缩密度并归一到 $N_e$。权重和为一，$f_k$ 的对角元为未乘权重的占据数。实 $\Gamma$ 路径直接收缩实矩阵。
5. 用输入密度生成的势扣除本征值中重复计入的能量。令 $\rho=\rho_{\rm in}$、$\rho'=\rho_{\rm out}$、$u=\rho+\rho_c$，内能为

$$
E = \sum_{kn} w_k f_{kn}\epsilon_{kn}
 - \int \rho'(V_H[\rho]+V_{\rm xc}[u])\,d^3r
 +\tfrac12\int \rho V_H[\rho]\,d^3r
 +\int u\,\epsilon_{\rm xc}[u]\,d^3r
 + E_{\rm ion}.
$$

`internal_energy_Ry` 对应以上五项之和，依次为 `band_Ry`、`double_counting_Ry`、`hartree_Ry`、`xc_Ry` 和 `ewald_Ry`。`energy_Ry` 与 `free_energy_Ry` 均为内能加 `smearing_Ry`，对照 ABACUS 的 `E_KohnSham`。FD 下该修正为 $-TS$，另有 `entropy_kB`。固定占据的修正为零，`fermi_Ry` 取最高占据本征值。只比较收敛后的能量。标量 `coefficients` 的轴为 `(k, AO, band)`，`eigenvalues_Ry` 和 `occupations` 的轴为 `(k, band)`。占据数未乘 `weights`。`density` 是最后一次输出密度，单位为电子数/Bohr³，格矢按行、原子位置用笛卡尔坐标，长度以 Bohr 计。

共线时 `coefficients`、`eigenvalues_Ry` 和 `occupations` 在最前面增加自旋轴，上、下依次为 0、1。`spin_density` 形状为 `(2,nx,ny,nz)`，`density` 仍为总价密度。`magnetization` 和 `absolute_magnetization` 分别为磁化密度及其绝对值的积分，单位为每胞 $\mu_B$。总能中的能带和 XC 势扣除按自旋求和。`fermi_Ry` 在固定非零磁矩下是两个值，其余情况为标量。

## HF 和杂化泛函

安装本分支的 [pylri](../pybind11/README.md)，在 `INPUT` 里设置 `dft_functional hf`、`pbe0` 或 `hse`。默认用 LibRI。装有 [LibGDLA](../pybind11/LIBGDLA.md) 时可设 `run_scf(..., exx_backend="gdla")` 或 `--exx-backend gdla`。`device="cuda"` 控制 Gint，pylri 也编入 CUDA 时同时启用 GPU 交换。

启用 `symmetry 1` 时，SCF 只求解不可约 $k$ 点，对格点密度和 AO 密度矩阵做群平均。另设 `exx_symmetry_realspace 1` 或传入 `--exx-symmetry-realspace` 可让原生收缩只计算实空间代表块。见[恢复公式和两种后端的计时](SYMMETRY.md#实空间交换约化)。

`run_scf(..., forces=True, low_rank_exchange="force")` 或 `--forces --low-rank-exchange force` 让普通 AO 在收敛后用[密度因子求交换力](../ri/README.md#低秩-ri-交换)，SCF 仍用选定的原生后端。两步共用一次几何拟合。默认 `off` 保持原有算法，SA 的 `ri` 和 `ri-aux` 求力一直使用同一个低秩收缩。

如需在每轮 SCF 也用密度因子，选 `--low-rank-exchange all`。配合 `--symmetry-exchange ao` 时，作用遍历全部源 $k$，启用对称性时只计算代表点的输出。实空间交换块筛选仅对原生后端生效。配合 `--symmetry-exchange ri` 时，先分解 SA 重数块，再按动量对轨道分工并回投。该组合要求标量 SA 和 Γ 中心网格。低秩矩阵作用使用 CPU，暂不能与 `matrix`、`auto` 或 `ri-aux` 同时选择。

[RI 积分](../ri/integrals.py)在首次对角化前拟合一次，按第一原子分给各 MPI 进程。HF 使用全交换，PBE0 的 `exx_fock_alpha` 和 HSE 的 `exx_erfc_alpha` 默认均为 0.25，`exx_erfc_omega` 默认 0.11 Bohr$^{-1}$。全程使用同一自洽循环，混合格点密度和交换矩阵。`scf_thr` 同时约束归一化电荷残差和最大交换矩阵元变化（Ry）。目前不采用外循环或增量交换。局域部分不包含已计入精确交换的部分，HF 的局域 XC 为零。

[交换矩阵](src/exchange.py)需要完整的均匀 Gamma 或半步偏移直积网格。半步偏移轴的密度矩阵反周期，实空间周期取两倍。Spencer 截断半径仍由实际 $k$ 点数决定。输入单自旋密度，闭壳层先除以二。用 $K[P]$ 表示含负号及混合比例的交换算符，所有迹包含 $k$ 权重和自旋求和。在前述内能中另加

$$
-\mathrm{Tr}(P_{\rm out}K_{\rm in})+\tfrac12\mathrm{Tr}(P_{\rm out}K[P_{\rm out}]).
$$

前一项计入 `double_counting_Ry`，后一项为 `exx_Ry`。`xc_Ry` 只含局域部分，`project_vxc=True` 的投影包含交换算符。旋量的四个 Pauli 分量分别收缩，复数实空间密度拆成实部和虚部。解析力还包含固定密度矩阵下 $C,V$ 的显式导数。HF 和 HSE 的闭壳层 Gamma 中心网格可以传给现有 LR 路径。DFPT 仍只支持 LDA 和 PBE。

`.venv/bin/python -m dft.test.verify_scf --abacus /path/to/abacus --hybrid --forces --work build/dft-hybrid` 增加三种泛函的拉伸 H₂ 回归。三点 HF、HSE 和单点 PBE0 的总能最大误差分别为 $2.76\times10^{-8}$、$2.76\times10^{-8}$ 和 $3.65\times10^{-7}$ Ry。另有 [HSE 力的自由能差分](test/test_exchange.py)。

## 旋量和自旋轨道耦合

[Si SOC 算例](examples/si-soc)使用子模块随附的全相对论 ONCV 赝势和 DZP 轨道。即使只有 $\Gamma$ 点，旋量路径也保留复数矩阵。

```bash
.venv/bin/python -m dft dft/examples/si-soc --forces --output si-soc.npz
```

| `INPUT` 选项 | 计算方式 |
|---|---|
| `nspin 4`、`noncolin 1` | 标量赝势，允许任意方向的磁矩 |
| `nspin 4`、`lspinorb 1` | 全相对论投影子，仅更新 $m_z$ |
| `nspin 4`、`lspinorb 1`、`noncolin 1` | SOC 和三个磁化分量同时自洽 |

`lspinorb 1` 要求至少一种元素使用全相对论 UPF，支持 `soc_lambda 1`。`STRU` 中原子磁矩可写成 `mag mx my mz`、`mag M angle1 θ angle2 φ`（角度制）或沿 $z$ 的标量，缺省使用该元素的磁矩。`nupdown` 只适用于共线计算。每个旋量态最多占据一个电子，所有 $k$ 点共享费米能。`coefficients` 轴为 `(k, spin, AO, band)`，`eigenvalues_Ry`、`occupations` 和可选的 `vxc_Ry` 均为 `(k, band)`。`density` 是价电荷密度，`magnetization_density` 按 $(x,y,z)$ 排列。`magnetization` 为每胞磁矩向量，`absolute_magnetization` 是磁化密度模长的积分。

[旋量投影子](../ao/README.md#全相对论投影子)产生非局域 SOC。令 $P_{st}$ 是含占据数和 $k$ 权重的旋量密度矩阵的自旋块。[格点收缩](src/density.py)使用四个厄米矩阵

$$
(P_0,P_x,P_y,P_z) =
(P_{\uparrow\uparrow}+P_{\downarrow\downarrow},
P_{\uparrow\downarrow}+P_{\downarrow\uparrow},
i(P_{\uparrow\downarrow}-P_{\downarrow\uparrow}),
P_{\uparrow\uparrow}-P_{\downarrow\downarrow}).
$$

它们分别给出 $\rho,m_x,m_y,m_z$，沿用实数 Gint。在[局域自旋坐标系](../xc/fields.py)里用 $\rho_\pm=(\rho+\rho_c\pm|\mathbf m|)/2$ 求共线 XC，再旋回 $V_0=(v_++v_-)/2$、$\mathbf B=(v_+-v_-)\hat{\mathbf m}/2$。`gga_grad 1` 使用局域模长。默认 `gga_grad 0` 在初始磁矩共线时按初始轴投影的符号同步调整模长和方向，以保持跨磁畴的梯度标签。暂不支持 `gga_grad 2`。

局域矩阵为 $(V_{\rm ion,loc}+V_H+V_0)I+\mathbf B\cdot\boldsymbol\sigma$。总能的势扣除项为 $-\int [\rho'(V_H+V_0)+\mathbf m'\cdot\mathbf B]$。求力时 `fvl` 逐分量收缩对应场和 $P_a$，局域离子势只耦合 $\rho$，芯修正只耦合 $V_0$。

## 基态解析力

在 `INPUT` 写 `cal_force 1`，也可以用 `run_scf(case, forces=True)` 或命令行 `--forces` 覆盖输入。收敛后 `forces_Ry_per_bohr` 按 `STRU` 原子顺序返回形状为 `(nat, 3)` 的笛卡尔力，保留有限网格引起的净力。`forces=False` 或 `--no-forces` 可关闭。未收敛时没有力字段。需要与 ABACUS 打印值对比时，用 `F - F.mean(axis=0)`。较粗的网格可能产生显著漂移，应先检查网格和基组收敛。

[基态力](src/forces.py)使用最后一轮的本征态、占据、局域势和密度矩阵。令 $W_{ks}=w_k C_{ks} f_{ks}\epsilon_{ks} C_{ks}^\dagger$，对任意原子坐标的导数记作 $\partial$。展宽时取固定电子数下的自由能导数，占据变化与展宽修正的导数相消。

$$
F = \sum_{ks}\mathrm{Re}\,\mathrm{Tr}
[W_{ks}\partial S_k-P_{ks}\partial(T_k+V_{{\rm nl},k})]
+\sum_s F_{\rm AO}[V_{{\rm eff},s},P_s]
-\int \rho\,\partial V_{\rm ion,loc}
-\int \bar V_{\rm xc}\,\partial\rho_c
-\partial E_{\rm ion}
-\left.\partial E_{\rm x}^{\rm exact}\right|_{P}.
$$

[双中心收缩](../ao/two_center.py)同时移动 AO 和非局域投影子，逐原子对累加相反的力。[`ao.fvl`](../ao/grid.py) 只负责固定局域场时两端 AO 的导数，复用计算密度时打包的实空间矩阵。局域离子势的显式导数由 `LocalIonicPotential.force` 计算，NLCC 用自旋平均 XC 势，离子间力用 Ewald 求和。格点力在各 MPI 进程的局部网格计算后归约，双中心项与 Ewald 力在 rank 0 计算后广播。

最后一项包含所选泛函的精确交换比例，纯半局域泛函取零。标量体系启用[对称适应基积分](SYMMETRY.md#收敛后的解析力)后，格点基组力可用代表点求和，`ri` 和 `ri-aux` 在初次拟合时保留导数用于交换力。

[对照脚本](test/verify_scf.py)加 `--forces --work build/dft-forces` 会将 Si 移离对称位置，再按 ABACUS 的输出约定扣除平均力。含 `--spin` 和 `--nlcc-pp-orb` 的七个算例在单进程和 2 个 MPI 进程各 2 线程下最大分量差为 $3.33\times10^{-6}$ eV/Å。[展宽 Si 测试](test/test_scf.py)直接用重新自洽的自由能中心差分核对未减漂移的原子力。

## 并行边界

[`GridDomain`](../periodic/domain.py) 按实空间 $x$、倒空间 $y$ 切分，MPI 进程数不超过 $\min(n_x,n_y)$。每个进程只积分自己的格点，归约 AO 势矩阵后按 $k$ 点轮转分配 SciPy 对角化。OpenMP 用于原生积分。`--device cuda` 使用 CUDA Gint 计算势矩阵、密度和局域场的 AO 基组力，FFT、Libxc、双中心积分和对角化仍在 CPU。多进程按节点本地 rank 和可见设备数选卡。

双中心矩阵和离子能由 rank 0 计算并广播。各进程保留所有求解点的稠密 AO 矩阵与本征矢，收敛或达到迭代上限后还会恢复完整网格的波函数并汇集密度。大体系的内存限制见[并行与对称性](ROADMAP.md#减少计算量和内存)。

## 数值对照

[验证脚本](test/verify_scf.py)从相同输入独立运行两个程序。第一次用单进程生成 ABACUS 参考，再在 MPI 或 GPU 下读取同一份参考。脚本还检查 $k$ 点和权重、$C^\dagger S C=I$、电子数和双方收敛状态。

```bash
.venv/bin/python -m dft.test.verify_scf --abacus /path/to/abacus
mpiexec -n 2 .venv/bin/python -m dft.test.verify_scf --reuse
mpiexec -n 4 .venv/bin/python -m dft.test.verify_scf --reuse --device cuda
```

下表为 `scf_thr 1e-10` 下相对 ABACUS v3.11.0-beta13 的绝对误差。本征值和密度分别取所有 $k$ 点与能带、所有格点的最大值。

| 体系 | 采样 | SCF 步数 | 总能差 (Ry) | 本征值差 (Ry) | 密度差 (电子数/Bohr³) |
|---|---|---:|---:|---:|---:|
| H₂，LDA | 3 个 Direct 点 | 5 | 2.62e-8 | 4.01e-10 | 1.00e-12 |
| H₂O，PBE | $\Gamma$ | 18 | 2.55e-6 | 2.86e-7 | 5.83e-8 |
| Si，PBE | MP $2\times2\times2$ | 9 | 1.70e-6 | 2.94e-7 | 3.23e-10 |

另加 `--nlcc-pp-orb /path/to/abacus-develop/tests/PP_ORB` 可测试带 NLCC 的 Si 和金属 Al（27 个 $k$ 点、FD 展宽 0.025 Ry）。首次运行指定新的 `--work`，复跑时给出相同路径。Al 的自由能、费米能、占据数最大绝对误差分别为 7.88e-7 Ry、2.59e-7 Ry、5.08e-9。

加 `--spin` 可同时验收 H₃（LDA，固定 $1\,\mu_B$）和氢原胞（PBE，FD 展宽 0.075 Ry，固定 $0.6\,\mu_B$）。两例自由能误差分别为 1.65e-8 和 9.74e-8 Ry。全部七组测试在 CPU 单进程、2 个 MPI 进程各 2 线程，以及 Fisherd 单张 RTX 3090 上的单进程和 4 个 MPI 进程各 12 线程均通过。此处验证数值一致性，未测加速比。

加 `--soc --forces` 可核对沿 $y$ 轴磁化的 H₃、$\Gamma$ 点 Si 和偏离对称位置的多 $k$ 点 Si。再指定 `--nlcc-pp-orb` 会加入全相对论且含芯修正的 `Si_dojo_soc.upf`。三组 SOC Si 相对 ABACUS 的最大本征值差为 $3.02\times10^{-7}$ Ry，最大力分量差为 $7.95\times10^{-8}$ eV/Å。对全部 11 个算例，单进程 CPU 从日志恢复平均漂移后，原始力最大分量差为 $3.46\times10^{-6}$ eV/Å。扣除平均漂移的对照在 CPU 单进程、2 个 MPI 进程各 2 线程和 Fisherd RTX 3090 的单进程、4 个 MPI 进程各 12 线程均通过。DZP 算例的 $\Gamma$ 点价带劈裂为 43.43 meV。[旋量单元测试](test/test_spinor.py)另检查 $j$ 投影算符、XC 能量导数、Kramers 简并和无 SOC 时磁矩旋转的不变性。

[内存接口回归](test/test_memory.py)另检查闭壳层极限、两个自旋窗口不等的有限 $q$ 响应、XC 核和位移后重新自洽的中心差分。

Si 使用很小的 SZ 基组。同一组输入改为 $\Gamma$ 中心的 $2\times2\times2$ 网格时，固定占据下 80 步仍未收敛，最后的归一化密度残差约 0.10。不同网格的能带排序和占据需要重新检查。算例用于回归，实际计算应另外检查基组、网格、$k$ 点与占据收敛。

### 长程修正与自定义 RSH

`dft_functional rsh` 使用可调的 LC-ωPBE 局域补偿项。设 `exx_fock_alpha` 为 $a$、`exx_erfc_alpha` 为 $b$、`exx_erfc_omega` 为 $\omega$（Bohr$^{-1}$）。精确交换作用为 $[a+b\,\mathrm{erfc}(\omega r)]/r$。长程比例 $a$ 和短程比例 $a+b$ 都应在 $[0,1]$。例如 $a=1,b=-0.8$ 表示长程 100%、短程 20%。RI 先组合两项再拟合，使用此仓库锁定的 pyabacus-int 重建 RI 扩展。

| INPUT 名称 | $a$ | $b$ | $\omega$ | Libxc ID |
| --- | ---: | ---: | ---: | ---: |
| rsh / lc_wpbe | 1 | -1 | 0.4 | 478 |
| lrc_wpbe | 1 | -1 | 0.3 | 473 |
| lrc_wpbeh | 1 | -0.8 | 0.2 | 465 |
| cam_pbeh | 0.2 | 0.8 | 0.7 | 681 |
| lc_pbe | 1 | -1 | 0.33 | 637 |

`lc_pbe` 按 ABACUS 的 LC-PBEOP 约定仅允许调整 $\omega$。SCF 输出保留两个带符号的系数及实际使用的 RI 设置，传入 LR 可恢复相同的核。纯长程模型（$a>0$ 且 $a+b=0$）默认用 `exx_cs_inv_thr 1e-6` 去掉病态的拟合方向，显式输入可覆盖。轨道移动时应避免本征值穿过截断阈值。所有泛函继续使用密度与交换矩阵联合混合的单层 SCF。
