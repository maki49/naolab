# 给定 $q$ 的 LCAO DFPT

从一次收敛的原胞 SCF 出发，计算一个或多个声子波矢上的笛卡尔电子–声子顶角、谐振动力学矩阵和按模归一化的耦合。电子响应使用原胞复 Bloch 轨道，力常数使用同一份一阶电子响应。入口为 `python -m dfpt.run`。[驱动](src/run.py)

## 从内存读取基态

[`GroundState.from_scf(state)`](src/ground.py) 直接接收 [DFT 自洽结果](../dft/README.md#内存接口)，再调用 `calculate(ground, q)` 或 `WaveVector(ground, q).solve(atom, axis)`。支持绝缘体（`smearing_method fixed`）以及金属分数占据展宽（`gauss`、`fd`、`mp`、`mp2`、`mv`），需提供完整有限 NAO 基组的全部能带（`nbands = nao`，旋量时为 `2 * nao`）。

内存入口和 naolab SCF 的 NPZ 文件支持标量、共线和非磁旋量的 LDA、PBE 与 PBEsol（闭壳层绝缘体另支持 PBE0）。金属态的一阶密度矩阵 $\delta P$ 与能量加权密度矩阵 $\delta W$ 由广义本征问题的 Loewner Fréchet 导数直接给出（含等能极点处的占据导数 $f'(\varepsilon)$ 极限）；在 $\mathbf{q}=\mathbf{0}$ 处联立求解保持总电子数守恒的化学势平移 $\delta\mu$（无磁矩约束的共线金属同时保留自旋通道间的电荷转移 $\delta N_{e\sigma}$）。除固定平衡轨道顶角 `D_Ry_per_bohr` / `g_Ry` 外，输出同时给出含单侧移动轨道与重叠导数的完整 NAO Pulay 电声顶角 `D_pulay_Ry_per_bohr` / `g_pulay_Ry` 及化学势导数 `dmu_Ry_per_bohr` / `dmu_mode_Ry`。[`dfpt.epc`](src/epc.py)（命令行 `python -m dfpt.epc`）进一步从一组 $q$ 点的响应结果计算 Allen 双 $\delta$ 与有限温单 $\delta$ 声子线宽、Eliashberg 谱 $\alpha^2F(\omega)$、$\lambda$、$\omega_{\log}$、$\omega_{\mathrm{rms}}$、Allen–Dynes $T_c$ 并写出 `IsoME.jl` 可直接读取的 `alpha2f.dat`。超胞力响应分阶段流式收缩位移后的超胞电荷密度矩阵与能量加权密度矩阵，避免在大超胞上同时常驻多份完整超胞 AO 矩阵。共线时每个自旋通道独立投影 Sternheimer 方程，两组 $\delta P$ 联立求解，通过总电荷的 Hartree 响应和纵向 XC 核耦合。若 UPF 含 NLCC，屏蔽势的已知项包含芯电荷位移，力中也包含刚性芯对 XC 能的导数。共线时 `D_Ry_per_bohr` 形状为 `(atom,3,spin,k,m,n)`，`g_Ry` 为 `(mode,spin,k,m,n)`，标量和旋量情形均省略自旋轴。动力学矩阵由所有自旋分量的力共同决定。

基态重建、`WaveVector` 和二阶有限位移的局域势投影共用 [原胞格点积分](../ao/README.md#有限动量的原胞积分)。$k$ 求和在格点收缩前完成，反向投影在积分后恢复各个 $k+q,k$ 块。完整 Bloch AO 数组仅在[测试](../ao/test/sampled.py)中采样。局域格点积分不展开超胞，交换、力常数差分和二阶位移 SCF 仍沿用各自的周期。

每个代表 $q$ 首次求解时按格点块生成梯度，一次遍历得到所有原子和方向的基组移动密度。对厄米基态密度矩阵，交换两端并把 $k+q$ 重标为 $k$ 后，两个导数项合为实空间密度矩阵实部的两倍，乘上移动原子像的 $q$ 相位。`cal_gint_dvlocal` 给出固定基态势下的 ket 空间导数，取负并折叠到各 $k$ 后供所有 $q$ 复用。实数 GMRES 的格点收缩只算实部，最终残差仍用复数密度和局域势投影检查。

## 晶体对称性与多个波矢

在 MPI 下，`calculate_many` 和 `calculate` 默认由 `MPI.COMM_WORLD` 集体调用。每批每个进程至多求解一个独立的 $q$ 星，负责恢复该星的全部成员。所有进程按相同顺序消费结果，命令行只由进程 0 写文件。若要在单个进程上独立调用，传入 `comm=MPI.COMM_SELF`。基态仍在各进程上重建，单个 $q$ 星内部的线性响应使用本地计算和 OpenMP。使用 MPI 时宜让进程数不超过独立 $q$ 星数。

`calculate(ground, q, symmetry=True)` 在单个点使用小群约化。`calculate_many` 先把请求的点按 $q$ 星分组，再按输入顺序逐点返回完整结果。空间群约化需要 spglib 和 `nspin=1`，默认关闭。`--complex-gmres` 可独立关闭实数求解。以下命令将每个点写入 `out/q0.npz`、`out/q1.npz` 等文件。

```bash
printf '[[0,0,0],[0,0.5,0],[0.5,0,0],[0.5,0.5,0]]\n' > q.json
.venv/bin/python -m dfpt.run scf.npz --q-file q.json --symmetry --output out
```

```python
from dfpt.run import calculate_many

for d in calculate_many(ground, points, symmetry=True):
    print(d["q"], d["representative_q"], d["representative_directions"])
```

- [原胞约化](src/symmetry.py)沿用 SCF 中同时保持结构、电子网格和 FFT 网格的幺正操作，并检查占据投影。每个星优先选择对角相容超胞小、独立方向少的代表。其小群旋转原子和笛卡尔方向，允许一个方向映到多个分量的线性组合。重建顶角时用实际全带系数分别变换 $k+q$ 和 $k$ 两端。简并空间和单带相位均保留原始规范。
- [诱导交换](src/exchange.py)只使用将单个扰动映回自身乘相位、且保持所用超胞和剩余 Born–von Kármán 周期的操作。先把 Krylov 输入投影到对应子空间，再让 LibRI 收缩独立输出块。实数路径还可用转置。收敛后用全部输出块检查原方程，超差时从当前解继续修正。仅使用 `--symmetry` 时，显式交换积分导数沿用完整收缩。
- [力常数](src/phonons.py)在存在相位为 $-1$ 的原胞平移，或有操作同时反转位移和响应矩阵时，从正向力恢复负向力。其余方向显式求两次力。`max_cells` 限制直接求力时构造的超胞体积。
- `representative_q`、`representative_directions` 和 `force_supercell` 记录实际求解的波矢、从零编号的 $3\kappa+\alpha$ 和求力周期。`iterations` 对未直接求解的方向填零。重建方向的三组残差记录参与重建的代表响应中各项的最大值。每个点重新检查力常数厄米性，在 $\Gamma$ 施加所选的声学求和规则，然后进行声子对角化及按模投影。

### 显式导数约化

`calculate(ground, q, symmetry_derivatives=True)` 或 `--symmetry-derivatives` 启用标量波矢星、方向和显式导数约化。默认关闭。只需要 spglib 提供空间群，可与下面的 SA 屏蔽选项独立使用。

- [原胞格点](../symbasis/derivatives.py)在 $q$ 小群的代表点上同时收缩移动基组密度导数和局域势 ket 梯度。还原前者要带位移的跨胞相位，后者在拼装 $k+q,k$ 两条腿时才按原子取列。若势在网格上不满足对称性，ket 梯度单独回到完整网格。
- [显式交换](src/exchange.py)复用相容超胞的 RI 拟合。先给原胞梯度乘 $e^{2\pi i q\cdot R}u_J-u_I$，再用只让位移向量乘以一个相位的操作约化有序 $(k,\ell)$ 对。输出两端分别按 $k+q$ 和 $k$ 旋转，外腿扣除方式保持不变。这个收缩使用占据轨道因子，`--low-rank-exchange` 仍可单独指定诱导交换的算法。
- [位移后的力](src/phonons.py)只使用保持实余弦位移、折叠网格和实际密度切向量的子群。按代表格点和有向原子对计算移动基组力及交换力。位移变号的操作只用于恢复另一侧力。力常数仍沿 DFPT 切向量差分，保留相容超胞。

结果中 `derivative_grid_points` 是代表 $q$ 的移动基组密度导数实际收缩的格点数。使用原胞交换导数时，`derivative_k_pairs` 依照 `representative_directions` 的顺序给出各方向有序动量对的轨道数，完整计数为 $N_k^2$。相关[回归测试](test/test_symbasis.py)覆盖区边界、复数 $q$ 和与 SA 屏蔽联用的情形。

### 在位移小表示内求解屏蔽

`calculate(ground, q, symmetry_basis=True)` 或 `--symmetry-basis` 同时启用上述波矢、方向约化，需要标量闭壳层、spglib 和带小表示支持的 stateid。默认仍用原 AO 方程。单独指定 `--symmetry` 仍使用原实空间交换块约化。

[屏蔽求解](src/adapted.py)保留完整的已知响应，在占据到空带、空带到占据两个方向组成的电子空间内求修正。对每个小表示先找出请求的位移在伙伴空间内的独立组合，多个源共用同一个复数 GMRES 算符。即使 $2q$ 是倒格矢，单个小表示也可能采用复规范。最后逐方向验证完整 AO 方程，必要时从当前解继续全空间复数 GMRES。力常数和顶角仍由原有流程生成。

`WaveVector(ground, q, symmetry_basis=True).solve_many([(0, 0), (1, 2)])` 可以共享同一批源项。输出中的 `response_irreps`、`response_block_sizes`、`response_block_rhs` 和 `response_block_iterations` 按代表 $q$ 的小表示记录编号、约化维数、独立右端数和实际 GMRES 步数。`response_refinements` 按代表方向记录全空间续解步数。每个方向的 `iterations` 包含其参与块的共享步数，统计总工作量时只对各块和续解步数分别求和，并且每个 $q$ 星只计一次。

### 为 GMRES 预备格点与交换积分

在 `calculate`、`calculate_many` 或 `WaveVector` 中任选以下非 AO 模式即启用上述分块。格点和交换可分别启用。命令行将参数名的下划线换为连字符。

| 参数 | 默认 | 可选模式 |
|---|---|---|
| `symmetry_grid` | `ao` | `table` 缓存每个伙伴的代表格点密度表，`orbitals` 只采样轨道，`auto` 按上述顺序尝试，预算不足用 AO |
| `symmetry_exchange` | `ao` | 杂化泛函用 `matrix` 缓存当前小表示的交换矩阵，或用 [`ri` 或 `ri-aux`](../symbasis/README.md) 逐次收缩两支带对。`auto` 在内存不足时用 AO |
| `symmetry_memory_mib` | `1024` | 每进程积分缓存预算，含 RI 半变换、投影所用带对列、格点采样和缓存表，不限制进程总内存 |

每个表示只保留当前块的积分，输出 `symmetry_grid` 和 `symmetry_exchange` 按 `response_irreps` 的顺序记录实际模式。强制模式放不下时抛出 `MemoryError`。构造投影交换时直接读取已筛选的 $C,V$ 的首个原胞行，重排胞索引，计入 $ov$、$vo$ 之间的两项交叉作用。格点模式仍在完整 FFT 网格上应用 Hartree 和 XC 核。两种缓存只用于迭代。源项由 `symmetry_derivatives` 独立控制，最终完整残差检查仍走 AO。

## 闭壳层 PBE0 和固定比例 DDH

全局 DDH 用 `dft_functional pbe0` 和 `exx_fock_alpha` 指定。原胞、位移、响应和[有限动量 LR](../lr-mbpt/FINITE_Q_TDA.md)沿用同一个 $\alpha$。支持 `nspin 1`、Γ 中心完整等权直积电子网格。需要 [ModuleRI 和 pylri](../pybind11/README.md)。没有介电常数迭代、$\partial\alpha/\partial u$ 或屏蔽型 HSE 响应。

`GroundState.from_scf(state, low_rank_exchange="force")`、`GroundState(case, low_rank_exchange="force")` 或命令行 `--low-rank-exchange force` 对相容超胞中的正负位移求力使用[带符号的密度因子](../ri/README.md#低秩-ri-交换)，保留 $P\pm h\delta P$ 的负特征值。默认 `off` 保持原有算法。

`all` 还对基态回放、固定密度显式导数和诱导交换使用低秩矩阵作用。显式项分别求导两端三中心顶点和中间的库仑矩阵。GMRES 的试探密度允许非厄米，采用有向分解。诱导交换直接收缩原胞的 $(k+q,k)$ 密度块，复用相容超胞中第一个原胞的 RI 积分。显式导数和位移求力仍使用相容超胞。原生 LibRI 的实空间独立块筛选只在使用原生收缩时生效。若同时指定 SA 投影交换，表示内迭代沿用所选的投影算符，显式项和完整残差用低秩路径。大超胞建议先比较 `force`，因为 `all` 需要保存超胞的半变换和 $V(q)$。

`WaveVector` 和 `calculate_many` 默认继承基态选项，也可用同名关键字覆盖本次响应。二阶有限位移的每次 SCF 继承基态选项，命令行 `python -m dfpt.second_order` 可选 `--low-rank-exchange all`。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dft dfpt/examples/h2-ddh --output h2-ddh.npz
.venv/bin/python -m dfpt.run h2-ddh.npz --q 1/3 0 0 --force-step 2e-5 --output q-ddh.npz
.venv/bin/python -m dfpt.run h2-ddh.npz --q 1/3 0 0 --symmetry-grid table --symmetry-exchange matrix --output q-sa.npz
.venv/bin/python -m lr.finite_q h2-ddh.npz --q 1/3 0 0 --kernel pbe0 --output lr-ddh.npz
```

设 $P$ 是自旋求和的 AO 密度矩阵，$K$ 含负号和 Ry 换算。基态重建加入 $F=\alpha K[P/2]$。局域核是 $(1-\alpha)f_x^{\rm PBE}+f_c^{\rm PBE}$。在[响应方程](src/response.py)中，已知项含 $\alpha (\partial_R K)[P/2]$，每次 GMRES 矩阵作用均加入 $\alpha K[\delta P/2]$。非局域响应进入 `D`，`field` 仅表示局域势。

[交换模块](src/exchange.py)只显式展开 $q$ 的对角周期，保留剩余超胞 $k$ 网格及完整电子网格的 Spencer 截断体积。一般复算符分别收缩实部与虚部，保留 $k+q,k$ 有向块。对闭壳层混合泛函的静态扰动，若 $2q$ 是倒格矢，$\delta P(-k)=\delta P(k)^*$。默认对 $k$ 轴做酉 Fourier 变换，在实空间用实数 GMRES，每步只做一次实数交换收缩。解码后检查未投影的复方程残差，超差时用复数 GMRES 续解。`WaveVector(ground, q, real_gmres=False)` 可强制走复数路径。每个扰动内部缓存最近一次算符作用，复用相同输入的残差检查和最终诱导交换。

固定 $P$ 时记 RI 作用为 $K(C,V)$，$C$ 为拟合系数，$V$ 为辅助基度量。利用对 $C$ 的二次性和对 $V$ 的线性，有

$$
\partial_R K = \tfrac12 [K(C+\partial_R C,V)-K(C-\partial_R C,V)] + K(C,\partial_R V).
$$

这里使用解析的相对位移导数，等式不涉及数值差分步长。力常数仍沿 $(R,P,W)$ 的响应方向差分，包含两自旋的显式 RI 交换力。拟合系数、度量与各自的梯度筛选阈值均由基态传入。检验导数时建议关闭筛选，另检查有限步长是否跨过 PBE 梯度截断。

固定平衡轨道的顶角采用有限 NAO 子空间中的投影算符 $\Phi S^{-1}F S^{-1}\Phi^\dagger$，$\Phi$ 的列为移动 AO。求解广义本征方程时使用完整的 $\delta F$。输出顶角时减去两侧外部轨道的移动，即 $\delta\Phi^\dagger\Phi S^{-1}F+F S^{-1}\Phi^\dagger\delta\Phi$。此定义只用基组内的交换矩阵，基组外分量需要通过基组收敛测试评估。

在 H₂ 上用 $\alpha=0.32$、$q=(1/3,0,0)$，对六个位移方向分别跑两次原生三胞 SCF。`--ddh` 需要可输出 `vexxk_nao.txt` 的 ABACUS。把分子整体沿键平移半个 FFT 格距，避开键中心格点在正负位移间切换 $|\nabla\rho|^2=10^{-10}$ 的分段判据。步长 $5\times10^{-4}$ Bohr 下，固定轨道顶角、力常数和简并组耦合范数的最大差分别为 $6.84\times10^{-8}$ Ry/Bohr、$9.31\times10^{-8}$ Ry/Bohr² 和 $1.13\times10^{-8}$ Ry。[原生验收](test/verify_h2.py)直接读取位移后的交换矩阵，用双中心重叠投影到平衡轨道。另在原位置用 $2\times10^{-5}$ Bohr 检查 Γ 点响应。

```bash
.venv/bin/python -m unittest dfpt.test.test_hybrid
.venv/bin/python -m dfpt.test.verify_h2 --ddh --abacus /path/to/abacus \
    --pp-orb tests/PP_ORB --work build/dfpt-h2-ddh
```

## 非磁 SOC

从仓库根目录运行[全相对论 Si 算例](examples/si-soc)。它使用 $3\times1\times1$ 完整 $k$ 网格、26 个空间轨道和 52 条旋量带，其中 8 条占据。已有的 [DFT Γ 点示例](../dft/examples/si-soc) 只求了 16 条带，不能直接用于全带 DFPT。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dft dfpt/examples/si-soc --output si-soc.npz
.venv/bin/python -m dfpt.run si-soc.npz --q 1/3 0 0 --output si-soc-q3.npz
```

- [基态](src/ground.py)要求 `nspin 4`、`nbands` 等于空间轨道数的两倍，每条带占据 0 或 1。使用完整的时间反演对称网格，$k$、$-k$ 和 $k+q$ 的权重相同。程序检查局域磁化密度（如有）和占据态密度矩阵的时间反演关系。磁性旋量和破坏时间反演的采样不在支持范围内。
- [双中心位移导数](../ao/README.md#全相对论投影子)保留全相对论投影子耦合的非对角自旋块。[Sternheimer 求解器](src/response.py) 把两个旋量分量作为一套广义本征问题，$\delta P,\delta W$ 的两个矩阵轴均按 `(spin, AO)` 排列。超胞力的相应轴为 `(spin, cell, AO)`。
- 实静态位移保持时间反演，局域磁化响应为零。对 $\delta P$ 求自旋迹，加上轨道随动项得到 $\delta n$。Hartree 只用价电荷，单通道 XC 核作用于 $\delta n+\delta n_{\rm core}$，PBE 保留有限 $q$ 的梯度项。标量局域势进入两个自旋对角块。非局域扰动和[力响应](src/phonons.py)仍使用完整旋量矩阵。
- 输出 `nspin=4`，`D_Ry_per_bohr` 和 `g_Ry` 的形状分别为 `(2,3,3,52,52)` 和 `(6,3,52,52)`。与 [GW–BSE 和 STE](../ste/README.md#从-tda-和-dfpt-开始) 联算时，使用 `run_scf("dfpt/examples/si-soc", project_vxc=True)` 的同一份结果，保证简并带的规范一致。

## 输入与运行

从 naolab 根目录运行。先按 [积分库安装说明](../ao/README.md#安装) 配置环境，并安装 [Libxc](../xc/README.md)。ABACUS 文件入口的基态使用标量、闭壳层、绝缘、总电荷为零的 Slater/PZ LDA、PBE 或 PBE0，以及无 NLCC 的数值型模守恒 UPF2。设置 `out_wfc_lcao 1`、`nbands = nao`，使用默认的输出布局。STRU 提供质量、晶格及原子位置，INPUT.info 指定轨道和赝势目录。使用完整 $k$ 网格，每个 $k$ 都要有同权的 $k+q$ 伙伴。多 $k$ 点基态设 `symmetry -1`。$q$ 的三个分量是倒格矢分数坐标。可用 `--libxc` 指定动态库。[基态读取与一致性检查](src/ground.py)

对已有基态目录 `scf` 执行

```bash
.venv/bin/python -m dfpt.run scf --q 1/3 0 0 --output h2-q3.npz
```

仓库中的周期 H₂ 算例使用 2 个 1s 轨道、3 个 $k$ 点和 $36^3$ 网格。H–H 键长已在该固定晶胞和基组内按原生力优化。下面的命令在新目录中运行原胞 SCF、DFPT 以及独立的超胞有限位移验收，生成 `q-third.npz`。将 `/path/to/abacus` 换成支持 LCAO 的原生可执行文件。轨道和赝势来自[仓库测试数据](../tests/README.md)。[算例输入](examples/h2/INPUT) · [参考计算](test/verify_h2.py)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dfpt.test.verify_h2 \
    --abacus /path/to/abacus --pp-orb tests/PP_ORB \
    --work build/dfpt-h2
.venv/bin/python -m unittest dfpt.test.test_response
```

## 计算与输出

| 步骤 | 实现 |
| --- | --- |
| 原胞基态 | Gint 对原始轨道做格点插值。双中心表使用单独的径向函数副本构造 $S,T$ 和轨道–KB 重叠。重建密度、局域势和 $H$，检查 $C^\dagger S C$ 和 $HC-SC\varepsilon$。[基态](src/ground.py) · [双中心 Bloch 和](../ao/two_center.py) |
| 每个原子、每个笛卡尔方向 | 移动轨道和投影子导数给出 $H^{(1)},S^{(1)}$ 中的显式项。在完整广义本征基的空带空间分别解正向和伴随 Sternheimer 方程，由两端投影及占据子空间度量项重建 $\delta P,\delta W$。GMRES 求解线性化屏蔽自洽方程。[一阶方程](src/response.py) · [响应求解器](../linalg/README.md) |
| 固定平衡轨道顶角 | `WaveVector.response_potential` 在自洽及最终投影中共用。对 $e^{-i\mathbf q\cdot\mathbf r}\delta n$ 做 FFT，以 $8\pi/\lvert\mathbf G+\mathbf q\rvert^2$ 求解 Ry 单位的 Hartree 响应。拼合 XC、局域和非局域赝势后计算 $D=C_{k+q}^\dagger B C_k$。[复格点场](src/fields.py) · [原胞格点投影](../ao/periodic_grid.py) · [算符组装](src/response.py) |
| 力响应与声子 | 在相容超胞内，沿一阶解给定的 $(u,\delta P,\delta W)$ 求正负步长的 KS 力，中心差分得到力常数列。每次评估包括重叠 Pulay、动能、非局域、局域势、轨道梯度、Hartree、XC 和 Ewald 贡献。质量加权后对角化，使用相同的声子本征矢收缩 $D$。[力常数与按模投影](src/phonons.py) |

NPZ 采用零基索引，位移相位为 $e^{2\pi i\mathbf q\cdot\mathbf R}$，$\mathbf R$ 是整数晶胞平移。波函数规范沿用传入的基态 $C$。

| 字段 | 解释 |
| --- | --- |
| `k`、`q`、`k_plus_q[k]` | 分数倒空间坐标、折回的 q 和末态 $k$ 点索引。 |
| `D_Ry_per_bohr[atom,axis,k,m,n]` | 固定平衡基上的屏蔽顶角，末态 $m,k+q$，初态 $n,k$。保留全部能带和笛卡尔分量。 |
| `phi_raw_Ry_per_bohr2[I,J]`、`phi_used_Ry_per_bohr2` | $I=3\kappa+\alpha$ 为受力自由度，$J$ 为位移自由度。保留原始力常数和用于质量加权的矩阵。在 Γ 默认投影掉三维刚性平移，可通过 `--no-gamma-asr` 关闭。 |
| `dynamical_au`、`omega2_au`、`signed_frequency_THz` | 电子质量原子单位的动力学矩阵、角频率平方、带符号的普通频率。负号表示虚频。 |
| `eigenvectors[I,nu]`、`valid_mode[nu]`、`g_Ry[nu,k,m,n]` | 每列是归一化的质量加权本征向量。角频率高于 `--frequency-floor` 的模式输出复数 $g$，其余写入 NaN。简并模按子空间比较。 |
| `iterations`、`sternheimer_residual`、`dm_residual`、`density_residual` | 每个 $J$ 的 GMRES 次数、投影的原始 AO 方程最大残差、密度矩阵与网格密度的自洽残差。 |

首版面向单进程 CPU 的小体系。电子部分按 $k$ 缓存原胞 Bloch AO 及梯度。力部分显式构造相容对角超胞的 AO 密度矩阵，矩阵大小随超胞 AO 数的平方增长。力的数值微分步长由 `--force-step` 控制，默认 $10^{-3}$ Bohr，`--max-cells` 默认 64。移位倒空间壳层的局域赝势形状因子通过当前 pyabacus 的内部函数 `ModuleGint._local_ionic._species_shells` 取得。只取 $D$ 时可直接调用 `WaveVector(GroundState(case), q).solve(atom, axis).D`，半局域泛函的这个入口仅用原胞，PBE0 另需相容超胞的 RI 收缩。当前使用绝热、零宏观电场约定，极性材料 Γ 点的方向依赖 LO–TO 极限需要另行处理。

## 二阶电子–声子矩阵元

`dfpt.second_order.calculate` 和命令行的 `--output` 输出完整的笛卡尔与声子模电子矩阵元，按动量对分块变换，同时保留两份结果。只计算自陷激子时，可将 `FiniteDisplacements` 对象直接传给 [`ste.from_dfpt`](../ste/README.md#二阶激子声子耦合)，在每组位移计算后立即投影，省去这两份电子张量。两条路径都可以[按位移组断点续算](#按位移组断点续算)。

[有限位移模块](src/second_order.py)默认采用 [Dai 与 Giustino，Phys. Rev. B 114, 245106 (2026)](https://doi.org/10.1103/q5sl-wtlp) 的[式 (6)–(9)](https://arxiv.org/pdf/2609.17433#page=3)，可对照作者的 [EPW fdeph](https://gitlab.com/epw/q-e/-/blob/c31d6972761258597f1962484d7fdd57ca713d93/EPW/fdeph/src/fdeph.f90#L765-795)。在超胞内移动原子并重新做自洽，用平衡原胞的 KS 波函数投影局域势之差和移动 KB 投影子之差。电子基保持固定，因而无需匹配不同位移下的能带规范。位移相同的二阶导数用三点差分，混合导数用四个正负组合，包含跨原子和跨晶胞的项。

设 $I=3\kappa+\alpha$，第二个位移固定在原点胞。取归一到 $N$ 个原胞的电子态，$K=k+q+p$，则

$$
D^{(2)}_{IJ}(q,p)_{mnk}
=N\sum_R e^{2\pi i q\cdot R}
\langle mK|\partial_{RI}\partial_{0J}V_{\rm KS}|nk\rangle_{\rm sc},
\qquad
g^{(2)}_{q\nu,p\mu}=\frac12\sum_{IJ}
\frac{e_{I\nu}(q)e_{J\mu}(p)}{\sqrt{2M_I\omega_{q\nu}}\sqrt{2M_J\omega_{p\mu}}}
D^{(2)}_{IJ}(q,p).
$$

质量和角频率取原子单位。`D2_Ry_per_bohr2[q,p,I,J,k,m,n]` 是未乘 $1/2$ 的 Hessian，`g2_Ry[q,p,nu,mu,k,m,n]` **已含 $1/2$**，任一模式被排除时置零。共线自旋在 $k$ 前另有自旋轴。`k_plus_q_qp[q,p,k]` 给出末态索引。`D_fd_Ry_per_bohr[q,I,k,m,n]` 来自同一批单坐标位移，供对照一阶 DFPT。内存接口 `dfpt.second_order.calculate(ground, responses, step=...)` 的 `responses` 依次提供各 $q$ 的 `dfpt.run.calculate` 结果，输出沿用此顺序。

### Pulay 顶角与旧缓存

标量绝缘体可用 `vertex`（命令行 `--vertex`）选择两端电子态的约定。输出文件的 `vertex` 同时标记 `D_fd_Ry_per_bohr`、`D2_Ry_per_bohr2` 和 `g2_Ry`。旧文件按 `fixed` 处理。

| `vertex` | 求导的矩阵 | 所需数据 |
|---|---|---|
| `fixed`（默认） | 两端固定在平衡态的自洽势 | 位移 SCF 或原有缓存 |
| `transport` | 对每个超胞动量，把全部折叠本征态与同一个平衡态对齐，再对哈密顿量差分 | 位移 SCF 返回全部空带和占据带，单独缓存输运矩阵的带符号和 |
| `corrected` | 在 `fixed` 的导数上加端点运动修正 | 复用 `fixed` 缓存，另需每个 $q$ 的一阶局域屏蔽场 |

[平行输运](src/pulay.py)将跨构型重叠 $M=C(u)^\dagger S(u,0)C_0$ 做奇异值分解 $M=V\Sigma W^\dagger$，用 $U=VW^\dagger$ 得到 $U^\dagger E(u)U$。每个构型都以平衡态为参考。截断能带会改变输运子空间。

`corrected` 保留原有自洽势差分，用平衡态 AO 的一、二阶导数解析补齐端点运动。局域势只需平衡值与一阶屏蔽场，KB 投影子随位移移动，DDH 交换只需平衡态 Fock 矩阵和投影后的归一化因子。补差不需要独立步长，也不增加位移 SCF。`populate_cache()` 仍写入固定端点的带符号和。

请用本分支的 `pyabacus-int` 子模块重新构建绑定。两中心积分由 `calculate_batch(..., cal_hess=True)` 返回。局域势积分由 `cal_gint_ddvlocal` 返回单侧 Hessian 和双侧梯度乘积，配套的一阶导数用 `cal_gint_dvlocal(..., hermite=True)`。三者均在 CPU 上计算。[几何差分](test/pulay_reference.py)仅用于独立测试。

`dfpt.run` 的 `save_fields=True` 或 `--save-fields` 可选输出 `field_Ry_per_bohr[atom,axis,grid_point]`，包含完整原胞内相位。开启对称性时先恢复全部方向和 $q$ 星。使用旧的代表扰动时，可用 [`restore_fields`](src/symmetry.py) 将种子场恢复到目标 $q$，并核对 `fft_mesh` 和电子结构输入。只有带间矩阵元的文件无法恢复格点屏蔽场。

```bash
.venv/bin/python -m dfpt.run h2.npz --q 0 0 0 --save-fields --symmetry --output gamma.npz
.venv/bin/python -m dfpt.second_order h2.npz gamma.npz --vertex corrected \
    --cache-dir fd-cache --step .001 --symmetry-directions --output corrected.npz
.venv/bin/python -m dfpt.test.verify_second_order h2.npz corrected.npz gamma.npz
```

验证脚本用一阶 `D_pulay_Ry_per_bohr` 和独立的正负集体位移输运矩阵核验两种 Pulay 算法。实际计算应检查位移步长与 SCF 阈值的收敛。

### 有限位移的对称性

`FiniteDisplacements` 和 `calculate` 接受 `symmetry=True`，命令行使用 `--symmetry`。默认关闭。启用时要求标量闭壳层及 `spglib`，检查平衡密度、加权电子网格、FFT 网格和整个声子超胞的相容性。`fd.planned_scf_count` 给出从头计算完整 Hessian 需要的 SCF 次数，含一次零位移。`fd.scf_count` 统计实际执行次数。

[位移计划](src/displacements.py)对整个有符号构型应用同一操作，同时处理两个求导指标的交换。此选项只用映到带符号笛卡尔轴的方向，保留原来的三点和四点差分。每个代表构型的局域势、KB 和 Fock 势差统一投影到平衡 KS 轨道。设 $t=q+p$，$B_g(k)$ 满足 $C(gk)B_g(k)=U_g(k)C(k)$。若旋转后要减去整胞平移 $L$ 使参考原子回到零胞，则势差矩阵按下式恢复

$$
M_{gu-L}(gt,gk)=e^{2\pi i (gt)\cdot L} B_g(k+t)M_u(t,k)B_g(k)^\dagger.
$$

这里 $gu-L$ 表示将整个旋转后的位移图样平移 $-L$。一次 SCF 覆盖所有 $t$，同一个操作置换电子和声子网格。还原按代表导数逐个进行，STE 可在每个像恢复后直接投影，无需所有位移构型的电子矩阵缓存。H₂ 的三点网格由 217 次 SCF 降至 42 次。

可进一步选择 `symmetry_directions=True` 或 `--symmetry-directions`，自动包含上述构型约化。对每个周期原子对，用稳定子生成各个试探方向对的像。记 $O_g$ 为笛卡尔旋转，一个像对应方向矩阵的一行

$$
A_{(g,\alpha,\beta),ij}=(O_g)_{i\alpha}(O_g)_{j\beta}.
$$

交换两端时交换行中的两个方向，同一位点取对称部分。对每个代表原子对最多检查 $2^9-1$ 个非空子集，优先选取所需 SCF 次数少的满秩子集。还比较空间群等价但相对笛卡尔轴朝向不同的原子对。同一位点要求秩 6，另检查单坐标位移覆盖一阶导数的三个方向。其余原子对要求秩 9。对每个目标原子对，按 $A^+$ 的权重逐个累加已恢复能带规范的导数。所有操作都只置换笛卡尔轴并改变符号时走构型约化即可。

混合方向的重建与逐分量差分在有限步长下有 $O(h^2)$ 的截断差异。建议对照两档步长，并收紧 SCF 和 RI 筛选阈值检查噪声。单独的 `fd.derivative(cell, i, j)` 始终求指定方向，只合并该方向的等价正负构型。

### 每次超胞 SCF 内的约化

独立开关 `scf_symmetry=True` 或 `--scf-symmetry` 让 [DFT](../dft/SYMMETRY.md) 从每个实际构型重新确定空间群、不可约 $k$ 点和原生 RI 交换块。仅支持标量闭壳层。SCF 返回完整网格上的势、重叠和 Fock 矩阵，用于原有的交叉重叠投影。选择 `low_rank_exchange="all"` 时，低秩路径在代表 $k$ 点生成矩阵，不经过原生交换块。

三个选项默认都关闭。需要同时使用时可写

```python
fd = FiniteDisplacements(ground, q, symmetry_directions=True, scf_symmetry=True)
print(fd.planned_scf_count)
```

`fd.scf_kpoints` 按执行顺序记录每个 SCF 的不可约 $k$ 点数。`fd.scf_exchange_blocks` 记录原生交换的 (实际块数, 全部块数)。没有启用相应约化时列表为空。`calculate` 和命令行输出中保留同名数组。内部约化不改变位移构型数，在仅有一个超胞 $k$ 点或剩余空间操作很少时，建议单独比较耗时。

### 按位移组断点续算

用 `--cache-dir` 保存平衡 KS 基中的电子响应。中断后重新运行同一命令即可。只提供缓存目录时，程序逐组计算，不分配完整的 $D^{(2)}$ 和 $g^{(2)}$。需要这两份电子张量时，在同一命令上加 `--output second.npz`。省略 `--cache-dir` 时仍按原流程计算，不读写缓存。

```bash
.venv/bin/python -m dfpt.second_order h2.npz q0.npz q1.npz q2.npz \
    --step .003 --symmetry-directions --cache-dir fd-cache
```

在 Python 中可用同一目录预计算，也可直接调用 `cartesian()` 或将 `fd` 传给 STE。三种调用都自动补算缺失的位移。

```python
from dfpt.second_order import FiniteDisplacements

fd = FiniteDisplacements(ground, q, step=.003, symmetry_directions=True, cache_dir="fd-cache")
fd.populate_cache()
print(fd.cache.path, fd.scf_count, fd.cached_samples)
```

- [缓存](src/displacement_cache.py)按代表位移组 $(R,I,J)$ 分文件。开启对称性时只保存位移计划选出的独立组。每完成一个独立的正负号构型，先恢复该构型在组内的等价像，再写入临时文件，写完后一次性替换该组的 NPZ 文件。记录包含已完成的符号数、二阶差分的未归一化带符号和，单坐标组还包含一阶和。下次从组内下一个构型继续。未收敛的 SCF 从头重算，可用 `--scf-nmax` 增加迭代上限。
- 每个和的形状为 $[t,k,m,n]$，其中 $t=q+p$，共线自旋另有通道轴。平衡态局域势和可选的交换势（输运路径为平衡态输运矩阵）单独保存在 `equilibrium.npz`。单个组损坏时发出警告并重算该组。MPI 由 0 号进程读写，再将命中结果广播给全部进程。
- 基态结构、电子网格、KS 系数及能量、赝势与基组文件内容、位移步长、SCF 精度和对称操作等决定缓存子目录。同一组 $q$ 点可以重排，也可以换成等价倒格矢表示（如分量 $+1/2$ 和 $-1/2$）。更换声子模或激子基、调整 MPI 进程数仍可复用。改变 KS 规范会另建缓存。升级底层数值库后若要强制重算，可指定新目录。
- `scf_count`、`scf_kpoints` 和 `scf_exchange_blocks` 只统计实际执行的 SCF。`cached_samples` 累计复用的独立非零位移数，平衡态单独处理。完整命中时 `scf_count` 为零。缓存恢复后重新做组间对称变换及所需投影。

### 杂化泛函和数值验收

对闭壳层 PBE0，位移 SCF 继承原胞的交换比例、辅助基、径向网格和 RI 筛选设置。用移动 AO 的重叠 $S(u,u)$ 和交叉重叠 $S(u,0)$ 得到 $T=S(u,u)^{-1}S(u,0)$。在各超胞 $k$ 点对 $T^\dagger F(u)T-F(0)$ 解折叠，并乘回 $N$，这一项与局域势及 KB 的变化一起求差分。$F(u)$ 含交换比例。只有实际移动的 AO 列需要计算交叉重叠。此处的投影与一阶 DFPT 中扣除外侧轨道导数的约定一致。

[杂化泛函回归](test/test_hybrid.py)使用四个电子 $k$ 点和两个声子 $q$ 点，检查相位、剩余超胞 $k$ 权重、二阶共轭关系和一阶导数。H₂ 上的 $\Gamma$ 点完整二阶差分另用 73 次 SCF 验证，采用上面的半格平移、$5\times10^{-4}$ Bohr 步长及 $10^{-13}$ SCF 阈值。与最大位移 $3.5\times10^{-4}$ Bohr 的独立集体位移相比，方向二阶导数最大差为 $4.27\times10^{-6}$ Ry/Bohr²。该小基组构型有虚频，仅用于方法验证。

下面用仓库的 [H₂ 全带输入](../lr-mbpt/examples/bse_h2) 同时验证全部九个 $(q,p)$ 块。`--step` 的单位为 Bohr，默认值对应论文的 0.02 Å。实际计算要同时收敛 SCF 阈值、位移步长和超胞大小。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m dft lr-mbpt/examples/bse_h2 --output h2.npz
.venv/bin/python -m dfpt.run h2.npz --q 0 0 0 --output q0.npz
.venv/bin/python -m dfpt.run h2.npz --q 1/3 0 0 --output q1.npz
.venv/bin/python -m dfpt.run h2.npz --q 2/3 0 0 --output q2.npz
.venv/bin/python -m dfpt.second_order h2.npz q0.npz q1.npz q2.npz --step .003 --output second.npz
.venv/bin/python -m dfpt.test.verify_second_order h2.npz second.npz q0.npz q1.npz q2.npz
```

[验收脚本](test/verify_second_order.py)在三个原胞中同时移动两个原子的所有分量，另以 0.002 Bohr 的最大位移直接计算方向二阶导数，再与所有动量对的 Fourier 收缩比较。差分步长从 0.006 减半至 0.003 Bohr 时，方向二阶导数最大误差从 $1.05\times10^{-4}$ 降到 $2.47\times10^{-5}$ Ry/Bohr²，一阶顶角与 DFPT 的最大差从 $1.77\times10^{-5}$ 降到 $4.43\times10^{-6}$ Ry/Bohr。

当前要求完整的 Γ 中心矩形声子网格，电子网格在所有 $q$ 下闭合。计算量约为 $2N(3N_{\rm at})^2$ 个超胞 SCF，利用交换对称性和晶格平移后上述例子需要 217 次。两个稠密顶角数组各含 $N^2(3N_{\rm at})^2N_kN_b^2$ 个复数（每个自旋通道），适合小体系。`--max-cells` 默认 64，只限制原胞数。

## 轨道梯度与局域势力

标量局域势力 `Gint_fvl` 接受调用方的密度矩阵 $P$，依次计算 $V\phi\,\Delta v$、$(V\phi\,\Delta v)P$，再与 $\nabla\phi$ 点乘并累加到各原子的三个力分量。密度矩阵的数值可以更换，但这一步已经消去了两个 AO 指标。需要一阶 Hamiltonian 的 AO 移动项时，`Gint_dvlocal(full_triangle=true)` 保留两个 AO 指标，对三个方向分别给出 $\langle\phi_{i0}|V|\nabla_\alpha\phi_{j\mathbf R}\rangle$。轨道中心移动导数有 $\partial_{\tau_\alpha}\phi=-\nabla_\alpha\phi$。原子位移引起的势自身变化 $\langle\phi_{i0}|\delta V|\phi_{j\mathbf R}\rangle$ 是另一项。

可以在同一个 `grid` 上调用 `J = grid.cal_gint_dvlocal(V)` 和 `F = grid.cal_gint_fvl(V, P)`。`J` 的三行各自沿用 `block_layout`，`F` 的行按输入原子排序。两个自旋通道时给 `V` 和 `P` 各增加长度为 2 的首轴，返回两通道之和。一般有向 $P$ 给出两倍 ket 侧收缩，对称 $P$ 给出完整的固定势 AO 力。[格点算例](../ao/test/verify_grid_integrals.py)在同一体系逐原子对照这两种收缩。CUDA 积分器的 `fvl` 在设备上执行，`dvlocal` 使用原生 CPU 内核。[力收缩](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_hamilt/module_gint/gint_fvl.cpp#L65-L79) · [单侧 AO 梯度积分](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_hamilt/module_gint/gint_dvlocal.cpp#L46-L54) · [按移动原子组装](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_lcao/module_operator_lcao/veff_dh.cpp#L70-L87)

## Si SOC 验收

[单元测试](test/test_spinor.py)检查任意简并自旋基下的闭壳层极限、磁性输入拦截、全相对论 Si 的力常数和正负 $q$ 顶角的共轭关系。[有限位移脚本](test/verify_soc.py)对第二个 Si 原子沿 $x$ 方向施加 $q=(1/3,0,0)$ 的余弦位移，独立求解两个 $3\times1\times1$ 超胞 SCF。把密度、局域势和力投影回 $+q$，将超胞矩阵变换到 $(k+q,k)$ 块。计算固定轨道顶角时只移动投影子中心，用重叠积分值做差分。

```bash
.venv/bin/python -m unittest dfpt.test.test_response dfpt.test.test_spinor
.venv/bin/python -m dfpt.test.verify_soc
```

默认步长 $10^{-4}$ Bohr。下表给出一个位移方向上所有 $k$ 点和矩阵元素的最大绝对误差。第二行使用外部 ABACUS 测试数据，可用 `--upf /path/to/Si_dojo_soc.upf` 复算。粗网格用于验证导数，计算材料性质需另做收敛测试。

| Si 赝势 | $\delta P$ | $\delta W$ | $D$ (Ry/Bohr) | 力常数列 (Ry/Bohr²) |
|---|---:|---:|---:|---:|
| `Si_ONCV_PBE_FR-1.1.upf` | $5.04\times10^{-8}$ | $2.08\times10^{-8}$ | $1.65\times10^{-7}$ | $1.86\times10^{-7}$ |
| `Si_dojo_soc.upf`，含 NLCC | $3.20\times10^{-8}$ | $1.41\times10^{-8}$ | $7.46\times10^{-8}$ | $8.46\times10^{-8}$ |

## H₂ 验收

在 $\mathbf q=(1/3,0,0)$，用 $3\times1\times1$ 超胞中的余弦位移作 12 个独立的正负 SCF。对原生势和密度的 cube 做晶胞 Fourier 投影，固定电子 AO 后对移动 KB 投影子用双中心积分值做差分。从原生力得出力常数，用 SI 单位独立归一化 $g$。以下是所有六个扰动、三个 $k$ 点及全部带对的最大绝对误差。简并声子比较 $\sqrt{\sum_{\nu\in d}|g_\nu|^2}$。[可复算的验收脚本](test/verify_h2.py)

| 量 | $h=10^{-3}$ Bohr | $h=5\times10^{-4}$ Bohr |
| --- | ---: | ---: |
| 屏蔽局域势，Ry/Bohr | $4.66\times10^{-5}$ | $1.18\times10^{-5}$ |
| $D$，Ry/Bohr | $3.56\times10^{-7}$ | $9.20\times10^{-8}$ |
| 力常数，Ry/Bohr² | $1.61\times10^{-8}$ | $1.26\times10^{-8}$ |
| 带符号频率，THz | $7.53\times10^{-5}$ | $3.47\times10^{-5}$ |
| 模子空间耦合幅度，Ry | $5.92\times10^{-8}$ | $1.47\times10^{-8}$ |

该固定晶胞 H₂ 模型在此 $q$ 有三个虚频。$h=10^{-3}$ Bohr 时，伸缩模为 $128.90808$ THz，三个 $k$ 点和全部带对上的最大 $|g|$ 为 $0.0544688$ Ry。
