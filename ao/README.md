# 数值原子轨道积分

`ao` 为 [DFT](../dft/README.md)、[LR](../lr-mbpt/README.md) 和 [DFPT](../dfpt/README.md) 提供双中心积分、实空间格点积分、位置和速度矩阵。底层的 `ModuleNAO`、`ModuleGint` 和可选的 `ModuleRI` 来自 [pyabacus-int](https://github.com/maki49/pyabacus-int)。

## 安装

从 naolab 根目录运行下面的命令。先准备 C++ 编译器、CMake、OpenMP 和数值库。使用 oneMKL 时可先执行 `source /opt/intel/oneapi/setvars.sh`。其他后端及依赖见 [pyabacus-int 构建说明](https://github.com/maki49/pyabacus-int/blob/main/CONTRIBUTING.md)。

```bash
git submodule update --init pyabacus-int
python3 -m venv .venv
.venv/bin/python -m pip install ./pyabacus-int 'scipy>=1.15'
```

已有 `~/pyabacus-int` 独立检出时，也可直接执行 `.venv/bin/python -m pip install "$HOME/pyabacus-int" 'scipy>=1.15'`。发行包名为 `pyabacus-int`，Python 中仍用 `import pyabacus`。旧版 `pyabacus` 占用相同的导入路径，迁移已有环境时先用 `.venv/bin/python -m pip uninstall pyabacus` 卸载旧包。算例通过相对链接复用子模块中的数据，两种安装方式都要初始化子模块。可用 `git submodule status` 查看仓库固定的版本。

HF、HSE 和 PBE0 等需要在内存生成 RI 积分的计算还需 MPI、cereal、LibRI 和 LibComm。用下面的命令启用 `ModuleRI`，再按 [pylri 编译说明](../pybind11/README.md#编译和验证) 安装交换收缩扩展。CUDA 格点积分可另加 `-Ccmake.define.PYABACUS_GINT_CUDA=ON`。

```bash
.venv/bin/python -m pip install './pyabacus-int[mpi]' 'scipy>=1.15' \
    -Ccmake.define.PYABACUS_RI=ON \
    -Ccmake.define.LIBRI_DIR="$HOME/LibRI" \
    -Ccmake.define.LIBCOMM_DIR="$HOME/LibComm"
```

[周期 RI 积分与交换收缩](../ri/README.md)介绍径向表的节点内共享、MPI 分配及低秩交换选项。

安装、下列数值对照和 C++ 计时均可在本仓库完成。[标量 SCF](../dft/README.md) 可直接运行。为现有响应程序生成 ABACUS 基态文件或原生参考时需要相应的 ABACUS 可执行文件。[测试数据与单元测试](../tests/README.md)

## 共用 AO 积分

调用方给出几何、$k$ 点、格点场或密度矩阵，并负责占据数、$k$ 点权重和响应方程。双中心表会重采样传入的径向轨道。若同时做格点积分，应先用原始径向轨道初始化 Gint，或给双中心表单独加载一份轨道。[双中心积分](two_center.py) · [格点积分](grid.py)

| 入口 | 输入与返回值 |
|---|---|
| `core_matrices(..., derivatives=False)`、`fold_blocks(...)` | 分别返回 $T(k)+V_{\rm nl}(k)$ 与 $S(k)$，以及由实空间原子对块折叠出的 $M(k)$。基态可省去 $k$ 导数的计算和存储。 |
| `position_blocks(tables, lattice, sites, species, projectors=False)` | 以 $(i,j,R)$ 为键返回形状为 `(3,ni,nj)` 的 $\langle\phi_{i0}\vert\mathbf r\vert\phi_{jR}\rangle$，单位为 Bohr。设置 `projectors=True` 将 ket 换成 $\beta_{jR}$。 |
| `overlap_matrices(..., ket_center_derivative=True)` | 返回 $S(k)$ 和固定 bra 的 $\langle\chi_{\mu k}\vert\partial_{\tau_{\nu\alpha}}\chi_{\nu k}\rangle$，后者形状为 `(nk,3,nao,nao)`。省略开关时只算 $S(k)$。 |
| `nonlocal_matrices(tables, lattice, sites, species, kpoints)` | 用 `TwoCenter(basis, upf)` 的 AO–投影子表逐中心累加 $V_{\rm nl}(k)=\sum_I B_I(k)D_I B_I(k)^\dagger$。需要多次求导时可构建 `BlochIntegrals`，用 `nonlocal_matrix(k)` 复用投影子重叠，用 `derivative(k,K,atom,axis)` 取移动 AO 的 $\delta S,\delta(T+V_{\rm nl})$ 及固定 AO 的 $\delta V_{\rm nl}$。实 $\Gamma$ 的 `two_center_derivatives` 可只计算指定的 AO 行、列。 |
| `vlocal(grid, field)`、`dvlocal(grid, field)` | 实 $\Gamma$ 点分别返回 $\langle\mu\vert v\vert\nu\rangle$ 和 $\langle\mu\vert v\vert\nabla_{\!r}\nu\rangle$。后者求右轨道的空间导数，右轨道中心导数带负号。场本身的导数通过 `vlocal(grid, dfield)` 投影。`gamma_local_derivatives` 将这项与两侧轨道中心导数组合成完整的局域离子势 AO 导数。 |
| `two_center_force(tables, lattice, sites, species, kpoints, p, w)` | 输入已乘权重的厄米密度矩阵与能量密度矩阵，逐块收缩 $\mathrm{Tr}[W\,\partial S-P\,\partial(T+V_{\rm nl})]$，返回各原子的双中心力（Ry/Bohr）。 |
| `fvl(grid, field, dm)`、`density(grid, dm)` | `fvl` 直接返回各原子的 AO 基组力，单位为 Ry/Bohr（场以 Ry 计）。对有向密度矩阵，它返回两倍的右端收缩。两者都可复用 `pack_density` 得到的原生实空间块，传 `packed=True` 即可。 |
| `PeriodicGrid.project(field, q)`、`PeriodicGrid.project_momentum(field, q)` | 分别投影局域标量场和对称化动量算符，得到 $k+q,k$ 间的 AO 矩阵。输入格点场已含完整的 Bloch 相位。 |

[Γ 点网格分布](domain.py)在[周期网格](../periodic/domain.py)上增加 AO 矩阵的二维块循环分配。在 `DistributedGridIntegrator` 上，`vlocal` 返回本 rank 的二维 AO 块，`density` 和 `fvl` 接受同一分布的密度矩阵，`fvl` 在积分器内部归约原子力。显式 `dvlocal` 矩阵目前使用 `GridIntegrator` 的 CPU 接口，对给定网格切片只累加该切片。[积分测试](test/verify_integrals.py)用 H 和 Si 的真实轨道检查右导数、非局域离子势、有限位移、有向力收缩和多 $k$ 密度的 Fourier 相位。

## 位置与速度矩阵

LR 速度和 QED 平面波积分在 MPI 下向 `TwoCenter` 传入 `comm`。启用 `PYABACUS_RI` 或 `PYABACUS_MPI` 的构建按节点共享径向积分、样条导数和实 Gaunt 系数，其余构建使用进程私有表。各进程按相同顺序首次访问、换表和释放，可用 `with TwoCenter(...) as tables` 管理生命周期。单进程调用和只在根进程建表的 SCF 不需要传入通信域。

位置和动量按有向原子对分工。含非局域赝势的乘积按投影子中心分工，先在同一进程收齐该中心的所有 AO 行，再相乘。给 AO 接口传入 `rank` 和 `size` 时返回局部贡献，LR 在投影到 KS 轨道前求和一次。

[位置积分](position.py)沿用 pyabacus 的双中心重叠表。把以 bra 为原点的 $r_\alpha\phi_{lm}$ 分到 $l\pm1$ 两组径向通道，用实 Gaunt 系数收缩。向 `first_moment_batch` 传入 `bra_center=sites[i]` 时，C++ 直接在结果中计入 $\tau_{i\alpha}S_{ij}(R)$。若 bra 也平移到 $L$ 胞，需在相对平移 $R-L$ 的结果上再加 $L_\alpha S_{ij}(R-L)$，其中 $L_\alpha$ 取笛卡尔分量。普通 `TwoCenter` 可直接使用。对照 `out_mat_r` 时，用独立的一份径向轨道建立 `TwoCenter.for_position(basis, upf, lcao_ecut=...)`，复现原生位置表的加密动量网格。[H₂O 与碳的逐块对照](test/verify_position.py)

[速度矩阵](velocity.py)提供两条路径。`semilocal_velocity` 计算动量及非局域赝势对易子。`full_velocity` 在非正交基中组合 $H,S,\partial_k H,\partial_k S,r$，可包含精确交换。由基态选择方法、投影到 KS 轨道和写出 LibRPA 文件见 [LR 速度矩阵](../lr-mbpt/README.md#velocity-matrices)。

## 双中心和非局域赝势

[`verify_two_center.py`](test/verify_two_center.py) 从 H 的 `.orb` 和标量模守恒 UPF 2 文件建立 AO–AO 动能与 AO–β 重叠表。位移参数是 ket 中心减 bra 中心，以 Bohr 为单位。对投影子中心 $I$，令 $X_{\mu a}=\langle\phi_\mu|\beta_{Ia}\rangle$，则 $V^I_{\mathrm{NL}}=Xh^I X^\mathsf{T}$。`info.coupling` 给出与 `snap` 列顺序一致的 $h^I$。脚本移动第二个氢原子，对相关 AO 中心和投影子中心分别求导，然后逐元素对照 ABACUS 的 $10\times10$ 导数矩阵，单位为 Ry/Bohr。

### 全相对论投影子

`TwoCenter(basis, upf, spinor=True)` 在空间径向表上保留每个 $j$ 通道。[`spinor.py`](spinor.py) 读取模守恒 UPF 2 的 `PP_RELBETA` 和 `PP_DIJ`，用 pyabacus 的 `_build_projector_radials` 初始化原生径向表。`tables.info[it].coupling` 的两个轴都按先自旋后空间投影子的顺序排列。`core_matrices`、`nonlocal_matrices` 和 `two_center_force` 使用这一顺序。标量赝势在两个自旋分量上完全相同。

$B=\langle\phi|\beta\rangle$ 仍只用空间轨道求一次，令 $\tilde B=I_2\otimes B$。在 $j=l\pm 1/2$ 子空间上，$\boldsymbol\sigma\cdot\mathbf L$ 的本征值分别为 $l$ 和 $-(l+1)$。因此同一 $(l,j)$ 的径向投影子 $p,p'$ 之间有

$$
D_{pp'}=D_{pp'}^{\rm UPF}\,\Pi_j,\qquad
\Pi_{l+1/2}=\frac{(l+1)I+\boldsymbol\sigma\cdot\mathbf L}{2l+1},\qquad
\Pi_{l-1/2}=\frac{l I-\boldsymbol\sigma\cdot\mathbf L}{2l+1}.
$$

`angular_projector` 按 ABACUS 的实球谐顺序 $0,+1,-1,\ldots$ 旋转 $\mathbf L$。$V_{\rm nl}=\sum_I\tilde B_I D_I \tilde B_I^\dagger$。求力时 $S,T$ 直接与自旋迹收缩，非局域项先算 $P\tilde B_I D_I$ 再取自旋迹与 $\partial B_I$ 收缩，保留了自旋翻转项。速度对易子仍用标量投影子。

[`BlochIntegrals.derivative`](two_center.py) 复用 pyabacus 的 `calculate_batch(..., cal_grad=True)` 计算空间导数。令 $K=[k+q]$，$\partial$ 只移动第 $I$ 个投影子中心，固定轨道上的非局域扰动为

$$
\delta V_{\rm nl}(K,k)=
(\partial\tilde B_I(K))D_I\tilde B_I(k)^\dagger
+\tilde B_I(K)D_I(\partial\tilde B_I(k))^\dagger .
$$

移动轨道上的 $\delta(T+V_{\rm nl})$ 还包含 bra 和 ket 中心的移动项。旋量表返回的 $\delta S$、$\delta(T+V_{\rm nl})$ 和 $\delta V_{\rm nl}$ 均按先自旋后空间轨道排列，缓存的投影子重叠及其空间导数保留原来的空间维度。

## 格点积分

[`verify_grid_integrals.py`](test/verify_grid_integrals.py) 用金刚石 Si 的双原子原胞读取 `Si_dojo_6au_sz.orb`。格矢为行向量，格矢与原子笛卡尔坐标均以 Bohr 计。网格为原胞内均匀无偏移网格，数组形状为 `(nx, ny, nz)`，最后一维变化最快。

- `local_blocks(V)` 投影实周期势，返回 `(i, j, R)` 到实 AO 矩阵块的映射。$\mathbf R$ 是 ket 相对于 bra 的晶格平移。取 $V=1$ 后可逐块与 ABACUS 的 $S(\mathbf R)$ 文件对照。
- `density_from_blocks(dm_blocks)` 从相同有向索引的实密度矩阵块得到原胞网格密度。密度矩阵应已包含占据数和适用的权重。缺省块贡献零。
- `local_matrix(V)` 和 `density(dm)` 接受 Γ 点表示。脚本用参考重叠矩阵归一化四个双占据测试态，积分电子数应趋近 8。脚本还对一个空间变化的势检验密度收缩与势投影的伴随关系。
- `tiles(gradients=True)` 从同一原生 Gint 上下文取得周期像与 AO 插值表，按连续格点段返回各像的 AO 值和三个空间梯度分量。`block_size` 控制 Python 采样段的长度。平移标签 $\mathbf T$ 对应的物理中心是 $\boldsymbol\tau_i+\mathbf T A$，其中 $A$ 是格矢矩阵。

自洽循环推荐复用一个 `GridIntegrator`。每轮只传入实数格点势或一维密度矩阵数据。令 `v = grid.cal_gint_vl(V)`、`rho = grid.cal_gint_rho(p)`，同一个布局下应有 `p @ v == grid.grid_weight * (rho * V).sum()`，允许浮点舍入误差。`grid.block_layout` 的每一项是 `(i, j, R, offset, rows, cols)`。该块在 `p`、`v` 中占同一段连续空间。只要几何和网格固定，晶格平移、块大小和偏移都可复用。`symmetric=True` 适用于满足 $P_{ij}(\mathbf R)=P_{ji}(-\mathbf R)^\mathsf{T}$ 的实密度矩阵。

### 有限动量的原胞积分

DFPT、有限 $Q$ TDA、STE 载流子密度和 QED 光场矩阵元共用 [`PeriodicGrid`](periodic_grid.py)。构造参数为原胞 `GridIntegrator`、本地格点盒形状、完整的分数坐标 `kpoints` 和按原子排列的 AO 偏移。`density(P, weights, q)` 返回本地格点上的完整 Bloch 场，`project(field, q)` 返回各 $k$ 上的局域算符贡献，两端依次是 $k+q$ 和 $k$。投影已含格点体积，$k$ 权重和 MPI 归并由调用方按物理量处理。

令 $\phi_{iT}$ 为原子 $i$ 在平移 $T$ 上的实轨道，$R=U-T$ 为两端的相对平移。格点循环前按 `block_layout` 形成

$$
p_{ij}(R)=\sum_k w_k e^{-2\pi i k\cdot R}P_{ij}(k+q,k).
$$

[`BlochGridBlocks`](grid.py) 在固定的格点分片和 $k$ 网格上按有向原子对及相位分组。若两个平移在全部采样点上有相同的 $k\cdot R\bmod 1$，只计算一次上式，再填入各自的原生存储位置。反向投影先将同组的积分相加，再乘 Bloch 相位。每个像仍有各自的轨道值、梯度和有限 $q$ 相位。DFT 的密度和局域势在各轮 SCF 中共用这份分组。

密度和局域势的原胞积分分别为

$$
\begin{aligned}
d_q(r)&=\sum_{ijTU}e^{2\pi i q\cdot T}\phi_{iT}(r)\,p_{ij}(U-T)\,\phi_{jU}(r)^T,\\
v_{ij}(R)&=\Delta v\sum_{r,T}e^{-2\pi i q\cdot T}
    \phi_{iT}(r)^T\,f_q(r)\,\phi_{j,T+R}(r),\\
V_{ij}(k+q,k)&=\sum_R e^{2\pi i k\cdot R}v_{ij}(R).
\end{aligned}
$$

这里 $\phi_{iT}$ 按行排列。$\Gamma$ 点直接调用 `cal_gint_rho` 和 `cal_gint_vl`。有限动量下，`cal_gint_rho_q` 和 `cal_gint_vl_q` 保留原子像的绝对平移 $T$，在每个空间小块内乘上相应相位，再合并到有向块。积分只遍历原胞一次，$N_k$ 因子留在积分外的矩阵变换里。格点映射本身不要求 $q$ 与超胞相容，实际响应求解仍需完整的 $k+q$ 伙伴。

对矢量场 $\mathbf F_q$，`project_momentum` 计算 $(\mathbf p\cdot\mathbf F_q+\mathbf F_q\cdot\mathbf p)/2$。`cal_gint_momentum_q` 先将左侧梯度与矢量场收缩，在每个像上乘势投影相位后得到 $L(R)$。最终矩阵块为 $[e^{2\pi i q\cdot R}L(-R)^T-L(R)]/(2i)$。两项含有同一个复场，只转置轨道指标。完整的 Bloch AO 和 KS 波函数采样仅用于[测试对照](test/sampled.py)。

`basis_density(dm, weights, q, atoms=None)` 将厄米基态密度矩阵的实空间实部交给 `cal_gint_basis_density_q`。每个自旋通道的收缩结果由所有位移方向和动量共用。可传单个 $q$ 或一批 $q$，后者在输出前增加动量轴。`atoms` 选择所需原子及其顺序，便于限制输出内存。

原生 CPU 核按空间块流式计算 AO 及梯度，临时数组随线程复用。[数值测试](test/test_periodic_grid.py)对照独立 Bloch 和，覆盖复数有向输入、移出原胞的原子、不等 AO 数、格点分片及加权伴随关系。

[`ao_connection`](transport.py) 用单侧重叠导数构造 $A_k=S_k^{-1}\langle\Phi_k|\partial_{\rm ket}\Phi_k\rangle$，形状为 `(k, axis, AO, AO)`。对 $K=k+q$，`transported_projection(grid, field, partner, connection)` 分别给出 $\langle Z_K|V_q|\Phi_k\rangle$ 和 $\langle\Phi_K|V_q|Z_k\rangle$，其中 $Z= -\nabla\Phi-\Phi A$ 按列对各自中心求导。两块都含体积元，调用方选取移动原子对应的行或列，并处理权重和 MPI 归约。见 [STE 一阶核导数](../ste/README.md#核导数与投影)。

### 平面波的双中心积分

[`plane_wave_matrices`](two_center.py) 的 `q` 是未折叠的倒格分数坐标。令 $\boldsymbol\kappa$ 为对应的笛卡尔波矢。函数计算 $e^{i\boldsymbol\kappa\cdot\mathbf r}$ 的 AO 矩阵，传入 `polarization` 时计算沿该方向的对称化动量。QED 发射传入 $-q$ 和共轭偏振。MPI 按有向原子对分工，返回值需要在调用端归并一次。

`TwoCenter.plane_wave_table` 按 $|\boldsymbol\kappa|$ 和 `lmax` 复用最近一次的径向表。`pyabacus-int` 在 C++ 内用 $j_\lambda(|\boldsymbol\kappa|r)$ 加权 bra 径向轨道，并按实 Gaunt 系数收缩。`plane_wave_batch` 返回积分 $I$ 和可选的 ket 中心导数，`bra_center` 指定乘回相位 $e^{i\boldsymbol\kappa\cdot\tau_i}$ 所用的中心。`plane_wave_momentum_batch` 返回 $i\nabla_{\tau_j} I+\boldsymbol\kappa I/2$。传入偏振时直接与它作点积，接口内部不取共轭。

周期计算只调用 `plane_wave_bloch_batch`。AO 层分配原子对，筛选周期像并将 $k,q$ 和平移换成笛卡尔量。对每个有向原子对 $(i,j)$，令 $V_{ij}(\mathbf T)$ 为包含 bra 相位的密度或偏振动量块。C++ 按平移 $\mathbf T$ 分批计算并返回两项贡献

$$
F_{ij}(\mathbf k)=\frac12\sum_{\mathbf T} e^{i\mathbf k\cdot\mathbf T} V_{ij}(\mathbf T),
\qquad
B_{ji}(\mathbf k)=\frac{\eta}{2}\sum_{\mathbf T} e^{-i(\mathbf k+\boldsymbol\kappa)\cdot\mathbf T} V_{ij}(\mathbf T)^{\mathsf T}.
$$

密度取 $\eta=+1$，动量取 $\eta=-1$。AO 层分别将两项加到全局矩阵的 $(i,j)$ 和 $(j,i)$ 块，$i=j$ 时两项均保留。遍历全部有向对便得到两端展开的平均值，在有限 `lmax` 下也满足[正反向顶角的共轭关系](test/test_rayleigh.py)。请对完整波矢做截断收敛测试，非零波矢要求 $l_{\rm bra}+l_{\rm ket}+\lambda_{\max}\leq19$。

## 数值对照

从仓库根目录运行。双中心和格点脚本分别核对 H₂ 导数矩阵和金刚石 Si 的 $S(R)$。位置积分测试逐块比较 H₂O 和碳的三个笛卡尔分量，并检查投影子随原点移动的变换。速度测试覆盖非正交基对易子和边界镜像。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m ao.test.verify_two_center
.venv/bin/python -m ao.test.verify_grid_integrals
.venv/bin/python -m ao.test.verify_grid_integrals --mesh 24
.venv/bin/python -m ao.test.verify_integrals
.venv/bin/python -m ao.test.verify_position
.venv/bin/python -m unittest ao.test.test_velocity
```

### 与原生 C++ 的单次积分耗时

[计时脚本](test/benchmark_gint.py)默认从 `pyabacus-int/vendor/abacus/source` 和 `pyabacus-int/src/ModuleGint` 读取头文件。若 wheel 来自另一份检出，应在脚本名后传入对应路径，例如 `"$HOME/pyabacus-int"`。

```bash
.venv/bin/python -m ao.test.benchmark_gint --mesh 48 --loops 40
.venv/bin/python -m ao.test.benchmark_gint --mesh 64 --repeat-cell 2 --loops 40
.venv/bin/python -m ao.test.benchmark_gint --mesh 64 --repeat-cell 2 --loops 40 --derivatives
```

`benchmark_gint.py` 把同目录的 [C++ 驱动](test/benchmark_gint.cpp)编译为临时动态库，链接已安装 wheel 的 `libgintpack` 和 `libnaopack`。在同一进程中，两侧分别持有相同几何的上下文，使用同一势场和有向密度矩阵。C++ 直接把预分配的 `HContainer` 和网格数组传给两个 ABACUS 积分入口。Python 的耗时包含参数检查、结果数组分配和边界复制。两侧各预热两次，随后逐轮交换调用顺序，每次测量排除几何初始化。最后对所有势矩阵元及所有密度网格点作逐元素比较，容差为 `rtol=1e-11, atol=1e-13`。

历史基准使用 Intel Core Ultra 9 285H、oneMKL、连续 float64 数组，40 对计时。前两个时间列是各自的墙钟时间中位数。配对比值是逐轮计算 Python/C++ 后取中位数和四分位区间。

| 算例 | OpenMP 线程 | 接口 | C++ (ms) | Python (ms) | 配对比值 [Q1, Q3] |
|---|---:|---|---:|---:|---|
| Si₂，48³ | 1 | vl | 6.820 | 7.543 | 1.062 [0.981, 1.207] |
| Si₂，48³ | 1 | rho | 8.243 | 8.355 | 0.993 [0.892, 1.140] |
| Si₁₆，64³ | 1 | vl | 18.182 | 19.046 | 1.007 [0.953, 1.111] |
| Si₁₆，64³ | 1 | rho | 23.308 | 22.889 | 0.988 [0.926, 1.108] |
| Si₁₆，64³ | 4 | vl | 6.929 | 7.222 | 1.049 [0.944, 1.159] |
| Si₁₆，64³ | 4 | rho | 8.335 | 8.539 | 1.022 [0.918, 1.130] |

测量时用 `taskset -c 5` 或 `taskset -c 4-7` 限制 CPU 范围，设 `OMP_PROC_BIND=false`，BLAS 固定单线程。编译需要与 wheel 匹配的源码和 FFTW 头文件，oneMKL 环境下使用 `MKLROOT`。CUDA wheel 在有可用 GPU 时可加 `--device cuda` 做相同的对照，通过 `CUDAToolkit_ROOT` 指定工具链位置。

提交 `d3d4cbd95` 的回归使用同一 Si₁₆、64³ 算例、一个线程及默认 CPU 亲和性。40 对测量的 Python/C++ 耗时比中位数为 `vl` 1.016、`rho` 1.017、`dvlocal` 1.001、`fvl` 1.014，四项均通过逐元素检查。前两项测量的是 packed 接口。Γ 点稠密接口另有回归，覆盖输入原子顺序交错及有向密度矩阵，稠密势矩阵与密度现在直接复用积分器的 `HContainer`。

## 早期版本的验证记录

以下提交号和测试计数对应独立打包前的积分实现，供比对历史结果。

单进程 wheel 回归对应提交 `35beb0fbe`。oneMKL 和 GNU/OpenBLAS 两种 CPU wheel 的全套测试均为 83 项通过、7 项按配置跳过。Fisherd 作业 2348 在 RTX 3090 上运行启用 CUDA Gint 和 CPU RI 的同一个 wheel，两个模块的 14 项专项测试全部通过，全套为 85 项通过、5 项因 driver 或 ATen 配置跳过。独立 pylri 的三项回归通过。

### AO 梯度、局域势力与 LR-TDDFT（`cb4e02b75`）

Fisherd 的 Slurm 作业 2313 使用 CUDA 12.4 为 RTX 3090 构建的 wheel。格点专项 10/10 通过，全包为 79 项通过、5 项因可选 driver/ATen 条件跳过。`verify_grid_integrals.py --mesh 48 --device cuda` 的 GPU 力与 CPU 梯度积逐原子收缩最大差为 $3.053\times10^{-15}$ Ry/Bohr。Fisherd 使用系统 libstdc++ 和构建时的 oneMKL 2025.2 运行库，以避免 Anaconda 加载同名的其他版本。

Si₁₆、$64^3$ 网格、一个 OpenMP 线程。下表使用 `--derivatives`，每项 40 对。C++ 的 `dvlocal` 保留三个原生输出矩阵，Python 包含了将三个矩阵复制到返回数组的耗时。两侧均逐元素核对。

| 平台与实际执行设备 | 接口 | 直接 C++ (ms) | Python (ms) | 配对比值中位数 [Q1, Q3] |
|---|---|---:|---:|---|
| 本机 CPU | dvlocal | 47.453 | 47.972 | 0.990 [0.945, 1.058] |
| 本机 CPU | fvl | 38.370 | 39.275 | 0.981 [0.939, 1.068] |
| Fisherd 作业 2314，CPU | dvlocal | 115.635 | 115.815 | 1.002 [0.999, 1.006] |
| Fisherd 作业 2314，RTX 3090 | fvl | 21.075 | 21.125 | 1.017 [0.984, 1.041] |

本地三种 wheel 全套各 77 项通过、7 项按条件跳过。原生 ABACUS 的 Γ 点闭壳层、开壳层 LDA 激发态力 Autotest 共通过 10 项能量和力对照。

### 势投影与密度收缩（`7ea79edbc`）

- oneMKL、GNU/OpenBLAS、CUDA 三种 wheel 的 `python -m pytest -q` 均为 75 项通过、6 项按条件跳过。OpenMP 四线程的 `test_gint.py` 为 6 项通过、1 项 CUDA 跳过。本机驱动无法运行 CUDA 设备计算。
- `verify_two_center.py` 对 H 双原子 $10\times10$ 导数矩阵的最大绝对误差分别为动能 $3.452\times10^{-9}$、非局域赝势 $2.501\times10^{-10}$ Ry/Bohr。
- `verify_grid_integrals.py --mesh 48` 对 Si 原胞 13 个平移的重叠矩阵最大误差为 $8.866\times10^{-7}$，积分电子数为 7.999994519，势与密度的伴随残差为 $3.553\times10^{-15}$。
- 原生 ABACUS v3.11.0-beta14 的四项 Gint CTest 和一项邻居表 CTest 均通过。标准 Autotest 运行 `scf_out_dh`、`scf_force_stress` 和 `scf_out_hsr` 使用 2 个 MPI 进程，`01_LJ_Anderson` 按仓库配置使用 4 个 MPI 进程，各进程 1 个 OpenMP 线程，均匹配仓库参考。额外配置中，关闭 FFT 双中心积分后的 LCAO 数值以及 2 进程的 Anderson 轨迹与相应标准参考有差别。

### Wannier90 overlaps

`ao.wannier_overlaps(tables, lattice, sites, species, kpoints, C, edges, lmax=4)`
returns the complex band matrix on each directed edge. Each integer row in
`edges` is `(source, target, Gx, Gy, Gz)` with zero-based point indices.
Use `ao.read_nnkp_edges(path, kpoints)` to load and verify a Wannier90 neighbor list. Pass the orbitals from the same KS
run as the downstream amplitudes, with optional zero-based `bands` in
Wannier file order. `PeriodicOrbitals.plane_wave_tables` supplies the radial
tables. Increasing `lmax` checks the Rayleigh truncation; radial-table
resolution is set by the caller. The phase uses the full transfer including
the reciprocal image. In MPI, call collectively with `comm=ground.comm`,
then on rank zero call `ao.write_mmn(path, len(kpoints), edges, overlaps)`.


```python
from ao import read_nnkp_edges, wannier_overlaps, write_mmn
from lr.periodic_orbitals import PeriodicOrbitals

ground = PeriodicOrbitals(run_directory)
edges = read_nnkp_edges("seed.nnkp", ground.k)
with ground.plane_wave_tables as tables:
    m = wannier_overlaps(tables, ground.lattice, ground.sites, ground.species,
                         ground.k, ground.c, edges, lmax=6, comm=ground.comm)
if ground.comm.rank == 0:
    write_mmn("seed.mmn", len(ground.k), edges, m)
```
