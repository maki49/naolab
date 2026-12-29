# LR-TDDFT 与多体微扰理论

[LR-TDDFT](FINITE_Q_TDA.md) 和 [GW-BSE](BSE.md) 通过 [`SCFBands`](../io/scf.py) 读取内存中的基态能带和轨道。两者的 TDA 解都能转换为 [`ExcitonSector`](src/excitons.py)，供 STE 和 QED 共用。LR-TDDFT 还支持激子特征标、激发态解析力和速度矩阵。

源码位于 `lr-mbpt/` 下的 [src/](src/)。仓库根目录的 `lr` 符号链接提供 Python 包名，导入与命令行入口使用 `lr.finite_q`、`lr.bse` 等。以下命令都在 naolab 根目录执行。

也可以从 [naolab 的 SCF 数组](../dft/README.md#内存接口)直接调用 `FiniteQTDA.from_scf(state, q)`。这条路径包括标量单重态和共线自旋守恒的 TDA，支持 $q=0$ 及有限 $q$。

先按 [积分库安装说明](../ao/README.md#安装) 配置环境。局域与半局域核使用 [Libxc](../xc/README.md)，除 HF 外的解析力需要 KXC。杂化计算的内存积分需要启用 `ModuleRI` 并安装 [pylri](../pybind11/README.md)。[求解器与初猜](../linalg/README.md) 给出谱和 Z-vector 方程的收敛判据。

## 从 SCF 到指定振幅的解析力

实 Γ 点的闭壳层单重态和共线自旋守恒 TDA 均支持 LDA、PBE、HF、PBE0、HSE 和[通用 RSH](../dft/README.md)。要求全带基态、整数占据、模守恒赝势、无 NLCC。活性窗口只限制 TDA。解析力包括跨越占据和虚轨道窗口边界的旋转响应，不能切开简并轨道组。两自旋的全带 Z 方程联合求解。多 k 点解析力仍限闭壳层 LDA 和 HSE。

```python
from dft import run_scf
from lr.gamma_force import GammaForce

state = run_scf("relax/examples/water", forces=True)
op = GammaForce.from_scf(state, nvirt=2)
roots = op.solve(nroots=2)
part = op.excitation_forces(roots.amplitudes[0])
total = state["forces_Ry_per_bohr"] + part.forces[0]
```

`from_scf` 也接受 SCF npz 路径、SCFBands 和原生 ABACUS 计算目录。闭壳层振幅顺序为 (root, occupied, virtual)。开壳层的每个根使用一维向量，按上、下自旋拼接，各块内虚轨道下标变化最快。两种情况都可以传入单根或一批振幅，包括简并态的实线性组合。新接口返回的激发能和残差用 Ry，激发能的力及分项用 Ry/Bohr。原生对照入口 `force_components` 继续返回 eV/Å。

`nspin=2` 自动使用非限制性 TDA。传 `unrestricted=True` 可从 `nspin=1` 基态构造两自旋通道。`nocc` 和 `nvirt` 分别从每个通道的 HOMO 向下、LUMO 向上取态。传一个数时两自旋取相同数目，传两个数时依次指定上、下自旋。`roots.spin_amplitudes[s]` 的形状为 (root, k, occupied, virtual)。

核对杂化泛函的有限差分时，建议在 SCF 输入中将 `exx_c_threshold` 和 `exx_v_threshold` 设为零，导数阈值默认随之取零。若显式设置了 `exx_c_grad_threshold`、`exx_v_grad_threshold`，也要同时收紧。独立筛选积分和导数可能使解析力与能量差分有可见偏差。

## Casida 与 Z-vector 的求解方式

LR-TDDFT 目前求解 Casida 方程的共振 TDA 块。默认按需作用算子，求激子态和计算解析力可以分开。求解方法与 MPI 的 `--distributed` 数据布局独立。

| 入口 | 默认 | 显式矩阵与直接求解 |
|---|---|---|
| `FiniteQTDA.solve(nroots)`、`WaterTDA.solve(nroots)` | 迭代求低根 | `solver="direct"` |
| `lda_force.force_components`、`hse_force.force_components` 中的 Casida | `casida_solver="iterative"` | `casida_solver="direct"` |
| 同一次力计算的 Z 方程 | `z_solver="iterative"` | `z_solver="direct"` |

命令行对应 `--casida-solver` 和 `--z-solver`。两种求解器都接受 `iterative` 或 `direct`。例如 `--casida-solver direct` 单独用于解析力时，程序只显式构造活性 TDA 矩阵，Z 方程仍在完整占据–空带空间迭代。只求激子态时使用 [有限动量入口](FINITE_Q_TDA.md) 或 [实 Γ 点的 `--solve-only`](HYBRID_TDA.md)，无需生成力的积分导数。

部分谱优先使用带逆能隙预条件的 LOBPCG。试探块相对空间过大时改用 `eigsh`。全谱和复数问题中只差一根的情形（$n_\mathrm{roots}=N-1$）使用稠密对角化。Z 方程默认从零开始用 MINRES。[初猜、算法限制与残差检查](../linalg/README.md)

## 算例与参考计算

| 入口 | 用途 |
|---|---|
| [GW 与静态 BSE](BSE.md) | 从标量或 SOC 旋量 SCF 和 pyabacus RI 积分计算准粒子能量，再求零动量和有限动量的完整 BSE 或 TDA。 |
| [裸激子的一体算符投影](src/excitons.py) | `ExcitonBasis.scattering(q, p)` 将 $k\to k+q$ 的算符投影到 $Q\to Q+q$ 的激子块。供[自陷激子](../ste/README.md)和[激子极化激元](../qed/README.md)共用。 |
| [核的 AO 移动响应](src/kernel_motion.py)与[价导带转动](src/kernel_rotation.py) | [STE](../ste/README.md#核导数与投影) 的三个级别共用价导带转动，L2 还包含核两侧的 AO 平行输运及二阶交叉项。 |
| [有限 $q$ 的 LR-TDA 与激子特征标](FINITE_Q_TDA.md) | 从一份基态计算 $k\to[k+q]$ 单重态，直接将复振幅和轨道交给 stateid 分析 $q$ 小群。含 LiF 算例与原生超胞对照。 |
| [pylri](../pybind11/README.md) | 原生 LibRI 的实数 $\Gamma$ 点交换收缩。固定几何保存 $C,V$，每次传入有向 AO 跃迁密度，返回带符号的交换响应。 |
| [Si 原胞多 $k$ 点 LR-TDA](SI_MULTIK_TDA.md) | 逐 rank 与原生 $h(R)$ 的二维块循环分布和矩阵值对照，独立复算 24 个单重态 RPA 激发能。 |
| [HF 与 HSE06 TDA](HYBRID_TDA.md) | 用同一 H₂O 基态对照原生激发能和完整 TDA 矩阵，可读取 ABACUS 导出的积分，也可用 pyabacus 在内存生成。 |
| [RI 积分与导数对照](test/check_ri_integrals.py) | 逐块比较 ABACUS 与 pyabacus 的 $C,V$，对三个方向的 $dC,dV$ 做原子位移差分。 |
| [局域赝势的 AO 位移导数](../ao/grid.py) | 在实 $\Gamma$ 点逐个原子和方向构造 $\partial H_\mathrm{ion,loc}/\partial R$，激发态力可直接收缩两项。 |
| [LDA 激发态解析力](LDA_FORCE.md) | 用 Z-vector 计算激发能和总激发态能量的解析力，并和原生实现及 18 个位移单点对照。 |
| [HSE06 激发态解析力](HSE_FORCE.md) | 从纯 KS 基态重建两个单重态的 Z-vector 力，局域赝势在倒空间求导，短程交换使用 LibRI 的解析导数。 |

水分子和 Si 入口中的 `repo` 是包含 [tests/](../tests/README.md) 的数据根目录，在 naolab 中传 `.` 即可。读取已有基态时，保留 `INPUT.info` 中指定的轨道和赝势路径。生成新的原生参考需要支持相应功能的 ABACUS 可执行文件。Si 的插桩对照还需要原生 Ninja 构建目录，详见 [Si 多 $k$ 点对照](SI_MULTIK_TDA.md#复现)。

[实 Γ 点的 Hartree 与 LDA 对照](test/lr_tda_hartree.py)读取 H₂O 的基态，用 pyabacus、SciPy 和可选的 Libxc 复算 RPA/LDA 单重态 TDA 激发能。对已有的 `ks-lr` 输出执行 `.venv/bin/python -m lr.test.lr_tda_hartree . /path/to/water`。

## 单元测试

[测试目录](test/) 包括求解器、动量折叠、轨道相位、并行通信和原生对照。特征标测试需安装带 `symmetry` 依赖的 stateid。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest lr.test.test_solvers lr.test.test_finite_q lr.test.test_parallel periodic.test.test_domain
mpiexec -n 2 .venv/bin/python -m unittest lr.test.test_parallel periodic.test.test_domain
```

## Velocity matrices

从已收敛的标量 LCAO 基态生成 LibRPA 格式的 `velocity_matrix.txt`。使用 `nspin 1`、`out_wfc_lcao 1` 和 `symmetry -1`，单个 Γ 点也可用 `gamma_only 1`。保留输入结构、轨道、UPF 和 SCF 目录。运行不需要 `out_hsr`、`out_mat_r`、`out_ri_cv` 或原生 RPA 输出。位置积分使用 SciPy 的 `sph_harm_y`。含 EXX 的计算需要启用 `ModuleRI` 并安装带周期接口的 [pylri](../pybind11/README.md)。

```bash
.venv/bin/python -m lr.velocity /path/to/scf --output velocity_matrix.txt
```

[外层选择和 KS 投影](src/velocity.py)提供 `ao_velocity(g)` 和 `ks_velocity(g)`，其中 `g = ScalarOrbitals(case)`，也可直接传入 LR 的 `PeriodicOrbitals`。Python 数组按 $k$、方向、bra、ket 排列，单位为 Hartree·Bohr。文本输出按 ABACUS 的列优先顺序写出全部已保存能带，单位为 eV·Å。

| `--method` | [AO 计算](../ao/velocity.py) |
|---|---|
| `auto` | 默认读取 SCF 的实际交换比例。没有 EXX 时优先选 `semilocal`，减少有限 AO 空间投影的误差。有 EXX 时选 `full`。 |
| `semilocal` | `semilocal_velocity` 直接算动量和非局域赝势对易子。对每个投影子镜像，先把位置积分的原点移到该投影子中心，再做 Bloch 求和。此路径对应原生 `rpa_out_vel`，强制使用它会省略 EXX 对易子。 |
| `full` | `full_velocity` 使用 $H,S,\partial_k H,\partial_k S,r$。外层从波函数重建密度，计算局域离子势、Hartree 势、局域 XC 和可选的 RI 交换。支持 LDA、PBE、HF、PBE0 和 HSE，局域 XC 目前要求无 NLCC。可用 `--libxc` 指定动态库。 |

[基态交换](src/periodic_exchange.py)要求完整、等权、以 Γ 为中心的规则 $k$ 网格，以及满足时间反演对称的密度。每个 rank 只提供自己负责的原子行，原生 LibRI 保留平移指标。格点积分与交换都在折叠后归约，最终 AO 和 KS 矩阵在各 rank 上完整保存。偶数网格上等距的两个边界镜像可产生相同的 $H(k)$ 和不同的导数。`hamiltonian` 保留 ABACUS 的最近镜像选择，`full_velocity` 默认对两个方向取厄米平均。比对原始公式可传 `hermitian=False`。

[原生验收](test/verify_velocity.py)在三点 H₂ 上逐项比较含 p 轨道的 `rpa_out_vel` 文件，最大差为 $1.20\times10^{-6}$ eV·Å 以内。对 HF、HSE、PBE0，独立折叠原生 $H(R),S(R),r(R)$ 并用本征值计算 KS 对易子。三点算例和额外的两点 HSE 算例中，速度最大差为 $3.31\times10^{-7}$ Hartree·Bohr 以内。测试使用 ABACUS 的 FFT 双中心表。

```bash
.venv/bin/python -m lr.test.verify_velocity --abacus /path/to/abacus --pp-orb tests/PP_ORB
OMP_NUM_THREADS=2 mpiexec -n 2 .venv/bin/python -m lr.test.verify_velocity --reuse
```

## LR 的 MPI 与 OpenMP 混合运行

实 $\Gamma$ 点闭壳层的 RPA、LDA、HF 和 HSE TDA，以及 LDA、HSE 的 Z-vector 解析力，可以用同一份基态目录启动多个进程。安装与启动器使用同一 MPI 实现的 mpi4py 和 pylri。每个 rank 分配足够的 CPU 核，例如 Slurm 申请 `--ntasks=2 --cpus-per-task=2`。下面从已有的 HSE 纯 KS 基态计算前两个单重态的总力，要求基态保存了全部 KS 轨道。

```bash
ks=/path/to/hse-ks
xc=/path/to/libxc.so
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 .venv/bin/python -m lr.hse_force . "$ks" --nvirt 2 --nroots 2 --libxc "$xc"
```

默认模式的外层 MPI 按列分配 LOBPCG 试探向量，按激发态分配 Z-vector 与力。选择显式矩阵时还会分配矩阵列。rank 0 生成一次几何 RI 张量并广播，在每个 rank 中 Gint 和 LibRI 使用原生线程并行。上述 BLAS 线程设置用于把 OpenMP 内核与 BLAS 各自的线程数区分开。所有 rank 均得到完整的根和力。每个 rank 保存一份 RI 几何和 AO 网格，Hartree 卷积使用本地 SciPy FFT。单次交换收缩需要跨 rank 分布时，pylri 另外接受显式的 MPI 通信器。[任务分配](../linalg/parallel.py) · [LibRI 通信器接口](../pybind11/README.md)

在装有 CUDA 版 pyabacus 和 pylri 的节点上，给 HSE 命令加 `--device cuda`。Fisherd 作业 2418 使用两个 rank 共用一张 RTX 3090，每个 rank 均运行了 Gint 与 DDLA 的 CUDA kernel。使用多张卡时，可以由启动器对每个进程设置单卡可见。当多卡同时可见时，Gint 与 LibDDLA 0.0.7 使用相同的节点内进程序号选卡。真实设备验收覆盖同节点单卡。[GPU 验收](HSE_FORCE.md)

要复查串并行一致性，先保存单进程、单线程基准，再逐项比较能量、Z 残差、基态力、六项激发能导数及总力。下例在所有 rank 上检查结果。

```bash
checks=$(mktemp -d)
OMP_NUM_THREADS=1 .venv/bin/python -m lr.test.verify_mpi hse-force . "$ks" \
    --nvirt 2 --libxc "$xc" --write-reference "$checks/hse.npz"
mpiexec -n 2 .venv/bin/python -m lr.test.verify_mpi hse-force . "$ks" \
    --nvirt 2 --libxc "$xc" --reference "$checks/hse.npz"
```

`verify_mpi` 也支持 HF/HSE 的 `tda` 和按原生输入选取跃迁窗口与根数的 `lda-force`。需要核对物理参考时，使用带原生分项和 18 个位移的验证程序。[HF/HSE TDA](HYBRID_TDA.md) · [LDA 解析力](LDA_FORCE.md) · [HSE 解析力](HSE_FORCE.md)

### CPU 格点并行

[GridDomain](../periodic/domain.py) 把每个 MPI 进程的线程预算传给 `scipy.fft` 的 `workers`，大网格的 [Libxc 调用](../xc/README.md#libxc-接口)按格点分块。两者使用各自的工作线程，Gint 和 LibRI 使用 OpenMP。每进程的非 OpenMP 工作线程数取 `OMP_NUM_THREADS` 的第一项，并受 `OMP_THREAD_LIMIT` 和进程可用 CPU 亲和集限制。未设置时取 1。运行多进程任务时给每个 rank 绑定足够的核，建议保持 BLAS 单线程。

实 $\Gamma$ 的 LDA 解析力和 HF/HSE 响应使用 `rfftn`、`irfftn`，沿 $z$ 存储 $\lfloor N_z/2\rfloor+1$ 个频率。分布式模式先压缩再转置。对实输入 $f$，原有算法取 $\operatorname{Re}\mathcal F^{-1}[M(G)\mathcal Ff]$。为使半谱结果相同，Hartree 和梯度的乘子改用

$$
M_{\rm real}(G)=\frac{M(G)+M(-G)^*}{2}.
$$

这里的 $-G$ 按 FFT 网格取余，偶数轴的 Nyquist 坐标映回自身。斜晶胞中同一对网格指标的截断掩码也可能不同。复跃迁密度的 `FiniteQTDA` 始终使用完整复谱，包括 $Q=0$。[串行和 MPI 检查](../periodic/test/test_domain.py)覆盖奇偶网格、非正交晶胞和向量场。

### 分布式网格、RI 和 AO 矩阵

在上述命令后加 `--distributed`，同一通信器的 rank 合作完成一个试探向量的运算。RPA、LDA、HF、HSE TDA 及 LDA、HSE 解析力均支持该选项。实空间沿 x 分片，局部二维 FFT 后用 MPI Alltoallv 转置到 y 分片，完成第三维 FFT。Libxc 使用本地场。电荷归一化和力使用全局归约。默认的 Z 和 TDA 迭代都通过集体算子乘法完成。显式矩阵模式也可使用该布局，构造每列时全部 rank 协作，稠密求解仍需要相应的矩阵内存。

```bash
mpiexec -n 4 .venv/bin/python -m lr.hse_force . "$ks" --distributed \
  --nvirt 2 --nroots 2 --libxc "$xc"
```

`generate_ri_integrals(..., partition=(rank, size))` 按第一原子划分 $C,V,dC,dV$，每个 rank 将自己的块交给 `RIExchange(..., comm=comm, partitioned=True)`。使用旧的 Cs/Vs 文本输入时仍由根进程读完整文件。内存路径保留每进程的径向表，LibRI 在收缩前会再按数据依赖通信。CUDA Gint 与 LibRI 的设备可分别指定。一张 GPU 同时供多个分片使用时可运行 `--distributed --device cuda --exchange-device cpu`。LibRI 的多 rank CUDA 交换要求节点上有足够可见设备。

调用 Gint 的程序可以直接使用 `DistributedGridIntegrator`。构造时给 MPI 通信器、二维进程网格及 AO 块宽。此后 `density(dm_local)` 和 `local_matrix(v_local)` 直接接受或返回当前进程的 Γ 点 AO 子矩阵，`density_from_blocks` 与 `local_blocks` 对应带平移的 $D(\mathbf R),h(\mathbf R)$。只有直接访问网格数组时才需用 `grid_slice` 定位。原生 Gint 负责积分，pyabacus 缓存重分布索引，数据通过 mpi4py 的数值缓冲区搬运。分布式 LR 在 Gint 和 pylri 上选择相同的 AO 进程网格及块宽。本地构造有向密度，直接投影两个积分器返回的 AO 片段，归约 MO 结果。LDA/HSE 力按同一组行列计算 $dS,dT,dV_\mathrm{NL}$，与本地密度收缩后归约原子力。当前 KS 系数、试探向量和力工作流中的 MO 矩阵仍在每个 rank 保存。[分块交换接口](../pybind11/README.md#二维块循环-ao-输入输出) · [双中心导数](src/lda_force.py)

H₂O 的 $80^3$ 网格在四个 rank 上的实空间数组各为 $20\times80\times80$，倒空间为 $80\times20\times80$。23 个 AO 取块宽 8，二维进程网格中四块的形状为 $(15,15),(15,8),(8,15),(8,8)$。四个 rank 分别生成 3、3、3、0 个 $C$ 块。空分片也参加随后的集体收缩。

H₂O 的四进程、每进程两线程 CPU 回归中，分布式 LDA 与 HSE 总力对单进程基准的最大绝对差分别为 $1.18\times10^{-12}$ 与 $3.52\times10^{-8}$ eV/Å。Fisherd 作业 2420 的四进程 CUDA Gint 回归核对了有向密度、Γ 折叠矩阵以及保留平移的块。两进程的完整 HSE 力使用 CUDA Gint、CPU 分布式 LibRI，共用一张 RTX 3090，对单进程 CUDA 基准总力最大差为 $1.96\times10^{-8}$ eV/Å。

分块交换和 AO 导数接通后，CPU 四进程、每进程两线程的 H₂O 测试逐项比较了 LDA、HSE 的两个激发态及其力。HF（读文件）和 HSE（内存拟合）的双进程 TDA 矩阵对原生八维矩阵的最大误差分别为 $6.91\times10^{-9}$、$6.09\times10^{-9}$ Ry。pylri 测试覆盖非对称 AO 密度、空 AO 分片、反序子通信器、局部异常和两种交换力密度。[交换回归](../pybind11/test/test_exchange.py) · [力分项对照](test/verify_mpi.py)

### 多 $k$ 点解析力

`lr.periodic_force.PeriodicForce.from_scf(state, nvirt=...)` 接受 SCF 字典、SCFBands 或 NPZ。用 `roots = op.solve(nroots, initial_guess=...)` 求解，再把选中的 `roots.amplitudes` 传给 `op.excitation_forces`。振幅的轴是根、$k$、占据轨道、活性空轨道。方向性跃迁密度采用 FiniteQTDA 的电子行约定。静态 Z 方程按实部和虚部分块求解，力的单位为 Ry/Bohr。仅支持 $q=0$ 闭壳层 LDA 和 HSE，全带，无 NLCC。多 $k$ 点 HSE 使用均匀 Γ 中心网格。基态 HSE 响应在 $|\nabla\rho|^2\le 10^{-20}$ 或 Libxc 原始二阶导非有限的格点局部回退到 LR 系数，其他格点保持原始曲率。实 Γ 的标量 HSE 接口读取原生文件时保持整格回退约定，读取内存状态时按格点处理。

[多步结构优化、态投影和简并组平均](../relax/README.md)

### 自旋守恒跃迁窗口

`FiniteQTDA.from_scf(state, q, nocc=(5, 3), nvirt=(6, 8))` 显式选择上、下自旋的占据和空带数。两组分别从各自的 HOMO 向下、LUMO 向上计数。也可传单个正整数给两个通道相同的态数，省略时保留可用能带。INPUT 和命令行可用空格分隔两个数，例如 `nvirt 6 8` 或 `--nvirt 6 8`。要对齐 ABACUS 的多数自旋窗口，少数自旋的占据数减去自旋粒子数差的绝对值，空带数相应增加。

`nspin=2` 自动使用联合的 updown 空间，包括零净磁矩体系。`unrestricted=True`、INPUT 的 `lr_unrestricted 1` 或 `--unrestricted` 也能将标量基态展开为两套轨道。`sector.space.blocks` 描述每个非空自旋通道的行区间和带窗口，`roots.spin_amplitudes[s]` 的轴依次为根、空穴 $k$、占据带和空带。归一化与态选择都在联合空间进行。
