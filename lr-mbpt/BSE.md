# 从 pyabacus RI 积分求 $G_0W_0$ 和静态 BSE

[工作流](src/bse.py) · [GW 绑定](../pybind11/librpa/gw.cpp) · [静态屏蔽绑定](../pybind11/librpa/screening.cpp) · [LibBSE 绑定](../pybind11/libbse/bse.cpp) · [H₂ 输入](examples/bse_h2) · [回归测试](../pybind11/test/test_gw_bse.py)

从闭壳层标量或含 SOC 的双分量旋量基态出发，先计算对角 $G_0W_0$ 准粒子能量，再求完整静态 BSE 或 TDA。输入和中间矩阵都在内存中传递。支持单进程和 MPI + OpenMP 并行。当前使用时间反演对称的绝缘体、完整等权的 Γ 中心网格、整数占据和空带。体系规模受稠密 BSE 求解器的内存限制。

LibBSE 的[标量有限动量分支](https://github.com/maki49/LibBSE/tree/pr/finite-q)和[含旋量的分支](https://github.com/maki49/LibBSE/tree/feat/finite-q)在 $Q=0$ 和有限 $Q$ 都能计算四个核。$Q$ 用倒格矢分数坐标表示，必须使 $k+Q$ 仍落在输入网格上。可通过 `pylri.mbpt.finite_q` 查询绑定的能力。使用只提供垂直跃迁的上游版本时，有限 $Q$ 会自动回退到 Python 稠密 RI 收缩。

LibBSE 原生命令行在有限 $Q$ 下省略 `bse_tda` 会默认 TDA。标量分支从 [`971c7ef`](https://github.com/maki49/LibBSE/commit/971c7ef4d8894dba9280ca6c54e0500d06c83e3c) 起支持 `full` 和 `both`，从 [`78f63f6`](https://github.com/maki49/LibBSE/commit/78f63f65b271d5113d4bff2b8ccdb495d4d645fc) 起允许绑定一次求解正负两个频率分支。

Python 的 [`solve` 和 `solve_many`](src/bse.py) 默认计算完整静态 BSE。传 `tda=True` 可改用 TDA。`solver="auto"` 在绑定支持当前通道时优先用 [LibBSE 分布式 ELPA](../pybind11/libbse/solver.cpp)，否则用 NumPy/SciPy。显式传 `solver="elpa"` 时缺少支持会报错，`solver="numpy"` 可复核结果。两个完整 BSE 求解器均要求稳定性矩阵正定。`nstates` 可指定每个 $Q$ 需要的最低激发态数，默认返回全部。返回值的 `backend` 标记核的来源，`solver` 标记实际求解器。

## 编译

先装好带 ModuleRI 的 [pyabacus-int](../ao/README.md)、SciPy、Libxc 和 [pylri 的基础依赖](../pybind11/README.md#编译和验证)。另外需要 Fortran 编译器、MPI 和 ScaLAPACK。下例使用 Intel MPI、oneMKL、GNU C++ 和 ifx，需先加载 oneAPI 环境。从仓库根目录执行，已有源码时可跳过相应的 clone。H₂ 算例的轨道文件通过相对链接读取，使用外部安装的 pyabacus 时也需要执行 `git submodule update --init pyabacus-int`。

```bash
git clone https://github.com/AESM-Group/LibRPA.git "$HOME/LibRPA"
git clone -b pr/finite-q https://github.com/maki49/LibBSE.git "$HOME/LibBSE"
git -C "$HOME/LibRPA" checkout 217c3053488a6ade0e51ccc3d97e9e6df042b1ce

LIBRI_DIR="$HOME/LibRI" LIBCOMM_DIR="$HOME/LibComm" CMAKE_BUILD_PARALLEL_LEVEL=6 \
  .venv/bin/python -m pip install -Ccmake.define.PYLRI_BSE_ELPA=ON \
  -Ccmake.define.CMAKE_Fortran_COMPILER=mpiifx \
  -Ccmake.define.BLA_VENDOR=OpenBLAS ./pybind11
```

- `PYLRI_BSE=ON` 包含 GW，默认从 `~/LibRPA` 和 `~/LibBSE` 编译。可通过 `LibRPA_ROOT` 和 `LibBSE_ROOT` 指向其他源码目录。默认给 `pylri.mbpt` 使用 LibBSE 随附的 LibRI、LibComm、cereal 和 greenX。传入 `-Ccmake.define.LibBSE_LibRI_ROOT="$HOME/LibRI"` 可让 LibRPA 和 LibBSE 共用自定义 LibRI，已用 `afa2e06` 验证。交换扩展仍使用 `LIBRI_DIR` 和 `LIBCOMM_DIR`。
- 单独启用 `PYLRI_GW=ON` 时可计算 GW 和静态屏蔽，只需要 LibRPA，它会准备指定版本的依赖。两个开关都默认关闭。要同时使用 [LibGDLA](../pybind11/LIBGDLA.md)，还需加入其构建选项。
- `PYLRI_BSE_ELPA=ON` 同时启用 BSE 和 LibRPA 的 ELPA 依赖。LibRPA 可从配套源码构建 ELPA，也可用 `-Ccmake.define.ELPA_PATH=/path/to/prefix` 指定与当前 MPI、OpenMP 运行时兼容且支持实反对称求解的安装。使用本机 Intel OpenMP 版 ELPA 时，C++ 编译器也选 `mpiicpx`。使用 MPI 版 ELPA 时，需 [`e8dfab0`](https://github.com/maki49/LibBSE/commit/e8dfab09ac54d9a8a25023eb56edab098bace667) 或更新版本才能在其他阶段开多线程。检查 `getattr(pylri.mbpt, "distributed_bse", False)` 可确认是否编入分布式求解器。
- 仅需 NumPy 求解时可改用 `PYLRI_BSE=ON`，也兼容原含旋量分支 `05a6232`。该版本支持旋量核，缺少新版分布式接口。标量分支使用旋量输入时默认回退到稠密 RI 和 NumPy。
- GW 调用 LibRPA 的 C API。静态屏蔽调用 LibRPA 的内部 C++ 接口，LibBSE 从源码接口取得 `Dataset`。启用 BSE 的 ELPA 后，GW 和静态屏蔽中的库仑矩阵仍用 ScaLAPACK。整个工作流无需启动两个库的可执行程序。

## 运行

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m lr.bse lr-mbpt/examples/bse_h2 --q 0 0 0 --q 1/3 0 0 --q 2/3 0 0
mpiexec -n 2 .venv/bin/python -m lr.bse lr-mbpt/examples/bse_h2 --solver elpa --nstates 2 --q 1/3 0 0 --q 2/3 0 0
.venv/bin/python -m lr.bse lr-mbpt/examples/bse_h2 --spin triplet --tda
.venv/bin/python -m lr.bse dft/examples/si-soc --spin spinor --tda
.venv/bin/python -m unittest discover -s pybind11/test -p test_gw_bse.py -v
```

`--libxc` 可以指定动态库路径。重复使用 `--q` 共用一次 SCF、GW 和静态屏蔽。命令行输出 eV，下面的 Python 接口返回 Hartree。

```python
from dft import run_scf
from lr.bse import GWScreening

state = run_scf("lr-mbpt/examples/bse_h2", project_vxc=True)
model = GWScreening(state, lcao_ecut=60., nfreq=16)
gw = model.g0w0()
momenta = [[0, 0, 0], [1/3, 0, 0], [-1/3, 0, 0]]
for states in model.solve_many(gw["qp"], momenta, tda=False):
    print(states.q, states.backend, states.solver, states.energies, states.residuals)
model.clear_bse_cache()
```

`project_vxc=True` 用最后一轮 SCF 的 XC 势求出含空带的 `vxc_Ry`。工作流将其和 KS 能量由 Ry 转为 Ha。`gw` 的 `exx`、`sigc_re`、`sigc_im`、`qp` 均按 `(k, band)` 排列。`states.x` 和 `states.y` 的每一列对应一个激发态，行按 `(k, v, c)` 依次展开，$c$ 变化最快。完整 BSE 中 $X$ 对应 $Q$，$Y$ 对应 $-Q$，归一化为 $X^\dagger X-Y^\dagger Y=I$。

## 旋量与 SOC

[Si 算例](../dft/examples/si-soc)使用全相对论赝势、`nspin 4`、`lspinorb 1` 和 `noncolin 1`。该算例仅有 Γ 点。计算有限 $Q$ 时，需要在 `KPT` 中提供对 $Q$ 平移封闭的完整网格。`--spin` 选择 BSE 通道，SOC 由基态输入控制。省略 `--spin` 或传入 `spin=None` 时按下表自动选择。`states.spin` 记录求解通道。

| 基态 | `coefficients` 的轴 | 每个占据态的电子数 | BSE 通道 | 交换系数 $\alpha$ |
|---|---|---:|---|---:|
| `nspin=1` | `(k, AO, band)` | 2 | `singlet`（默认）、`triplet` | 2、0 |
| `nspin=4` | `(k, 2, AO, band)` | 1 | `spinor` | 1 |

旋量的能量、占据和投影 XC 势各有一套。`model.data["wfc"]` 按 `(k, 2, band, AO)` 传给 LibRPA，带数最多为 $2N_{\rm AO}$。应保留完整的简并子空间。每个 RI 密度顶点对匹配的自旋分量求和，再用 $V$ 或 $W$ 收缩两个顶点。省略中心和晶胞相位后，顶点为

$$
B_{mn}^{P}(k,l)=\sum_{\mu\nu s}C_{ks\mu m}^* R_{\mu\nu}^{P} C_{ls\nu n}.
$$

屏蔽和 BSE 核均使用旋量波函数，保留不同分量在两个顶点间的交叉项。参见 [Barker 等，式 (24)、(25)](https://arxiv.org/pdf/2206.00808#page=14)。这里的 GW 自能取 KS 带对角元，BSE 解保留全部带对的耦合。

更新 [LibBSE](https://github.com/maki49/LibBSE/commit/05a623251032be5e74dc9625408bfc88004b2234) 后应重编译 `pylri`。`pylri.mbpt.spinor_gw` 和 `pylri.mbpt.spinor_bse` 分别标识旋量 GW 和原生旋量 BSE 能力。旧绑定缺少相应属性时按不支持处理。已有准粒子能量时，`solve_many` 可以用 Python 稠密收缩补足缺失的旋量核。显式调用 `libbse_kernels` 和粗网格屏蔽插值都需要原生旋量支持。

## MPI 与 OpenMP

~~~bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 4 .venv/bin/python -m lr.bse lr-mbpt/examples/bse_h2 --q 0 0 0 --q 1/3 0 0 --q 2/3 0 0
mpiexec -n 4 .venv/bin/python -m unittest discover -s pybind11/test -p test_gw_bse.py -v
~~~

`mpi4py` 与扩展必须链接同一个 MPI 实现，线程支持级别须为 `MPI_THREAD_MULTIPLE`。绑定的 `mbpt.mpi` 标志表示支持多进程。当前使用 `MPI.COMM_WORLD`，所有进程需要按相同顺序创建 Dataset、计算和访问缓存，使用相同的网格、带能量、自旋、动量顺序和求解选项。独立调用底层绑定也遵守这一约定。

| 阶段 | 分工与结果 |
|---|---|
| SCF 和 RI | SCF 沿用实空间网格并行，各进程得到完整 KS 态。进程 $r$ 只为 $i \bmod P=r$ 的原子计算 RI 行，$P$ 为进程数。允许进程没有本地行。`model.cs`、`model.vs` 保存本地块。 |
| GW | 对局部 $V(R)$ 作傅里叶变换并归约为各进程完整的 `model.vq`。LibRPA 按上三角原子对分配，每对保存所有 $q$。LibRI 负责系数通信。解析延拓与准粒子迭代按 $k$ 点分工，聚合后各进程得到完整的带能量。 |
| 静态屏蔽 | 绑定将 $W_c$ 的 BLACS 块和 $V$ 的原子对块按行分批归约。每个进程保留所有 $q$ 上一段连续的辅助基行，在本地逆变换出这部分 $W(R)$。 |
| BSE 核 | 满足节点共享条件时，单节点上各进程直接把自己的行写入共享窗口。跨节点或采用 LibRI 原子分块时，每次汇集一个 $R$，分别写入本节点的窗口或取出本进程所需的原子块。核矩阵按二维块循环分布。 |
| 分布式 ELPA | 核按 BLACS 局部块缓存。原生绑定逐块组装矩阵，检查两个 $A$ 厄米及 $B_Q=B_{-Q}^T$，再分布式对角化并计算本征残差。只有请求的振幅在返回 Python 时汇总到各进程。 |
| NumPy | 进程 0 取得完整矩阵并对角化，再广播能量、振幅和残差。可作为小体系的独立对照。 |

从 LibBSE [`17d11be`](https://github.com/maki49/LibBSE/commit/17d11be6409621c9da8bdda6a2304a7c50fcb14b) 起，标量有限 $Q$ 可以按节点共享 AO 到 MO 变换结果。每个进程都能访问全部原子和轨道、且可分配的 $k$ 点对足够时，日志显示 `node-shared AO->MO coefficients`。否则自动按 LibRI 原子和 $k$ 点分块。屏蔽收缩按左右两侧的尺寸选择矩阵相乘顺序。

使用 [`ca473c7`](https://github.com/maki49/LibBSE/commit/ca473c7a262f18688d0551d11db75b832fa04d83) 或更新版本重编绑定后，可用 `getattr(mbpt, "shared_bse_input", False)` 检查新接口。零动量和有限 $Q$ 共用相同的存储规则。

- 静态 $W(R)$ 在共享路径上每节点存一份，扫描时按传递动量 $q$ 插值并收缩。工作流直接从 `model.vq` 读取对应的 $V(Q)$。底层接口未传 `vq` 时，每节点保存一份 $V(R)$，切换 $Q$ 后按需变换。可用 `plan.shared_w`、`plan.direct_v`、`plan.shared_v` 核实实际选择。
- 设辅助基维数为 $M$。默认屏蔽对象的本地数据为 $N_q M m_r$ 个复数，$m_r$ 为进程 $r$ 分到的行数，最多 $\lceil M/P\rceil$。共享的 $W(R)$ 每节点约占 $16 N_R M^2$ 字节。各进程仍持有完整的 `model.vq`，LibRPA 计算响应时另需工作空间。
- 需要完整数组时，所有进程按相同顺序读取 `model.wq`。若已求解过，工作流会从分布式行收集 $W(q,0)$，复用已有的屏蔽和核。若先读取或替换 `model.wq`，后续求解按本地原子行逆变换这个数组。旧版绑定也走此路径。

令 $N=N_kN_vN_c$。ELPA 路径的 TDA 请求 $n$ 个本征矢，完整 BSE 需先越过负频段，故请求 $N+n$ 个本征矢。对角化依然需要分布式稠密存储。各进程返回的 $X,Y$ 各有 $N\times n$ 个复数，存储量随 `nstates` 线性增加。显式调用 `model.libbse_kernels` 也会把核恢复成各进程上的完整数组，生产计算可直接调用 `solve_many`。

`GWScreening(..., integrals=(Cs, Vs))` 接受各进程上的完整字典或上述按原子行划分的本地字典。`screened=(mesh, blocks)` 应传入各进程相同的完整粗网格块。直接调用底层 `Dataset` 时，缺省输入为完整字典。设置 `data["partitioned"] = True` 表示 $C$ 和 $V(R)$ 的每个块只有一个进程提供。`prepare_bse(..., partitioned_w=True)` 对 $W(R)$ 提出相同约定。显式调用 `model.libbse_kernels(q)` 或 `plan.kernels(q)` 会向所有进程返回稠密核。可用 `plan.kernels(q, root_only=True)` 限定只有进程 0 获得矩阵。

## 积分与屏蔽

首次调用时，`model.dataset` 建立一个 `pylri.mbpt.Dataset(model.data, model.cs, model.vq)`。同一模型的 `dataset.g0w0(vxc, nfreq)`、`dataset.static_screening(nfreq)` 和 `dataset.prepare_bse(vs, ws)` 共用一次 KS、RI 系数和库仑块的装载。输入按构造时的值保存。变更基态、基组或积分时请新建模型。GW 返回数组后释放动态响应和自能，静态计算可复用原子对分配和相同参数的求积网格。下列模块级函数仍可独立调用，每次创建临时 Dataset。

1. `GWScreening` 默认调用 `pyabacus.ModuleRI.RIIntegrator`。Spencer 球形截断半径由整个 Born–von Kármán 超胞体积决定。也可用 `integrals=(Cs, Vs)` 传入相同约定的完整原胞块。键为 `(i,j,R)`，两种张量的轴分别为 `(aux_i,ao_i,ao_j)` 和 `(aux_i,aux_j)`。传入多点数据时应保留原子对及其平移标签。
2. `pylri.mbpt.g0w0(model.data, model.cs, model.vq, model.vxc, nfreq)` 设置 KS 态和 RI 数据，让 LibRPA 在构造动态相关自能时准备交换项，随后求解准粒子方程。标量占据数为 2 或 0，旋量为 1 或 0，LibRPA 内部除以 $N_k$。费米能置于带隙中点。默认 16 个 minimax 节点并用 Padé 解析延拓。两能级单 Γ 点的最小和最大跃迁能重合，因而默认将拟合上限取为能谱跨度和 16 倍带隙中的较大者。用 `--nfreq` 和 `--minimax-emax`（Ha）检查收敛。
3. 静态屏蔽的独立接口是 `pylri.mbpt.static_wq(model.data, model.cs, model.vq, nfreq=16, minimax_emax=-1.)`。输入只需要 KS 数据、三中心 RI 系数和截断裸库仑矩阵，独立于 `g0w0` 和 `vxc`。输出是完整的 $W(q,0)$，以 Ha 计，形状为 `(nq, naux, naux)`，类型为 `complex128`，按输入网格顺序排列。静态屏蔽与动态 GW 分别计算，整个过程在内存中进行。

LibRPA 的 `TFGrids::generate_static_export` 使用 minimax 虚时间求积计算零频响应 $\chi^0(q,0)=2\int_0^\infty \chi^0(q,\tau)\,d\tau$。这里的 2 来自正负虚时间贡献，旋量体系也保留它。该路径已在时间反演对称的标量和旋量体系上验证。绑定在构造响应后只保留零频分量，调用 `compute_Wc_freq_q`，再补回 $V(q)$。这里的频率严格为零，数值误差来自有限求积。构造模型时的 `nfreq` 和 `minimax_emax` 控制动态 GW 和静态求积，单次传给 `g0w0` 的参数只覆盖该次 GW。默认静态路径避免构造 Python 轨道乘积大张量。LibRPA 在构造响应期间仍会分配与求积节点有关的工作空间。

`model.dense_wq` 用 Python 实现的 Adler–Wiser 求和做独立对照。未安装 `pylri.mbpt` 或旧绑定缺少 `static_wq` 时，`model.wq` 使用该实现。记 $B_{mn}(k,k+q)$ 为 $\psi_{mk}^*\psi_{n,k+q}$ 的辅助基系数，$f$ 已含自旋简并，$V(q)=\sum_R e^{2\pi i q\cdot R}V(R)$。只求和占据不同的态对。

$$
\chi^0(q,0)=\frac{1}{N_k}\sum_{kmn}
\frac{f_{mk}-f_{n,k+q}}{\epsilon_{mk}-\epsilon_{n,k+q}}
B_{mn}(k,k+q)B_{mn}^\dagger(k,k+q),\qquad
W(q,0)=[I-V(q)\chi^0(q,0)]^{-1} V(q).
$$

## BSE 核与求解

`pylri.mbpt.bse_kernels(data, Cs, Vs, Ws, q=Q)` 从实空间块构造交换和直接项 $(X_A,D_A,X_B,D_B)$，均含 $1/N_k$。有限动量分支的 `log_dir` 默认为空，整个链路不需要中间文件或临时日志。旧版 LibBSE 需要临时日志目录。按上表取 $\alpha$，构造 $A_Q=\Delta E_Q^{\rm QP}+\alpha X_A-D_A$ 和 $B_Q=\alpha X_B-D_B$。TDA 只对角化 $A_Q$。完整 BSE 同时构造 $A_{-Q}$，检查 $B_Q=B_{-Q}^T$，对稳定矩阵作 Cholesky 分解，要求它正定。

### 跨 $Q$ 复用

`model.solve_many(qp, momenta, spin=None, tda=False)` 按输入顺序返回结果，等价动量共享同一份结果。完整 BSE 同时请求 $Q$ 和 $-Q$ 时只对角化一次。$Q$ 扇区中能量为 $-\omega$ 的本征矢 $(X,Y)$ 对应于 $-Q$ 扇区中能量为 $\omega$ 的 $(Y^*,X^*)$。此关系只需要 $B_Q=B_{-Q}^T$ 和两个 $A$ 矩阵的厄米性，允许两侧正能谱不同。TDA 逐个求解不同的 $Q$。

- 底层分布式接口可先调用 `w = model.dataset.static_screening(model.nfreq, model.minimax_emax)`，再调用 `plan = model.dataset.prepare_bse(model.vs, w, vq=model.vq)`。屏蔽对象限原 Dataset 和原网格使用，`first_row` 和 `local_rows` 给出本地行区间，所有进程一起调用 `w.dense()` 可恢复完整数组。共享路径会借用传入的 $V(q)$，在 `plan.close()` 前应保持其内容不变。
- 也可传入实空间块 `plan = model.dataset.prepare_bse(model.vs, model.real_space(model.wq))`。两种接口都用 `plan.kernels(q, components=(True, True, True, True))` 计算核。四个开关按 $(X_A,D_A,X_B,D_B)$ 排列，跳过的项返回 `None`。只需一个直接项时可用 `(False, True, False, False)`。
- `solve` 和 `solve_many` 在首次使用同一份屏蔽时把 $W(q)$ 变换到 $W(R)$，建立原生对象并完成一次 AO 到 MO 变换。扫描只缓存最近一对 $\pm Q$ 的只读核，按需补算缺少的项。TDA 跳过 $B$，三重态跳过交换项。传入新的准粒子能量只改变对角项。返回的多组激发态仍需各自的存储空间。
- 换用另一份 `model.wq` 或另一个粗网格块字典会重建原生对象。原地修改屏蔽数据后需调用 `model.clear_bse_cache()`。若使用了节点共享的 AO 到 MO 系数，释放 MPI 共享窗口是集合操作。有循环引用或长期保留模型时，所有进程应按相同顺序调用 `model.clear_bse_cache()`，直接使用底层接口时调用 `plan.close()`。旧版 LibBSE 缺少 `prepare_bse` 时仍走单次核接口。

## 从粗网格插值静态屏蔽

`solve` 可直接接收粗网格的完整静态 $W(R)$。此时不求细网格的 $\chi^0$ 和 $W$。下面的 `coarse` 和 `fine` 均为 `GWScreening`，使用同一晶胞、原子顺序、辅助基顺序、库仑截断和单位，`qp_fine` 给出细网格准粒子能量。

```python
screened = (coarse.mesh, coarse.real_space(coarse.wq))
states = fine.solve(qp_fine, [1/4, 0, 0], screened=screened)
```

- 默认 Spencer 截断半径随网格变化。分别建立两个模型时需先核对截断约定，必要时用 `integrals` 传入匹配的积分。接口无法从裸数组判断辅助基和截断是否一致。
- 粗网格各方向的点数须整除细网格点数。也可传入外部 `(mesh, blocks)`，键为 `(i, j, R)`，值为以 Ha 计的辅助基矩阵，每个原子对和粗网格周期余类至多一份。绑定按原子对选最近周期像，调用 `set_screened_period`，启用偶数网格边界相位平均。它不会插值准粒子能量、波函数或裸交换积分。
- `coarse.wq` 已包含 $V$，Python 用逆傅里叶变换得到 $W(R)$。若改用外部来源的 $W_c(R,0)$，应先补回同一截断约定下的 $V(R)$。
- 批量路径在 LibBSE 内部修正傅里叶和，不依赖 LibRI 的 `screened_q_correction`。这里只暴露了边界平均，二维和三维解析长程模型需要额外输入，尚未接入 Python。

## 验收和限制

本机 H₂ 测试使用 8 Bohr 立方原胞、每个 H 一个 $1s$ 轨道和 $3\times1\times1$ 网格，完整单重态 BSE 的前三个根如下。

| $Q$ | 第一根 (eV) | 第二根 (eV) | 第三根 (eV) |
|---|---:|---:|---:|
| $(0,0,0)$ | 19.47517 | 30.47555 | 31.48080 |
| $(\pm1/3,0,0)$ | 22.62829 | 30.57689 | 31.38887 |

[测试](../pybind11/test/test_gw_bse.py)用独立的 Adler–Wiser 求和、显式实频 RPA 极点和留数核对 $W(q,0)$ 和相关自能。16 个 minimax 节点时，三点 H₂ 的静态屏蔽与直接求和的最大元素差约 $1.8\times10^{-12}$ Ha。三点 H₂ 的相关自能实部最大差约 $2\times10^{-6}$ Ha。再把三份原胞折叠成 Γ 点超胞，调用 LibBSE 构造所有跃迁，按总动量提取四个核。有限 $Q$ 与原胞直接收缩的最大差小于 $5\times10^{-16}$ Ha。测试还比较超胞直接对角化与三个动量扇区合并后的谱。插值测试从四点网格取两个静态屏蔽样本，与独立余弦插值在 $Q=(1/4,0,0)$ 的四个核及 TDA 能量比较，容差 $10^{-11}$ Ha。

多进程回归比较完整与分布式 RI 输入，覆盖空原子行、局部错误传播、跨进程缓存更新和振幅归约。三点 H₂ 比较直接读取 $V(Q)$、从共享 $V(R)$ 变换和稠密参考得到的四个核，容差为 $10^{-11}$ Ha。单 Γ 点的 H₂ 只有一个跃迁，用于检查空 BLACS 块。H₄ 在原晶胞的 $y=2,6$ Bohr 处放置两个 H₂ 分子，三点网格上有 12 个跃迁，用于检查多带索引。

固定同一次 H₂ 计算的准粒子能量和屏蔽，在 1、2、4 个进程各 2 个 OpenMP 线程下对照 ELPA 和 NumPy。比较 $Q=0,\pm1/3$ 的前两个单重态、三重态，覆盖完整 BSE 和 TDA，最大激发能差为 $2.22\times10^{-15}$ Ha。若独立运行两次命令行，差异还包含 SCF 和 GW 的数值波动。

一次固定 KS 输入的本机对照中，每个进程使用两个 OpenMP 线程。H₂ 和 H₄ 均计算 $Q=0,\pm1/3$，取 2、4 进程分别相对单进程的最大绝对差。

| 体系 | $W(q,0)$ (Ha) | 四个核 (Ha) | 准粒子能量 (Ha) | 完整 BSE 激发能 (Ha) |
|---|---:|---:|---:|---:|
| H₂ | 1.243e-14 | 2.22e-16 | 8.63e-7 | 1.188e-6 |
| H₄ | 3.73e-14 | 2.776e-16 | 7.379e-7 | 7.54e-7 |

多线程下 20 个节点的 Padé 延拓在重复运行中曾出现约 $10^{-5}$ Ha 的差异。复用测试采用 14、16 节点比较 GW，另用 20 节点检查静态屏蔽。

旋量回归对 H₂ 的每个 $(k,n)$ 双重态独立作复酉旋转。使用同一套准粒子能量时，三个动量的 TDA 和完整 BSE 都恢复了一套单重态和三套三重态。全相对论 Si 的 Γ 点测试独立检查交换自能、相关自能、静态屏蔽和四个核，并把 TDA 振幅传给 [STE 载流子密度](../ste/README.md)。另在 $2\times2\times2$ Si 网格上以四进程求解 $Q=0$ 和 $(1/2,1/2,0)$ 的完整 BSE，最大本征残差小于 $8\times10^{-15}$ Ha。

**这些数值用于接口回归。** 对 16 带 Si 使用 $3\times1\times1$ 粗网格时，静态屏蔽与稠密参考一致，但 16 节点 Padé 延拓在部分能带的实频相关自能与显式极点求和相差约 $0.15$ Ha，最低 TDA 激发能为负。应独立检查基组、空带数、频率网格、解析延拓、库仑截断和 $k$ 采样的收敛。这里未引入长波极限的介电矩阵头翼修正或金属部分占据。破坏时间反演的磁性体系尚未验证。显式收集的完整静态屏蔽和 BSE 矩阵分别按 $N_q N_\mathrm{aux}^2$ 和 $(N_k N_v N_c)^2$ 增长。Python 参考路径还需要存储 $N_k^2 N_b^2 N_\mathrm{aux}$ 个轨道乘积系数。
