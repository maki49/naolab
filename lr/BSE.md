# 从 pyabacus RI 积分求 $G_0W_0$ 和静态 BSE

[工作流](src/bse.py) · [LibRPA 绑定](../pybind11/librpa/gw.cpp) · [LibBSE 绑定](../pybind11/libbse/bse.cpp) · [H₂ 输入](examples/bse_h2) · [回归测试](../pybind11/test/test_gw_bse.py)

从闭壳层绝缘体的 LDA 或 PBE 基态出发，先计算对角 $G_0W_0$ 准粒子能量，再求单重态或三重态的完整 BSE 或 TDA。输入和中间矩阵都在内存中传递。当前适合单 MPI 进程的小体系，需要完整等权的 Γ 中心网格、整数占据和空带。

**LibBSE 当前没有原生的有限激子动量入口。** 在所测版本中，[能量差](https://github.com/HGAQ/LibBSE/blob/dac8e4845998da1cb7183683d94ddc1a645f3fe3/src/bse/bse_calculation.cpp#L57-L79)和[轨道分块](https://github.com/HGAQ/LibBSE/blob/dac8e4845998da1cb7183683d94ddc1a645f3fe3/src/bse/molecular_lri.cpp#L367-L397)使用同一个 $k$ 下的价带和导带。屏蔽矩阵的动量转移 $q=k'-k$ 与激子总动量 $Q$ 含义不同。工作流在 $Q=0$ 调用 LibBSE，在有限 $Q$ 对 $v k\to c(k+Q)$ 直接收缩 RI 积分。$Q$ 用倒格矢分数坐标表示，必须使 $k+Q$ 仍落在输入网格上。

## 编译

先装好带 ModuleRI 的 [pyabacus-int](../ao/README.md)、SciPy、Libxc 和 [pylri 的基础依赖](../pybind11/README.md#编译和验证)。另外需要 Fortran 编译器、MPI 和 ScaLAPACK。下例使用 Intel MPI、oneMKL、GNU C++ 和 ifx，需先加载 oneAPI 环境。从仓库根目录执行，已有源码时可跳过相应的 clone。

```bash
git clone https://github.com/AESM-Group/LibRPA.git "$HOME/LibRPA"
git clone https://github.com/HGAQ/LibBSE.git "$HOME/LibBSE"
git -C "$HOME/LibRPA" checkout 217c3053488a6ade0e51ccc3d97e9e6df042b1ce
git -C "$HOME/LibBSE" checkout dac8e4845998da1cb7183683d94ddc1a645f3fe3

LIBRI_DIR="$HOME/LibRI" LIBCOMM_DIR="$HOME/LibComm" CMAKE_BUILD_PARALLEL_LEVEL=6 \
  .venv/bin/python -m pip install -Ccmake.define.PYLRI_BSE=ON \
  -Ccmake.define.CMAKE_Fortran_COMPILER=mpiifx \
  -Ccmake.define.BLA_VENDOR=OpenBLAS ./pybind11
```

- `PYLRI_BSE=ON` 包含 GW，默认从 `~/LibRPA` 和 `~/LibBSE` 编译。可通过 `LibRPA_ROOT` 和 `LibBSE_ROOT` 指向其他源码目录。LibBSE 的 `MolecularLri` 需要它随附的 LibRI，构建时单独为 `pylri.mbpt` 选用该版本及配套 LibComm、cereal 和 greenX。交换扩展仍使用 `LIBRI_DIR`、`LIBCOMM_DIR`。
- 单独启用 `PYLRI_GW=ON` 时只需要 LibRPA，它会准备指定版本的依赖。两个开关都默认关闭。要同时使用 [LibGDLA](../pybind11/LIBGDLA.md)，还需加入其构建选项。
- GW 调用 LibRPA 的 C API。LibBSE 还要从 LibRPA 的源码接口取得 `Dataset`。这里直接编译核矩阵及其依赖，使用 NumPy 和 SciPy 求解，无需 ELPA 或两个库的可执行程序。内部接口可能随源码版本变化。

## 运行

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m lr.bse lr/examples/bse_h2 --q 0 0 0 --q 1/3 0 0 --q 2/3 0 0
.venv/bin/python -m lr.bse lr/examples/bse_h2 --spin triplet --tda
.venv/bin/python -m unittest discover -s pybind11/test -p test_gw_bse.py -v
```

`--libxc` 可以指定动态库路径。重复使用 `--q` 共用一次 SCF、GW 和静态屏蔽。命令行输出 eV，下面的 Python 接口返回 Hartree。

```python
from dft import run_scf
from lr.bse import GWScreening

state = run_scf("lr/examples/bse_h2", project_vxc=True)
model = GWScreening(state, lcao_ecut=60.)
gw = model.g0w0(nfreq=16)
for q in ([0, 0, 0], [1/3, 0, 0]):
    states = model.solve(gw["qp"], q, spin="singlet", tda=False)
    print(states.backend, states.energies, states.residuals)
```

`project_vxc=True` 用最后一轮 SCF 的 XC 势求出含空带的 `vxc_Ry`。工作流将其和 KS 能量由 Ry 转为 Ha。`gw` 的 `exx`、`sigc_re`、`sigc_im`、`qp` 均按 `(k, band)` 排列。`states.x` 和 `states.y` 的每一列对应一个激发态，行按 `(k, v, c)` 依次展开，$c$ 变化最快。完整 BSE 中 $X$ 对应 $Q$，$Y$ 对应 $-Q$，归一化为 $X^\dagger X-Y^\dagger Y=I$。

## 积分与屏蔽

1. `GWScreening` 默认调用 `pyabacus.ModuleRI.RIIntegrator`。Spencer 球形截断半径由整个 Born–von Kármán 超胞体积决定。也可用 `integrals=(Cs, Vs)` 传入相同约定的完整原胞块。键为 `(i,j,R)`，两种张量的轴分别为 `(aux_i,ao_i,ao_j)` 和 `(aux_i,aux_j)`。传入多点数据时应保留原子对及其平移标签。
2. `pylri.mbpt.g0w0(model.data, model.cs, model.vq, model.vxc, nfreq)` 设置 KS 态和 RI 数据，计算交换、动态相关自能并解准粒子方程。占据数传入 2 或 0，LibRPA 内部除以 $N_k$。费米能置于带隙中点。默认 16 个 minimax 节点并用 Padé 解析延拓。两能级单 Γ 点的最小和最大跃迁能重合，因而默认将拟合上限取为能谱跨度和 16 倍带隙中的较大者。用 `--nfreq` 和 `--minimax-emax`（Ha）检查收敛。
3. BSE 的静态屏蔽用相同 KS 态和同一截断库仑矩阵在 Python 中独立求得。记 $B_{mn}(k,k+q)$ 为 $\psi_{mk}^*\psi_{n,k+q}$ 的辅助基系数，$f$ 已含自旋简并，$V(q)=\sum_R e^{2\pi i q\cdot R}V(R)$。只求和占据不同的态对。

$$
\chi^0(q,0)=\frac{1}{N_k}\sum_{kmn}
\frac{f_{mk}-f_{n,k+q}}{\epsilon_{mk}-\epsilon_{n,k+q}}
B_{mn}(k,k+q)B_{mn}^\dagger(k,k+q),\qquad
W(q,0)=[I-V(q)\chi^0(q,0)]^{-1} V(q).
$$

4. `pylri.mbpt.bse_kernels(data, Cs, Vs, Ws, log_dir)` 读取实空间块，返回 $Q=0$ 的交换和直接项 $(X_A,D_A,X_B,D_B)$，均含 $1/N_k$。`model.native_kernels` 负责 $W(q)\to W(R)$ 和临时日志。单重态取 $A=\Delta E^{QP}+2X_A-D_A$，$B=2X_B-D_B$，三重态去掉两个交换项。TDA 只对角化 $A$。完整 BSE 对稳定矩阵作 Cholesky 分解，要求它正定。

## 验收和限制

本机 H₂ 测试使用 8 Bohr 立方原胞、每个 H 一个 $1s$ 轨道和 $3\times1\times1$ 网格，完整单重态 BSE 的前三个根如下。

| $Q$ | 第一根 (eV) | 第二根 (eV) | 第三根 (eV) |
|---|---:|---:|---:|
| $(0,0,0)$ | 19.47517 | 30.47555 | 31.48080 |
| $(\pm1/3,0,0)$ | 22.62829 | 30.57689 | 31.38887 |

[测试](../pybind11/test/test_gw_bse.py)用显式实频 RPA 极点和留数核对 $W(0)$ 和相关自能。三点 H₂ 的相关自能实部最大差约 $2\times10^{-6}$ Ha。再把三份原胞折叠成 Γ 点超胞，调用 LibBSE 构造所有跃迁，按总动量提取四个核。有限 $Q$ 与原胞直接收缩的最大差小于 $5\times10^{-16}$ Ha。测试还比较超胞直接对角化与三个动量扇区合并后的谱。

这些数值用于接口回归。实际材料需要另外检查基组、空带数、频率网格、解析延拓、库仑截断和 $k$ 采样的收敛。这里未引入长波极限的介电矩阵头翼修正、SOC 或金属部分占据。轨道乘积和 BSE 矩阵采用稠密存储，分别按 $N_k^2 N_b^2 N_\mathrm{aux}$ 和 $(N_k N_v N_c)^2$ 增长。
