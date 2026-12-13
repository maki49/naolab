# LCAO 基态自洽计算

[算例](examples/si) · [输入](src/inputs.py) · [自洽循环](src/scf.py) · [与 ABACUS 的功能差距及优先级](ROADMAP.md)

`run_scf` 从结构、轨道、赝势和 $k$ 点出发求解 Kohn–Sham 方程。运行时只使用输入文件和本地库，无需 ABACUS 可执行文件、已有密度或波函数。支持中性、非磁的绝缘体和金属。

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

## 输入与范围

- `INPUT` 使用 `calculation scf`、`basis_type lcao`、`nspin 1`。支持 `dft_functional lda`（PZ81）和 `pbe`，缺省读取 UPF 头。`pseudo_dir` 和 `orbital_dir` 相对算例目录解析。`STRU` 指向数值原子轨道和标量模守恒 UPF 2。支持含 `PP_NLCC` 的赝势，仍不支持 SOC。
- `KPT` 支持 Gamma 和 MP 网格（含偏移）或带正权重的 Direct 点列，`gamma_only 1` 直接取 $\Gamma$。自动网格用全部 $k$ 点。手工点列须给出实际采样点，**不能用仅含不可约点和星权重的点列替代完整采样**。目前不按 `symmetry` 做约化或恢复。
- 电荷截断用 `ecutrho`（Ry），默认 $4\,\mathrm{ecutwfc}$。可显式给出 `nx ny nz`，省略时按倒空间截断选取 FFT 友好的尺寸。与 ABACUS 逐点比较时应指定相同的网格。
- `nbands` 默认取 AO 数。默认 `smearing_method fixed`，每点前 $N_e/2$ 条带双占据。基组有空带时，收敛后检查间接带隙，即使只请求占据带也会多求一条用于检查。没有空带时无法验证带隙。这个检查只覆盖给定的 $k$ 点。
- [展宽占据](src/occupations.py)支持 `fd`、`gauss`、`mp`、`mp2` 和 `mv`。用 `smearing_sigma`（默认 0.015 Ry）或 `smearing_sigma_temp`（按 ABACUS 的温度换算）指定宽度。全网格共用一个费米能，允许奇数电子。应检查最高带占据、空带数和展宽收敛。
- [芯修正](../xc/core.py)按 UPF 径向网格积分，在倒空间乘结构因子。`nlcc` 标记有无芯修正。芯电荷只进入 XC 能、势及梯度，输出密度、Hartree 势和电子数均只含价电子。
- 初猜为周期高斯电荷，混合使用最近六步的 Pulay 历史和 `mixing_beta`。`scf_thr` 控制 $\Delta V\sum_r|\rho_{\rm out}-\rho_{\rm in}|/N_e$，`scf_nmax` 限制迭代次数。只读取上述计算选项及输入路径等少量字段，原生求解器、混合算法和输出控制字段不会改变这里的求解流程。

## 计算与数据约定

1. [双中心积分](../ao/velocity.py) 一次性形成 $S(k)$、$H_0(k)=T(k)+V_{\rm nl}(k)$。`LocalIonicPotential` 生成周期局域离子势，[Ewald 求和](../electrostatics.py)给出含自能和均匀补偿背景的 $E_{\rm ion}$。
2. `_potential` 用 [FFT](../bloch.py) 求 Hartree 势，令 $G=0$ 分量为零。[Libxc](../xc/libxc.py) 给出每电子能与一阶导数。PBE 通过散度项组成局域势，低密度和小梯度区采用 [ABACUS 的梯度修正规则](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/source/source_hamilt/module_xc/xc_gga_wrap.cpp#L46)。势与能量从 Hartree 转成 Ry。
3. `_Orbitals.project` 用 Gint 积分 $V_{\rm ion,loc}+V_H+V_{\rm xc}$，多 $k$ 点时用 `fold_blocks` 按 $e^{2\pi i k\cdot R}$ 折叠。`solve` 缓存 $S=LL^\dagger$ 的变换 $X=L^{-\dagger}$，对角化 $X^\dagger H X$ 后返回 $C= XU$。
4. `charge` 把 $P_k=w_k C_k f_k C_k^\dagger$ 交给 [`pack_density`](../ao/grid.py) 反变换，再用 Gint 收缩密度并归一到 $N_e$。权重和为一，$f_k$ 的对角元为未乘权重的占据数。实 $\Gamma$ 路径直接收缩实矩阵。
5. 用输入密度生成的势扣除本征值中重复计入的能量。令 $\rho=\rho_{\rm in}$、$\rho'=\rho_{\rm out}$、$u=\rho+\rho_c$，内能为

$$
E = \sum_{kn} w_k f_{kn}\epsilon_{kn}
 - \int \rho'(V_H[\rho]+V_{\rm xc}[u])\,d^3r
 +\tfrac12\int \rho V_H[\rho]\,d^3r
 +\int u\,\epsilon_{\rm xc}[u]\,d^3r
 + E_{\rm ion}.
$$

`internal_energy_Ry` 对应以上五项之和，依次为 `band_Ry`、`double_counting_Ry`、`hartree_Ry`、`xc_Ry` 和 `ewald_Ry`。`energy_Ry` 与 `free_energy_Ry` 均为内能加 `smearing_Ry`，对照 ABACUS 的 `E_KohnSham`。FD 下该修正为 $-TS$，另有 `entropy_kB`。固定占据的修正为零，`fermi_Ry` 取最高占据本征值。只比较收敛后的能量。`coefficients` 的轴为 `(k, AO, band)`，`eigenvalues_Ry` 和 `occupations` 的轴为 `(k, band)`。占据数未乘 `weights`。`density` 是最后一次输出密度，单位为电子数/Bohr³，格矢按行、原子位置用笛卡尔坐标，长度以 Bohr 计。

## 并行边界

[`GridDomain`](../lr/src/domain.py) 按实空间 $x$、倒空间 $y$ 切分，MPI 进程数不超过 $\min(n_x,n_y)$。每个进程只积分自己的格点，归约 AO 势矩阵后按 $k$ 点轮转分配 SciPy 对角化。OpenMP 用于原生积分。`--device cuda` 使用 CUDA Gint 计算势矩阵和密度，FFT、Libxc、双中心积分和对角化仍在 CPU。多进程按节点本地 rank 和可见设备数选卡。

双中心矩阵和离子能由 rank 0 计算并广播。各进程保留全部 $k$ 点的稠密 AO 矩阵与本征矢，收敛或达到迭代上限后还会汇集完整密度。大体系的内存限制见[并行与对称性](ROADMAP.md#减少计算量和内存)。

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

原表三组算例在本机 CPU 单进程、2 个 MPI 进程各 2 线程，以及 Fisherd 单张 RTX 3090 上的单进程和 4 个 MPI 进程各 12 线程均通过对照。此处验证数值一致性，未测加速比。

Si 使用很小的 SZ 基组。同一组输入改为 $\Gamma$ 中心的 $2\times2\times2$ 网格时，固定占据下 80 步仍未收敛，最后的归一化密度残差约 0.10。不同网格的能带排序和占据需要重新检查。算例用于回归，实际计算应另外检查基组、网格、$k$ 点与占据收敛。
