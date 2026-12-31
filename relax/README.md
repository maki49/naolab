# 固定晶胞结构优化

安装 [DFT](../dft/README.md) 所需的库和 ASE。空间群约化还需 spglib。在仓库根目录执行

```bash
.venv/bin/python -m relax relax/examples/h2 --fmax .02 --trajectory h2.traj
.venv/bin/python -m relax relax/examples/water --optimizer lbfgs --trajectory water.traj
```

```python
from dft import read_system
from relax import run_relax

g = read_system("relax/examples/h2")
result = run_relax(g, symmetry=1, optimizer="bfgs", steps=50, fmax=.02)
print(result.converged, result.atoms.positions, result.history[-1])
```

优化器可选 BFGS、LBFGS 和 FIRE。ASE 位置和 maxstep 用 Å，能量用 eV，fmax 用 eV/Å，按所有可动原子的最大受力模长判断收敛。电子求解失败会报错，达到优化步数上限返回未收敛，命令行退出码为 1。保留 STRU 的原子顺序和移动标志，固定晶胞以及三维周期边界。带展宽时最小化与力一致的自由能。输入目录只读。

`symmetry=1` 按当前结构和初始磁矩识别空间群，初始结构做群平均，随后把位移和力投影到保持空间群并满足冻结坐标的子空间。新的几何重新分析对称性，SCF 从完整采样网格重新选择与 FFT 和 $k$ 网格兼容的操作及代表点。已接受几何的群发生改变时给出警告。history 中的 nk 是实际求解的点数。0 只开时间反演，-1 关闭约化。

自定义驱动时用 `DFTSurface.evaluate(sites)` 计算候选点，sites 为笛卡尔 Bohr。只对正式接受的点调用 `surface.commit(point)`。使用 ASE 时由 `NaolabCalculator.make_atoms()` 构造带约束的原子对象，`calculator.evaluate(atoms)` 返回电子试算点，`calculator.commit(atoms)` 在优化器每次 irun 返回后调用，含初始点。每个候选点都从上一个正式点的密度出发，同一位置只算一次能量与力。AO、RI 径向表跨步复用，几何积分重新计算。自行构造的 surface 用完后调用 `close()`，所有 MPI 进程一起释放共享表。

## 跟踪单个激发态

```bash
.venv/bin/python -m relax relax/examples/water --target 0 --nroots 4 --nvirt 2 --maxstep .06 --libxc /path/to/libxc.so
```

`target` 从 0 开始，仅用于初始态。后续几何计算旧 bra 和新 ket 的跨几何重叠，在占据和活性空轨道之间分别变换，再投影上一正式步的 TDA 振幅。投影损失保留在跟踪分数中。只有送入迭代求解器的初猜会正交化。每步重求候选根，只对跟踪的根解 Z 方程。总能量为基态能量加激发能，力为基态力加激发能力。history 保留目标根、重叠、候选根数和两类残差。跟踪分数过低时应检查态是否离开所求根的范围。

实 Γ 点支持闭壳层单重态和共线开壳层，泛函包括 LDA、PBE、HF、PBE0、HSE 和 RSH。要求无 NLCC、全带和整数占据。除 HF 外需要启用 KXC 的 Libxc。杂化泛函需安装 pylri，见 [HSE 算例](examples/water-hse)。多 k 点解析力仍限闭壳层 LDA 或 HSE。

`--unrestricted` 可强制从闭壳层基态使用两个自旋通道。`--nocc 2 1 --nvirt 1 1` 分别指定上下自旋的窗口，只传一个数时两自旋各取相同数目的轨道。跟踪时先对每个自旋投影前一步振幅，再用拼接后的振幅匹配整个态或简并组。若占据数或窗口变化则停止，避免误用旧参考。

例如，可从现有 H₃ 算例的结构和输入构造单 Γ 点体系。下面的内存构造省略 `kpoints`，保留该例的开壳层占据。运行时需要带 KXC 的 Libxc。

```python
from pathlib import Path
from abacus_io import read_input, read_stru
from dft import System
from relax import run_relax

base = Path("dft/examples/h3")
g = System(inputs=read_input(base/"INPUT"), structure=read_stru(base/"STRU"), base=base)
result = run_relax(g, target=0, nroots=2, nocc=(2, 1), nvirt=1, steps=1, maxstep=.002,
                   degen_mode="average", symmetry=1, libxc="/path/to/libxc.so")
```

## 简并组平均

```bash
.venv/bin/python -m relax relax/examples/beh2 --target 0 --nroots 6 --nvirt 14 --degen-mode average --symmetry 1 --libxc /path/to/libxc.so
.venv/bin/python -m relax relax/examples/h2 --target 0 --degen-mode average --symmetry 1 --libxc /path/to/libxc.so
```

按能量升序分组，组内能量跨度小于 `degen_thr`（默认 $10^{-6}$ Ry）。若选中的组达到求解窗口上边界，会扩大根数复算，直至确认边界或求完活性空间。初始步选中包含 target 的组，以后按相邻几何的重叠矩阵 $M$ 最大化 $\|M\|_F^2/\max(d_\mathrm{old},d_\mathrm{new})$。history 给出匹配得分、次优得分、双向覆盖率和奇异值。低覆盖率和并列候选会触发警告。只对选中组的每个成员解一次 Z 方程，分别平均激发能和激发能力，再各加一次基态贡献。分裂、合并时请检查历史中的组维数和能量跨度。

在 `average` 下可以指定 `symmetry=1`，保留离子空间群，逐步分析并约化 SCF。每步从代表点恢复完整的布洛赫轨道，$q=0$ 的 TDA、Z 和跨步重叠使用完整网格，网格点的原始顺序始终不变。实 Γ 点同时按磁群对 TDA 分块，需安装 `stateid[symmetry]`。每一步在新的 KS 规范下重新求缝合矩阵，并将跨步投影的初猜分配到各个表示。`lr_operations`、`lr_spin_swaps` 和 `lr_blocks` 分别记录线性操作数、其中交换自旋的操作数和非空表示数。多 $k$ 点响应使用 CPU 和 MPI 网格分布，HSE 采用 Γ 中心均匀网格和 RI 密度分解。单态模式默认关掉输入文件中的空间群约束，避免压掉破缺对称性的力。

## Jahn–Teller 畸变和分支跟踪

可从简并几何直接搜索畸变。CH₄ 的低截断算例用于复现原生的三重简并分裂。

```bash
.venv/bin/python -m relax relax/examples/ch4 --target 0 --nroots 6 --nvirt 29 --degen-mode jt --maxstep .003 --libxc /path/to/libxc.so
```

也可以先在对称构型上收敛组平均，再关闭空间群约束、保留已接受的参考态和径向表，用新的优化器沿分支下降。

```python
from relax import LRSurface, optimize

surface = LRSurface("relax/examples/ch4", target=0, nroots=6, nvirt=29,
                    degen_mode="average", symmetry=1, libxc="/path/to/libxc.so")
try:
    avg = optimize(surface, maxstep=.03, fmax=.03, trajectory="average.traj")
    if avg.converged and avg.history[-1]["dimension"] in (2, 3):
        surface.start_jt()
        branch = optimize(surface, maxstep=.01, fmax=.03, trajectory="jt.traj")
finally:
    surface.close()
```

`jt` 支持二重和三重简并。在允许移动的坐标上联合搜索电子混合系数与原子位移。每个实振幅组需 $d(d+1)/2$ 次 Z 求解，复振幅用额外的相对相位探针恢复厄米力矩阵，共 $d^2$ 次。多起点交替搜索给出所找到的最大力分支。history 包含归一化方向、混合系数、共同分量和破缺对称性分量的模长（Ry/Bohr），以及收敛到相同斜率的起点数。

简并点以组平均能量和所选分支力启动。只有精确简并时线性组合仍是本征态，有限劈裂会触发诊断，需结合 `spread_Ry` 选择分组阈值。后续步骤按上一步实际混合态到当前组的投影权重排序，子空间分数用于打破并列。组维数改变时重置优化器历史，分裂为单根后只求该根的力。JT 模式禁用空间群约束，仍遵守 STRU 的冻结标志。

## 断点、轨迹与 MPI

```bash
.venv/bin/python -m relax relax/examples/h2 --checkpoint h2.npz --trajectory h2.traj --steps 1
.venv/bin/python -m relax relax/examples/h2 --checkpoint h2.npz --trajectory h2.traj --resume --steps 10
mpiexec -n 2 .venv/bin/python -m mpi4py -m relax relax/examples/beh2 --target 0 --degen-mode average --distributed --checkpoint beh2.npz --trajectory beh2.traj --libxc /path/to/libxc.so
```

第一条命令只允许一步，未收敛时会返回 1，仍保留断点。续算的 steps 是追加的步数，结果的 steps 和 history 是累计值。文件名和计算目录可独立指定。使用 `--resume` 继续原任务，省略时从输入结构开始并覆盖同名输出。保留原输入、赝势、轨道、电子求解选项、优化器和 maxstep，可更改 fmax、步数和输出文件名。续算使用相同版本的 ASE。

每个正式步把结构、能量、力、密度、历史和 ASE 优化器状态共同写入临时文件，再原子替换 NPZ。激发态还保存活性 KS 系数、所有候选振幅、简并组和实际分支混合系数。恢复时直接使用该点的缓存，下一步重新分析对称性。失败的试算不会覆盖断点。径向表只在进程内跨步复用。轨迹每帧的 `atoms.info["relax"]` 记录该步的诊断量。

所有 MPI 进程执行同一套 ASE 步骤，只有根进程写轨迹和断点。实 Γ 可用 `--distributed` 分布积分网格和单个 Z 方程，默认在不同进程上分配独立振幅。用 `--casida-solver direct` 或 `--z-solver direct` 可以对小体系做稠密矩阵对照。两者默认均为迭代求解。

## 回归

```bash
export NAOLAB_LIBXC=/path/to/libxc.so
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest discover -s relax/test
.venv/bin/python -m unittest lr.test.test_gamma_force lr.test.test_periodic_force lr.test.test_jt lr.test.test_state_track
```

测试使用启用 KXC 的 Libxc。H₂ 的 $1\times3\times3$ 网格在空间群约束下每步只对 3 个代表点做 KS 求解，检验双重简并组的能量和力与完整 9 点结果一致。另有 BeH₂ 双重简并跟踪、CH₄ 分支分裂、LDA 与 HSE 激发能力差分、失败试算和三种优化器续算。
