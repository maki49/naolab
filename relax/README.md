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

自定义驱动时用 `DFTSurface.evaluate(sites)` 计算候选点，sites 为笛卡尔 Bohr。只对正式接受的点调用 `surface.commit(point)`。使用 ASE 时由 `NaolabCalculator.make_atoms()` 构造带约束的原子对象，`calculator.commit(atoms)` 在优化器每次 irun 返回后调用，含初始点。每个候选点都从上一个正式点的密度出发，同一位置只算一次能量与力。AO、RI 径向表跨步复用，几何积分重新计算。自行构造的 surface 用完后调用 `close()`，所有 MPI 进程一起释放共享表。

## 跟踪单个激发态

```bash
.venv/bin/python -m relax relax/examples/water --target 0 --nroots 4 --nvirt 2 --maxstep .06 --libxc /path/to/libxc.so
```

`target` 从 0 开始，仅用于初始态。后续几何计算旧 bra 和新 ket 的跨几何重叠，在占据和活性空轨道之间分别变换，再投影上一正式步的 TDA 振幅。投影损失保留在跟踪分数中。只有送入迭代求解器的初猜会正交化。每步重求候选根，只对跟踪的根解 Z 方程。总能量为基态能量加激发能，力为基态力加激发能力。history 保留目标根、重叠、候选根数和两类残差。跟踪分数过低时应检查态是否离开所求根的范围。

要求实 Γ 点、无 NLCC、全带、闭壳层单重态 LDA 或 HSE，Libxc 启用 KXC。HSE 还需安装 pylri，见 [HSE 算例](examples/water-hse)。保持整个优化过程的活性轨道窗口一致。
