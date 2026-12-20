# LCAO 基态的对称性

在完整 KPT 上指定 `symmetry 1`，或调用 `run_scf(case, symmetry=1)`。空间群模式需要 spglib。`symmetry 0` 只检查时间反演，`-1` 关闭约化（缺省）。例如

```bash
.venv/bin/python -m dft dft/examples/si --symmetry 1
.venv/bin/python -m unittest dft.test.test_symmetry
```

[Symmetry](src/symmetry.py) 保留置换整个加权 $k$ 网格且精确置换 FFT 网格的操作。偏移、非等权重、各向异性的网格或不相容的分数平移可能降低有效对称性。使用列向量约定，$W$ 为分数坐标旋转，$Q=A^T W A^{-T}$，晶格矩阵 $A$ 每行一个基矢。$a=1$ 表示反幺正操作。

$$
W\tau_i+t=\tau_{p_i}+n_i,\qquad
k'=(-1)^a W^{-T} k \pmod{\mathbb Z^3}.
$$

[SCF](src/scf.py) 只在代表点构造单粒子矩阵和对角化。用星内权重和算占据、带能和代表点加权密度。每次迭代用全部操作投影[密度](src/density.py)，包括原子分数平移。MPI 用 `Alltoallv` 在各自的实空间分片间交换格点。最后以极矢量规则平均原子力。

[实球谐旋转](../ao/harmonics.py) $O_i(Q)$ 包含所有径向通道。在胞相位约定下，跨胞相位取目标波矢

$$
U_{p_i,i}(g,k')=e^{-2\pi i k'\cdot n_i}O_i(Q),\quad
C(k')=U C(k)^{*a},\quad P(k')=U P(k)^{*a} U^\dagger.
$$

$*a$ 表示只在 $a=1$ 时取复共轭。[EXX](src/exchange.py) 先对代表点未乘权重的 $P$ 做小群平均，每个其余点用一个陪集代表恢复，再按原始全网格傅里叶变换。波函数用单个操作恢复，保留代表点本征矢的规范。简并子空间可与全网格独立求解相差幺正旋转，验证时比较 $C f C^\dagger$。

返回值的波矢、权重、轨道、占据、能量和可选的 XC 对角元沿用输入顺序。`irreducible_indices` 给出代表点在全网格的下标，`k_to_irreducible` 把每个原始点映射到代表点列表中的位置，`irreducible_weights` 为各星的总权重。索引从零开始。
