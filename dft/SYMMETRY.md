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

## 磁群与 SOC

空间群模式用 STRU 的初始磁矩选择保持磁结构的操作。SCF 保持这些约束，研究自发降对称时请调整初始磁矩或关闭对称性。

- 共线自旋使用标量磁矩。每个自旋通道的实空间哈密顿量均可取实，允许各自做 $k\to-k$ 和复共轭。把初始磁矩全部反号的空间操作还需交换上下自旋，包括占据和 EXX 矩阵。非零 `nupdown` 排除这种交换。
- 旋量使用轴矢量磁矩。令 $A_g=\det(Q)Q$，实空间磁化密度按 $(-1)^a A_g$ 旋转。只保留 $m_z$ 时要求旋转保持 $z$ 轴所在直线。无 SOC 的非共线体系也使用这组相容操作，未穷举独立自旋旋转。
- 旋量轨道的 $U$ 左侧自旋空间因子为 $S(A_g)(i\sigma_y)^a$。对四元数 $(x,y,z,w)$，$S=wI-i(x\sigma_x+y\sigma_y+z\sigma_z)$。反幺正操作对整个轨道共轭。这个表示也用于投影自旋密度矩阵，之后才拆出 Pauli 分量做交换收缩。
- 纯时间反演在磁性旋量中一般不成立。`symmetry 0` 在有初始磁矩的旋量计算中保留完整网格。反幺正操作与空间操作的组合由 `symmetry 1` 检查。

[回归测试](test/test_symmetry.py)包括半胞平移互换自旋的反铁磁链、固定磁矩的共线 H₃、沿 $y$ 轴磁化的旋量 H₃ 和全相对论 Si。HSE 格点势按 ABACUS 的 `cal_sgn_vxc` 在密度或梯度太小时屏蔽梯度项，避免驻点处的舍入误差被放大。
