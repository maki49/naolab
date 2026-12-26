# 周期网格与静电

本模块使用行矢量晶格，长度单位为 Bohr，能量单位为 Ry。$k,q$ 均为倒格矢的分数坐标。网格与静电计算只需要晶格、坐标或离散场，不需要轨道或激子数据。

| 模块 | 接口与约定 |
|---|---|
| [倒空间网格](mesh.py) | `same_q` 在模倒格矢意义下比较动量。`k_partners` 要求平移 $k\to k+q$ 是保持权重的置换。`product_mesh` 支持半格偏移，`bvk_mesh` 限于 Γ 中心，`fft_indices` 给出动量的数组下标，`folded_kpoints` 返回超胞代表点和原胞到超胞的索引。 |
| [周期像](images.py) | `image_displacements` 枚举截断球内的整数平移 $R$ 与笛卡尔位移。`image_phases` 给出 $e^{2\pi i k\cdot R}$，供双中心积分折叠使用。 |
| [网格分布](domain.py) | `GridDomain` 按实空间 $x$、倒空间 $y$ 分片，提供复数 FFT、实数半谱 FFT、Γ 点 Hartree 与梯度乘子。网格末尾可以带分量轴。[AO 适配](../ao/domain.py)另行处理 Γ 点的原子轨道矩阵分配。 |
| [Bloch 场](bloch.py) | `FourierGrid` 在正变换前去掉 Bloch 相位，逆变换后恢复。Hartree 乘子为 $8\pi/\lvert G+q\rvert^2$，只在总波矢为零时去掉奇点，超出能量截断的模式置零。 |
| [Ewald 求和](ewald.py) | `ion_energy` 包括离子自能和均匀补偿背景。`ion_force` 给出固定晶胞下的力，单位为 Ry/Bohr。 |

从仓库根目录运行串行和双进程检查。

```bash
.venv/bin/python -m unittest discover -s periodic/test
mpiexec -n 2 .venv/bin/python -m unittest periodic.test.test_domain
```
