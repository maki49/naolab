# 交换关联势与响应核

DFT、LR 和 DFPT 共用 `xc`。[Libxc 接口](libxc.py)按 Hartree 返回能量和密度导数。[`LocalXC`](fields.py) 将能量、势和核作用换成 Ry，直接用于 SCF 和内存响应。原有[格点核收缩](response.py)仍采用 Hartree。

`LocalXC(..., "pbe0", response=True, alpha=alpha)` 对基态的 $(1-\alpha)E_x^{\rm PBE}+E_c^{\rm PBE}$ 求导，沿用 SCF 判定的梯度有效区。固定 $\alpha$ 的非局域交换另在 [DFPT](../dfpt/src/exchange.py) 和[有限动量 TDA](../lr-mbpt/src/finite_q.py) 中收缩。

`LocalXC` 的首轴是显式自旋，`nspin 2` 的 PBE 梯度变量依次为 $\nabla n_\uparrow\cdot\nabla n_\uparrow$、$\nabla n_\uparrow\cdot\nabla n_\downarrow$ 和 $\nabla n_\downarrow\cdot\nabla n_\downarrow$。`apply` 同时收缩异自旋的二阶导数和梯度项。需要 [NLCC](core.py) 时，在上述密度中各加入一半芯密度。

## Libxc 接口

[`ground_state_xc(rho, sigma, functional)`](libxc.py) 用于[基态自洽](../dft/README.md)，返回每电子能 $\epsilon_{\rm xc}$ 以及能量密度 $e=\rho\epsilon_{\rm xc}$ 的导数 $e_\rho,e_\sigma$。LDA 取 `sigma=None`，最后一项返回 `None`。PBE 在低密度或小梯度区只保留均匀电子气部分。

`derivatives_lda` 将 Slater 交换与 PZ81 相关逐阶相加。`pbe_coefficients` 和 `hse_coefficients` 的输入为同形的 $\rho$ 和 $\sigma=|\nabla\rho|^2$，各阶输出按对 $\sigma$ 求导的次数从少到多排列。第三阶需要支持 KXC 的 Libxc。函数默认查找系统动态库，也可在支持的命令行入口传 `--libxc /path/to/libxc.so`。

- `gga_potential` 计算基态势 $e_\rho-\nabla\cdot(2e_\sigma\nabla\rho)$，并应用基态密度和梯度阈值。
- `gga_response` 作用于一阶密度及其梯度。[有限动量 LR](../lr-mbpt/FINITE_Q_TDA.md) 对响应场使用 $i(\mathbf G+\mathbf q)$，对基态使用 $i\mathbf G$。
- `gga_third_response` 用同一个实跃迁密度收缩两次三阶核。HSE 线性响应在 Libxc 求值时取 $\max(\sigma,10^{-6})$，显式梯度保留原值。三阶项另计截断函数的导数。

### 格点收缩和分块

三分量点积和散度用 `einsum("...i,...i->...", a, b)` 直接累加，省去形状为 $(N_x,N_y,N_z,3)$ 的乘积临时数组。这里按原式做双线性收缩，复数响应不对任一因子额外取共轭。

`_coefficients` 沿格点切分连续数组，同一格点的自旋分量和各阶导数均留在同一块。每个 MPI 进程按[线程预算](../linalg/threads.py)分配工作线程，每块至少 8192 点，每个线程至多对应 8 块的调度预算。多个块可以缓解真空区与高密度区计算量不均。每块独立初始化和释放泛函，保留外部杂化参数及密度阈值，直接写入最终结果的独立区间。单线程和小网格直接调用 Libxc。若使用自身开启多线程的 Libxc 构建，需留意嵌套并行。

[分块检查](test_libxc.py)逐项比较单块和多块的标量、共线自旋及 HSE 系数。缺少 KXC 支持时跳过三阶导数验证。

## 自旋极化响应

[SpinKernel](spin_response.py) 在共线基态上使用 Libxc 的压缩排列。密度分量按上、下自旋排列，梯度内积按上上、上下、下下排列。`apply` 作用于两个通道的实或复跃迁密度，`third` 对实 Γ 点跃迁密度收缩两次并给出每个基态自旋通道上的势。两者输出均使用 Ry。`kxc` 的四块分别有 4、9、12、10 个独立分量。HSE06 的 LR 求值保留显式梯度，并在三阶响应中对截断后的参数应用链式法则。RSH 保留带符号的自旋交叉项。为避免 Libxc 478 在密度驻点的三阶导数放大舍入误差，`rsh` 和 `lc_wpbe` 的标量梯度平方下限为 $10^{-20}$，自旋分辨时同自旋分量的下限为该值的四分之一。[核的方向导数测试](../lr-mbpt/test/test_spin_kernel.py)

## 数值对照

[超胞折叠验证](../lr-mbpt/FINITE_Q_TDA.md#超胞折叠验证)核对 LDA、PBE 和 HSE 的 TDA 矩阵。[LDA](../lr-mbpt/LDA_FORCE.md#验收与复跑)和 [HSE06](../lr-mbpt/HSE_FORCE.md#cpu-验收) 的水分子测试逐项比较解析力、原生力和中心差分。[DFPT 的 H₂ 算例](../dfpt/README.md#h₂-验收)检查 LDA 屏蔽势及其对声子和电声耦合的影响。
