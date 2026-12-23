# 交换关联势与响应核

DFT、LR 和 DFPT 共用 `xc`。[Libxc 接口](libxc.py)按 Hartree 返回能量和密度导数。[`LocalXC`](fields.py) 将能量、势和核作用换成 Ry，直接用于 SCF 和内存响应。原有[格点核收缩](response.py)仍采用 Hartree。

`LocalXC(..., "pbe0", response=True, alpha=alpha)` 对基态的 $(1-\alpha)E_x^{\rm PBE}+E_c^{\rm PBE}$ 求导，沿用 SCF 判定的梯度有效区。固定 $\alpha$ 的非局域交换另在 [DFPT](../dfpt/src/exchange.py) 和[有限动量 TDA](../lr/src/finite_q.py) 中收缩。

`LocalXC` 的首轴是显式自旋，`nspin 2` 的 PBE 梯度变量依次为 $\nabla n_\uparrow\cdot\nabla n_\uparrow$、$\nabla n_\uparrow\cdot\nabla n_\downarrow$ 和 $\nabla n_\downarrow\cdot\nabla n_\downarrow$。`apply` 同时收缩异自旋的二阶导数和梯度项。需要 [NLCC](core.py) 时，在上述密度中各加入一半芯密度。

## Libxc 接口

[`ground_state_xc(rho, sigma, functional)`](libxc.py) 用于[基态自洽](../dft/README.md)，返回每电子能 $\epsilon_{\rm xc}$ 以及能量密度 $e=\rho\epsilon_{\rm xc}$ 的导数 $e_\rho,e_\sigma$。LDA 取 `sigma=None`，最后一项返回 `None`。PBE 在低密度或小梯度区只保留均匀电子气部分。

`derivatives_lda` 将 Slater 交换与 PZ81 相关逐阶相加。`pbe_coefficients` 和 `hse_coefficients` 的输入为同形的 $\rho$ 和 $\sigma=|\nabla\rho|^2$，各阶输出按对 $\sigma$ 求导的次数从少到多排列。第三阶需要支持 KXC 的 Libxc。函数默认查找系统动态库，也可在支持的命令行入口传 `--libxc /path/to/libxc.so`。

- `gga_potential` 计算基态势 $e_\rho-\nabla\cdot(2e_\sigma\nabla\rho)$，并应用基态密度和梯度阈值。
- `gga_response` 作用于一阶密度及其梯度。[有限动量 LR](../lr/FINITE_Q_TDA.md) 对响应场使用 $i(\mathbf G+\mathbf q)$，对基态使用 $i\mathbf G$。
- `gga_third_response` 用同一个实跃迁密度收缩两次三阶核。HSE 线性响应在 Libxc 求值时取 $\max(\sigma,10^{-6})$，显式梯度保留原值。三阶项另计截断函数的导数。

## 数值对照

[超胞折叠验证](../lr/FINITE_Q_TDA.md#超胞折叠验证)核对 LDA、PBE 和 HSE 的 TDA 矩阵。[LDA](../lr/LDA_FORCE.md#验收与复跑)和 [HSE06](../lr/HSE_FORCE.md#cpu-验收) 的水分子测试逐项比较解析力、原生力和中心差分。[DFPT 的 H₂ 算例](../dfpt/README.md#h₂-验收)检查 LDA 屏蔽势及其对声子和电声耦合的影响。
