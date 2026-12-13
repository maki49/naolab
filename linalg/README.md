# 响应方程的求解器与初猜

`linalg.hermitian_eigenpairs(A, nroots, method=..., preconditioner=..., initial_guess=...)` 返回最低本征值、列本征向量和逐根的 $\|Ax-\omega x\|_2$。`linalg.solve_linear(A, b, ...)` 接受相同的三个关键字。`A` 可以是矩阵或 SciPy `LinearOperator`。`preconditioner` 作用在残差上，`initial_guess` 由调用方构造。LOBPCG 接收一组列向量，线性方程接收一个与解同形的向量。通用接口也保留了单向量 `eigsh` 和稠密直接解。[线性代数接口](solvers.py)

| 方程 | 求解与初始化 |
|---|---|
| $\Gamma$ 及有限 $q$ 单重态 Casida/TDA | 部分谱用 LOBPCG，传入 $M_{kia}=1/\Delta_{kia}$，其中 $\Delta_{kia}=\epsilon_{a,k+q}-\epsilon_{i,k}$。每个请求的根对应一个原生初猜。按列分工的 MPI 模式可沿同一顺序补足工作列，使多个 rank 能并行求单根。跃迁数 $N<5n_\mathrm{roots}$ 时用 `eigh` 直接求解，包含全谱情形。[LR 求解入口](../lr/src/solvers.py) |
| LDA、HSE 解析力的 Z-vector | 对完整占据–空带窗口使用 MINRES，$Z^{(0)}=0$，$M_{ia}=1/(\epsilon_a-\epsilon_i)$。TDA 截短空带窗口时，Z 方程继续使用全部保存的空带。[LDA 力](../lr/src/lda_force.py) · [HSE 力](../lr/src/hse_force.py) · [ABACUS 的 Z 初值](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/zeq_solver.h#L274) |
| DFPT | 屏蔽自洽方程以零密度矩阵变化量开始，用 GMRES 求解。Sternheimer 的电子能量分母已在 KS 本征基中逐项处理。声子动力学矩阵用 `eigh` 求全谱。[电子响应](../dfpt/src/response.py) · [声子](../dfpt/src/phonons.py) |

## Casida 初猜与残差检查

Casida 的冷启动沿用 ABACUS 闭壳层规则。每列选一个跃迁，振幅为 $1/N_k$。从第一个 $k$ 的 HOMO→LUMO 开始，沿占据–空带对的斜对角线遍历，填完该 $k$ 再进入下一个。第一条含两个带对的斜线默认先取 HOMO−1→LUMO，若其能隙比 HOMO→LUMO+1 高出 $10^{-5}$ Ry 以上，则翻转各条斜线的方向。有限 $q$ 沿用这一排序，比较时空带取在 $k+q$。若根簇使返回的残差超限，空间允许时按同一原生顺序增加试探列再求一次。若仍未收敛，已组装的矩阵或至多 64 维的算子可以直接对角化，较大的无矩阵计算报告残差。若初始块只能访问部分跃迁坐标，求解器还会检查其余坐标，防止漏掉更低的根。[原生能隙判断](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/lr_gs.cpp#L77) · [带对顺序](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/utils/lr_util.cpp#L177) · [初始振幅](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/utils/lr_initial_guess.h#L39)

## 验证

[LR 求解器测试](../lr/test/test_solvers.py)核对带对顺序、$k$ 点振幅、预条件器和初猜复用，并检查最低根落在其他 $k$ 点时的结果。[有限动量测试](../lr/test/test_finite_q.py)覆盖复数简并根。DFPT 的屏蔽方程通过 [H₂ 数值对照](../dfpt/README.md#h₂-验收)检查。

```bash
.venv/bin/python -m unittest lr.test.test_solvers lr.test.test_finite_q
```
