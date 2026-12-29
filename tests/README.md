# 回归测试与算例数据

先按 [AO 安装说明](../ao/README.md#安装) 初始化 `pyabacus-int` 子模块并安装积分库。下列命令从 naolab 根目录运行。`unittest discover` 收集各工作流、AO、周期网格、RI 和 XC 的单元测试。DFT 测试需要 Libxc 动态库，并行测试需要 MPI 和 `mpi4py`。安装 [pylri](../pybind11/README.md#编译和验证) 后单独运行其测试。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m pip install mpi4py
.venv/bin/python -m unittest discover
mpiexec -n 2 .venv/bin/python -m unittest dft.test.test_scf lr.test.test_parallel periodic.test.test_domain ri.test.test_ri
.venv/bin/python -m unittest discover -s pybind11/test
mpiexec -n 2 .venv/bin/python -m unittest discover -s pybind11/test
```

单进程运行会跳过需要其他 rank 的测试。激子特征标还需要 [stateid 的对称性依赖](../lr-mbpt/FINITE_Q_TDA.md#运行)。独立数值对照的命令和误差见 [AO](../ao/README.md#数值对照)、[DFT](../dft/README.md#数值对照)、[LR](../lr-mbpt/README.md#算例与参考计算) 和 [DFPT](../dfpt/README.md#h₂-验收)。

## 数据布局

带 `repo` 参数的水分子和 Si 脚本从 `repo/tests` 读取输入，传 `.` 就能使用本目录。`--pp-orb` 参数直接指向 `tests/PP_ORB`。重新生成基态或原生对照需要相应的 ABACUS 可执行文件。对支持 `--reuse` 的脚本，可直接使用已有结果，保留其 `INPUT.info` 中的轨道和赝势路径。

| 目录 | 用途 |
| --- | --- |
| [PP_ORB](PP_ORB/) | H、O、C、Be、Si 的数值原子轨道和赝势 |
| [02_NAO_Gamma](02_NAO_Gamma/) | H₂ 动能及非局域赝势对第二个原子位移的导数 |
| [03_NAO_multik](03_NAO_multik/) | Si 重叠矩阵、H₂O 和碳的位置矩阵及对应几何 |
| [08_RI](08_RI/) | H₂O 的 Γ 点激发能与力、Si 多 $k$ 点对照的模板 |

## 来源

数据取自 [ABACUS 测试集的 `09b6f95e2` 快照](https://github.com/deepmodeling/abacus-develop/tree/09b6f95e2959bac057b56d43041ad04c9c43ed04/tests)，与本次引入的 pyabacus-int 原生快照一致。子模块已有的文件通过相对符号链接复用。其余文件保留原始数值和署名，整理了行尾空白。为兼容已有脚本，`tests_basic_nao_gamma` 和 `tests_basic_nao_multik` 分别沿用 `02_NAO_Gamma` 和 `03_NAO_multik` 目录名。

`C_ONCV_PBE-1.0.upf`、`H_ONCV_PBE2PZ-1.0.upf` 及链接的 SG15 赝势保留了 © 2015 The Regents of the University of California 的声明，按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。生成方法和文献见各文件的 `PP_INFO`。`Si.pz-vbc.UPF` 的文件头署名为 Von Barth-Car。参见 [ABACUS 许可](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/LICENSE) 和 [pyabacus-int 的第三方声明](https://github.com/maki49/pyabacus-int/blob/66d9d6ba3354dfd75dc7b6bca3f59ae1bfbeea95/THIRD_PARTY_NOTICES.md#examples-and-tests)。

结构优化的 BeH₂ 算例采用 ABACUS 的 `tests/08_RI/lr_relax_lda_beh2` 结构和 `tests/PP_ORB` 中的 Be 轨道及 SG15 赝势（原生版本 `5064965fa`）。INPUT 按闭壳层固定占据调整。算例的低截断仅用于简并组跟踪回归。

CH₄ 的初始几何取自同一原生版本的 `tests/08_RI/lr_relax_lda_ch4`，用于检查 JT 畸变后从三重简并到单态的跟踪。
