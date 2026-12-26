# LibGDLA 交换、LR 力和基态交换应力

`RIExchange` 和 `PeriodicRIExchange` 通过 `backend="gdla"` 选择 [LibGDLA 的 PeriodicEXX](https://github.com/maki49/LibGDLA/blob/01b7850e118911ac99aa86405efb40969454e189/include/gdla/contractions/periodic_exx.hpp)。默认 `backend="libri"`。两者共用 [AO 分块、MPI 输入检查和单位换算](libri/exchange.cpp)。LibGDLA 使用 LibRI 的张量类型，需要从 $C,V$ 中确定每个原子的辅助基维数。根进程提供输入和按第一原子分区两种方式均可用。

## 版本和构建

当前绑定需要 [LibGDLA PR #40](https://github.com/userchba/LibGDLA/pull/40) 中的 `PeriodicEXX::apply` 和 `set_symmetry`。本机 CPU 回归使用 [LibGDLA 01b7850](https://github.com/maki49/LibGDLA/commit/01b7850e118911ac99aa86405efb40969454e189)、[LibDDLA e5d54e0](https://github.com/userchba/LibDDLA/commit/e5d54e06a3479d6e314707e0965c3e62d3e20fcf)、LibRI `afa2e06` 和 LibComm `965bf90`。仅构建 LibRI 时维持原来的[安装流程](README.md#编译和验证)，无需 LibDDLA 或 LibGDLA。

沿用 pylri 的 MPI、cereal、LibRI 和 LibComm 环境，以下示例在仓库根目录构建 OpenBLAS 版。`LIBRI_DIR` 和 `LIBCOMM_DIR` 应分别指向包含 `include` 的库根目录。

```bash
export LIBRI_DIR="$HOME/LibRI" LIBCOMM_DIR="$HOME/LibComm"
deps="$PWD/build/gdla-deps"
prefix="$deps/install"
mkdir -p "$deps"
git clone https://github.com/userchba/LibDDLA.git "$deps/ddla"
git -C "$deps/ddla" switch --detach e5d54e0
git clone https://github.com/maki49/LibGDLA.git "$deps/gdla"
git -C "$deps/gdla" switch --detach 01b7850

export CMAKE_PREFIX_PATH="$prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib -DBLA_VENDOR=OpenBLAS)
cmake -S "$deps/ddla" -B "$deps/ddla-build" "${common[@]}"
cmake --build "$deps/ddla-build" -j 4
cmake --install "$deps/ddla-build"
cmake -S "$deps/gdla" -B "$deps/gdla-build" "${common[@]}" \
  -DBUILD_TESTING=OFF -DLIBRI_INCLUDE_DIR="$LIBRI_DIR/include"
cmake --build "$deps/gdla-build" -j 4
cmake --install "$deps/gdla-build"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m pip install -Ccmake.define.BLA_VENDOR=OpenBLAS \
  -Ccmake.define.PYLRI_GDLA=ON ./pybind11
.venv/bin/python -c 'import pylri; print(pylri.gdla_compiled, pylri.cuda_compiled)'
```

单卡 CUDA 使用独立安装目录。在 LibDDLA 的配置命令加 `-DDDLA_USE_CUDA=ON -DDDLA_USE_CCL=OFF`，在 LibGDLA 加 `-DGDLA_GPU_BACKEND=CUDA`，在两者都指定目标架构，例如 RTX 3090 用 `-DCMAKE_CUDA_ARCHITECTURES=86`。在 pylri 安装命令再加 `-Ccmake.define.PYLRI_CUDA=ON`。Fisherd 使用 GCC 13、CUDA 12.4、Intel MPI、MKL 和一张 24 GiB RTX 3090。单卡测试使用一个 MPI 进程，多卡通信未验证。

## 调用与单位

同一几何只初始化一个 `PeriodicEXX`，矩阵、力和应力共用 $C,V$。矩阵调用 `apply(D, 0.)`，不做能量归约，也不筛去小的跃迁密度块。周期体系传入 `sectors` 时只生成指定的矩阵块。求力和应力时仍对完整输出做收缩。

```python
from pylri import RIExchange

exx = RIExchange(lattice, sites, counts, Cs, Vs, comm=comm,
                 backend="gdla", device="cpu")
hx = exx.apply_exchange(transition)
exx.set_derivatives(dCs, dVs)
f_transition = alpha * exx.exchange_force(transition, transition)
f_relaxed = alpha / 2 * exx.exchange_force(relaxed, gs_dm)
exx.set_stress_derivatives(dCs, dVs)
sigma_exx = 2 * alpha * exx.exchange_stress(gs_dm / 2)
```

这里 `gs_dm` 是两自旋求和的闭壳层密度。`transition` 为有向跃迁密度，`relaxed` 为 $T+Z$ 松弛密度。`exchange_force(L,D)` 返回 $-\partial_R (L:K[D])$，单位 Ry/Bohr。`K` 已含负号和 Hartree 到 Ry 的换算。`set_Ds(D)` 决定内部收缩，`cal_force(L)` 用 $L$ 做最终点积。绑定再对调密度累加另一项。两个参数为同一对象时只做一次并乘二。详见[力的归一化](README.md)和 [HSE06 力各项](../lr-mbpt/src/hse_force.py)。

应力入口接受与 `set_derivatives` 相同的相对位移导数。对 $M=C,V$ 和原始原子对向量 $\mathbf r=\mathbf r_j-\mathbf r_i+\mathbf R A$，先计算 $\partial M/\partial\epsilon_{ab}=(\partial M/\partial r_a)r_b$，再折叠晶格镜像。单独设置应力导数可以避免只算力时生成九组张量。使用对称的单自旋基态密度 $P$，周期情形满足 $P_{ij}(\mathbf R)=P_{ji}(-\mathbf R)^T$。所有 rank 收到同一个 $3\times3$ 张量，单位 Ry/Bohr³，定义为

$$
\sigma_{ab}^{x}=-\frac{1}{\Omega}\frac{\partial}{\partial\epsilon_{ab}}
                 \left(\frac{1}{2}P:K[P]\right)_{P\ \mathrm{fixed}}.
$$

此处只包含固定 AO 密度的显式交换贡献。完整自洽基态应力还涉及重叠、动能、局域势、非局域势、Hartree、半局域泛函及离子等项。`PeriodicRIExchange` 使用和 `apply_exchange` 一致的块字典，密度每个 BvK 剩余类只给一次。

## H₂O 实测

以下计时及单卡记录来自重构前的 [LibGDLA 5b2187a](https://github.com/maki49/LibGDLA/commit/5b2187aae0be168c8bc49b50113e396d262252b0) 和 [LibRI 02b47ea](https://github.com/abacusmodeling/LibRI/commit/02b47ea46513b71bd9b2a748ef146bd8c942f017)。新版 CPU 绑定用相同的两态 HSE06 算例、2 个 MPI 进程和每进程 2 个 OpenMP 线程复核，总力相对 ABACUS 解析力和中心差分的最大绝对差分别为 $4.61\times10^{-7}$ 和 $1.44\times10^{-5}$ eV/Å。

[基态输入与轨道](../lr-mbpt/HSE_FORCE.md#运行)使用 28 Bohr 立方盒、HSE06、实 $\Gamma$ 点、23 个 AO、9 个 $C$ 块和 9 个 $V$ 块。CPU 为 Core Ultra 9 285H、Intel MPI 和 OpenBLAS。两个 BLAS 线程变量均为 1。GPU 数字来自 Fisherd 作业 3246，单卡、单进程、一个 OpenMP 线程。

[计时脚本](test/benchmark_exchange.py)使用同一组双精度 RI 积分，关闭块筛选。矩阵与同密度力使用 HOMO 到 LUMO 的有向密度，混合力的另一端为单自旋基态密度。每个操作先预热 2 次，再交替执行两后端各 31 次。每次取最慢 rank 从进入 Python 接口到返回主机数组的耗时，再取中位数。耗时包括密度传入、通信、收缩和结果归并。积分拟合、构造、导数设置及正确性检查单独执行。表内为 **LibRI → LibGDLA，单位 ms**，括号为耗时比 $t_{\rm RI}/t_{\rm GDLA}$。

| 配置 | 交换矩阵 | 同密度力 | 双密度力 | 交换应力 |
|---|---:|---:|---:|---:|
| CPU 1 MPI × 1 OMP | 2.308 → 1.408 (1.64×) | 13.329 → 9.526 (1.40×) | 28.572 → 19.212 (1.49×) | 16.738 → 13.781 (1.21×) |
| CPU 2 MPI × 2 OMP | 2.531 → 1.761 (1.44×) | 11.898 → 13.003 (0.92×) | 24.609 → 22.709 (1.08×) | 14.804 → 16.860 (0.88×) |
| CPU 4 MPI × 2 OMP | 6.035 → 1.883 (3.20×) | 32.662 → 14.393 (2.27×) | 53.369 → 29.624 (1.80×) | 30.527 → 21.590 (1.41×) |
| RTX 3090 | 5.588 → 1.895 (2.95×) | 59.156 → 16.748 (3.53×) | 118.240 → 33.388 (3.54×) | 87.054 → 23.964 (3.63×) |

在这个体系，CPU 的最短矩阵时间来自单进程单线程 LibGDLA。增加 MPI 进程会放大通信开销，2×2 下 LibRI 的同密度力和应力更快。单卡上没有复现几十倍加速。LibGDLA 在首次设置几何时用时 112 ms，两个后端的 CUDA 初始化时机不同。完整两态 `force_components` 包含拟合、格点和响应方程等工作。按 LibRI、LibGDLA 的顺序，CPU 2×2 分布式分别用时 10.23 和 9.55 秒，单卡分别为 29.83 和 27.84 秒。每种只跑一遍计时，结果只作参考。

另用本机 LibRI 开发分支 `afa2e06` 做了对照。Fisherd 作业 3245 的单卡矩阵和双密度力分别加速 2.73× 和 3.62×。分开跟踪两个后端的 CUPTI 调用记录到了 DDLA 的 `gemm_template_vbatched` 及 LibGDLA 的 `copy_tiles`。本机独立跟踪 GNU OpenMP 并行区，在两个 MPI 进程的 `cal_loop3_CPU` 和 `PeriodicLoop3::run_batch_cpu` 中均实测到 2 个线程。

### 正确性

- [上游 EXX 测试](https://github.com/maki49/LibGDLA/blob/5b2187aae0be168c8bc49b50113e396d262252b0/tests/periodic_exx.cpp)覆盖实数、复数、稀疏周期块、双密度力、复用原密度的力和应力及增量更新。CPU 1、4 进程和 2×2 混合并行通过，Fisherd 单卡作业 3241 通过。
- [pylri 回归](test/test_exchange.py)在 2×2、4×2 下各 rank 的 24 项均通过。单进程 CPU 和单卡各通过 20 项，4 项需多进程。关闭 LibGDLA 后，双进程 LibRI 的 12 项均通过。
- 四种配置每次收缩都对照进程内 CPU LibRI。矩阵最大差 $3.331\times10^{-16}$ Ry，力最大差 $4.441\times10^{-16}$ Ry/Bohr，应力最大差 $2.033\times10^{-20}$ Ry/Bohr³。另将晶胞和原子同时施加 $\pm10^{-4}$ 应变，固定单自旋 AO 密度，在 18 组几何重新拟合 $C,V$，用 LibRI 交换能中心差分核对 LibGDLA 的 9 个应力分量。最大绝对差 $1.10\times10^{-11}$ Ry/Bohr³。
- 完整 LR 使用相同的 23 条 KS 轨道，TDA 窗口为 4 个占据和 2 个空轨道，求前两根。CPU 2×2 分布式 LibGDLA 对单线程 LibRI 的激发能最大差 $3.18\times10^{-13}$ Ry，总力最大差 $3.52\times10^{-8}$ eV/Å。固定并行布局、只换后端时，CPU 2×2 和单卡总力最大差分别为 $3.28\times10^{-13}$ 和 $2.31\times10^{-13}$ eV/Å，松弛密度交换力最大差分别为 $9.88\times10^{-15}$ 和 $1.44\times10^{-14}$ eV/Å。
- 复用 [ABACUS 原生力与 18 个位移](../lr-mbpt/HSE_FORCE.md) 核对两根全部分量。CPU 2×2 和单卡 LibGDLA 总力相对原生解析力的最大差分别为 $4.61\times10^{-7}$ 和 $4.74\times10^{-7}$ eV/Å，相对总能中心差分的最大差分别为 $1.44\times10^{-5}$ 和 $1.45\times10^{-5}$ eV/Å。位移半步为 $10^{-5}$ Bohr。

## 复验

从仓库根目录运行。`ks` 指向含 `INPUT`、`STRU`、`OUT.*/INPUT.info` 和 `OUT.*/wf_nao.txt` 的 HSE06 水分子基态目录，`ref` 指向已有中心与 18 个位移的 ABACUS 参考。可按 [HSE06 验收步骤](../lr-mbpt/HSE_FORCE.md) 生成。仅计时可省去 `--fd-step`。

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_DYNAMIC=false I_MPI_PIN=0 OMP_NUM_THREADS=2
py=.venv/bin/python
ks=build/pylri-gdla/ks-gpu-only
ref=build/pylri-gdla/reference-exx
xc_lib="$HOME/soft/libxc-5.2.3-kxc/lib/libxc.so"
mpiexec -n 2 "$py" -m unittest discover -s pybind11/test
mpiexec -n 2 "$py" pybind11/test/benchmark_exchange.py "$ks" --repeat 31
"$py" pybind11/test/benchmark_exchange.py "$ks" --repeat 1 --fd-step 1e-4
mpiexec -n 2 "$py" -m lr.test.verify_hse_force . "$ref" --reuse \
  --ground-state "$ks" --libxc "$xc_lib" --exchange-backend gdla --distributed
OMP_NUM_THREADS=1 "$py" -m lr.test.verify_mpi hse-force . "$ks" \
  --nvirt 2 --libxc "$xc_lib" --write-reference /tmp/water-libri.npz
mpiexec -n 2 "$py" -m lr.test.verify_mpi hse-force . "$ks" --nvirt 2 \
  --libxc "$xc_lib" --distributed --exchange-backend gdla --reference /tmp/water-libri.npz
```

在已分配单卡的 CUDA 环境，使用同样的 `ks` 和 `ref`，并选择支持 CUDA 的 Python 环境。

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
PYLRI_TEST_DEVICE=cuda "$py" -m unittest discover -s pybind11/test
"$py" pybind11/test/benchmark_exchange.py "$ks" --device cuda --repeat 31
"$py" -m lr.test.verify_hse_force . "$ref" --reuse --ground-state "$ks" \
  --device cuda --libxc "$xc_lib" --exchange-backend gdla
```
