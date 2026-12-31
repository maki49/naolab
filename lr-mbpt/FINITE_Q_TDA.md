# 有限 $q$ 的 LR-TDA 与激子特征标

用一次 ABACUS LCAO 基态计算不同总动量 $q$ 的电子–空穴激发。输入是整数占据、有带隙的标量或共线自旋基态。当前实现共振 TDA 块，提供 RPA（Hartree）、LDA（Slater/PZ）、PBE、HF、PBE0、HSE 和[通用 RSH](../dft/README.md#长程修正与自定义-rsh) 核。输出为激发能、复振幅和本征对残差。闭壳层可用 stateid 直接读取同次求解的数组，分析 $q$ 的小群和指定根子空间的特征标。[求解器](src/finite_q.py) · [内存适配](src/stateid_adapter.py)

## 从内存读取基态

[`FiniteQTDA.from_scf(state, q)`](src/finite_q.py) 接受 [`run_scf` 返回的状态](../dft/README.md#内存接口)。同一基态算多个 $q$ 时，可先构造 `g = PeriodicOrbitals.from_scf(state)`，再调用 `FiniteQTDA(g, q)`。杂化泛函使用与基态匹配的局域核和 RI 相互作用。含 NLCC 时在价密度加芯密度上求核，激发过程中固定原子核。

`nspin 1` 使用单重态。`nspin 2` 保留 $i\uparrow\to a\uparrow$ 和 $i\downarrow\to a\downarrow$ 两块，Hartree 势来自两块之和，自旋 XC 核耦合两块。精确交换按相同自旋收缩，两块共用一次 RI 拟合。不同自旋的占据带数可以不同，`roots.spin_amplitudes[s]` 返回该通道的 `(root,k,i,a)` 数组，跳过没有占据态的通道。自旋翻转和磁态的 stateid 分析尚未接入。

`unrestricted=True` 或 `--unrestricted` 在 `nspin 1` 的轨道和能量上展开两自旋，电荷密度与占据平分。`nocc` 和 `nvirt` 可各给一个数或依次给上、下自旋两个数。单值指定两通道相同的态数。省略时沿用输入窗口，未指定窗口则用所有可用带。开壳层每根振幅按自旋、空穴 $k$、占据带、空带依次展平。命令行的 `--output` 同时保存各自旋的轨道区间和振幅。

```python
from dft import run_scf
from lr.finite_q import FiniteQTDA

state = run_scf("dft/examples/h3", symmetry=1)
op = FiniteQTDA.from_scf(state, [1/3, 0, 0], nocc=(2, 1), nvirt=(1, 2))
roots = op.solve(2, symmetry=True)
up, down = roots.spin_amplitudes[0], roots.spin_amplitudes[1]
```

## 共线磁群

`solve(symmetry=True)` 用 SCF 的初始磁矩以及实际 FFT 和 $k$ 网格确定保持 $q$ 的操作。无 SOC 时，自旋互换与复共轭可以独立处理。线性操作作用在（自旋，$k$）上。若某个操作互换上下自旋，两个通道的活性带窗口必须相同。其余情况允许窗口大小不同。程序会检查 KS 缝合矩阵的闭合性、度量和能量。

对含磁子晶格平移的非原胞，按旋转和原子置换标识操作，保留平移的 Bloch 相位。求全谱的低根时，若反幺正操作关联两个不同表示，只求其中一个，另一个由缝合矩阵和复共轭恢复。最终根数可能超过请求值，以保留完整的伙伴态。`roots.full_residuals()` 可在原空间检查各根。开壳层分块使用原胞积分，支持低秩交换。下节的标量交换约化和预投影积分选项限闭壳层。

## 有向交换输出块的对称性约化

闭壳层杂化计算可选 `sector = FiniteQTDA.from_scf(state, q, exx_symmetry=True)`，命令行对应 `--exx-symmetry`。需要带 `symmetry` 依赖的 stateid。程序用 SCF 的轨道系数、重叠矩阵及原子和网格信息在内存中计算缝合矩阵，`sector.symmetry.irreps` 同时给出与操作顺序对齐的小表示。选带窗口需要保留完整的对称伙伴。

- `sector.apply(x)` 使用使当前振幅只差一个相位的操作。固定 $Q$ 的原胞平移对任意输入成立，在有限 $Q$ 的展开晶胞中只需收缩左端位于参考原胞的输出块。
- `sector.apply_block(X)` 接受形状为 `(ntrans, ncolumns)` 的一批向量，保留使这批向量张成的空间封闭的操作。实际使用振幅检验封闭性，无需预先给它们指定不可约表示。一般的单个试探向量在 $Q=0$ 可能没有可省的块。
- LibRI 仍接收完整的有向密度。实部和虚部收缩后合并，按相位、原子轨道旋转和列混合恢复其余输出。可在调用后查看 `len(sector.exchange_stars.sectors)` 和 `sector.exchange_stars.count` 比较代表块数与总块数。

## 按 $Q$ 小群的不可约表示求解

在闭壳层标量计算中，`sector.solve(nroots, symmetry=True)` 对所有非空表示分别求低根，按能量合并。只求部分表示时使用 `sector.solve(nroots, irreps=[...])`。命令行分别为 `--symmetry` 和 `--irreps`，均可配合迭代或直接对角化。默认仍在完整跃迁空间求解。

```python
from lr.finite_q import FiniteQTDA

sector = FiniteQTDA.from_scf(state, q)
sym = sector.symmetry
for j, (D, m) in enumerate(zip(sym.irreps, sym.multiplicities)):
    print(j, D.shape[-1], m)  # local index, partner dimension, block size
roots = sector.solve(6, symmetry=True)
print(roots.energies_ry, roots.irrep_indices)
```

编号从 0 开始，对应当前加权 $k$ 网格、FFT 网格和 $Q$ 共同允许的幺正操作。每个 `D[g]` 对应 `sym.operations[g]`，包含分数平移的相位。不同结构、网格和 $Q$ 下应重新核对编号。带窗口若截断了 KS 对称伙伴，程序会拒绝约化。可用 `roots.analyze()` 进一步分析恢复后的物理态。

[局部基和矩阵作用](src/irrep.py)按每条 $k$ 轨道的稳定子投影构造独立基，全部代表点一起参与求解。对维数 $d_\lambda$、重数 $m_\lambda$ 的表示，求解器仅迭代长度为 $m_\lambda$ 的向量 $z$。每次作用按需展开一个伙伴，调用完整的 AO 计算，再按整条轨道回投。只保存局部稀疏基和缝合矩阵。可用 `sector.irrep(j)` 单独调用 `expand(z)`、`project(x)`、`apply(z)` 和 `partners(z)`。

`nroots` 按所选表示中的物理态计数。最后一根所在的 $d_\lambda$ 重态会完整返回，实际根数可能多于请求值。跨表示的偶然简并需要另行检查。输出振幅恢复到原始 KS 规范，NPZ 的 `irrep_indices` 逐根标记表示。约化时 `residuals_ry` 为求解块内的残差，调用 `roots.full_residuals()` 可对每一列用未筛选的完整算符独立复核，MPI 时需要所有进程参加。若只需很少的根，遍历所有表示的代价可能高于直接迭代完整空间。

### 自适应分配各表示的求根数

迭代求解多个表示时，默认先试算，再按能量追加。设目标为 $N$ 个物理态。每个独立根贡献 $d_\lambda$ 个伙伴，单块最多需算 $K_\lambda=\min(m_\lambda,\lceil N/d_\lambda\rceil)$ 根。

1. 同一批表示的初始根数取 $\min(K_\lambda,\lceil N/\sum_\nu d_\nu\rceil)$。当 $m_\lambda\le 10 K_\lambda$ 时，加倍的试探子空间已达到或超过 LOBPCG 的块宽限制，直接一次求足该块的 $K_\lambda$ 根。
2. 将各块已求得的能量按伙伴数重复，取合并后第 $N$ 个能量 $E_*$。若已知态不足 $N$ 个，先取 $E_*=+\infty$。每块的末根能量是该块后续能量的下界。
3. 在尚未达到上限的块中，选择末根能量最低的一块。若其末根高于 $E_*+2\,\mathrm{tol}$，或所有块均已达到上限，即可结束。否则将该块的根数翻倍，最多取 $K_\lambda$，再更新 $E_*$。这里的余量用于覆盖比较两端的残差容差。LOBPCG 保留上轮本征向量作初值，并用与它们正交的低带隙方向补足列数。

SA-RI 在追加求根时复用 RI 数据。若缓存交换矩阵受内存限制而分批，则每批独立选取足够的低根，最终跨批合并。整个过程只保留当前表示的格点表。小块或接近全谱的请求可能没有加速。传入 `sector.solve(N, symmetry=True, adaptive=False)` 或使用 `--no-adaptive` 可恢复固定配额。显式对角化、单表示和完整跃迁空间求解均保持单次求解。

### 在约化求解器中筛选 EXX 输出

同时启用 `symmetry=True` 和 `exx_symmetry=True` 时，求解器直接复用已知的 $D^\lambda(g)$。若 $\mathcal U_g\mathbb X=\mathbb X D^\lambda(g)$，恢复目标列所需的伙伴系数就是 $D^\lambda(g)^\dagger e_0$。需要多列时只对交换分支提供同一 $z$ 的伙伴，格点响应和回投仍只处理第 0 列。

- 默认策略先检查保持第 0 列方向的子群 $H=\{g:D^\lambda(g)e_0\propto e_0\}$。若 $[G_Q:H]=d_\lambda$，每个完整轨道至多分成 $d_\lambda$ 条子群轨道，单列收缩的总输出块数不会更多。此时只用一列。其余情况用全部伙伴。一维表示用一列即可利用整个 $G_Q$。
- 指定 `exx_symmetry="partners"` 可强制使用所有伙伴和完整小群，比较两条路径。单独对任意振幅调用 `apply` 或 `apply_block` 时仍按实际输入判断封闭性。代表块数以一列为单位，评估工作量还应乘以实际收缩列数。

```bash
.venv/bin/python -m lr.finite_q h2-ddh.npz --q 0 0 0 --symmetry --exx-symmetry --nroots 3
.venv/bin/python -m lr.finite_q h2-ddh.npz --q 0 0 0 --symmetry --exx-symmetry partners --nroots 3
```

[回归测试](test/test_symmetry.py)用金刚石结构 Si 的 $2^3$ 含 Γ 网格检查多维表示。在 $Q=(1/2,1/2,0)$，完整小群把 128 个有向块约化到每个伙伴 6 块，双重态共收缩 12 块。该算例的单列路径按表示需要 7 或 9 块。两种路径都用未筛选的算符核对。

## 为 STE 准备未畸变晶格的激子基

每个 $Q$ 可独立选取根数。默认 `roots = sector.solve(nroots)` 迭代求低根，`sector.solve(nroots, solver="direct")` 对显式矩阵直接对角化。需要完整谱时传 `nroots=sector.gaps.size`。两条路径返回相同布局的能量、振幅和残差，都不会生成原子导数或求 Z 方程。命令行可以直接保存给 STE 使用的振幅。

```bash
.venv/bin/python -m lr.finite_q h2-ddh.npz --kernel pbe0 --q 1/3 0 0 \
  --casida-solver direct --nroots 3 --output excitons.npz
```

逐步扩大激子能量窗口，保留窗口边界完整的简并多重态，用自陷能、平衡位移和 Stokes 位移检验截断收敛。根数较多时可以比较迭代与直接对角化成本。对 $N$ 维复跃迁空间，单份显式矩阵需要 $16N^2$ 字节。Li₂O₂ 的 $32\times18\times62=35712$ 个跃迁对应约 19.00 GiB，还要容纳算子、求解器工作区和输出向量。直接求解按批生成矩阵列，全部 $N$ 列仍需计算。对这种规模，先用部分谱做根数收敛测试更合适。

## 固定比例的介电依赖杂化泛函

闭壳层全局 DDH 使用 `dft_functional pbe0` 和给定的 `exx_fock_alpha`。程序从 SCF 读取 $\alpha$，在所有 $Q$ 固定该值。局域核为 $(1-\alpha)f_x^{\rm PBE}+f_c^{\rm PBE}$，全程 Coulomb 核的 RI 交换乘一次 $\alpha$。文件和内存入口都按原生 LR 的密度和梯度计算 Libxc 二阶导数。DFPT 对基态 SCF 的分段势求导，使用基态的低密度、小梯度判据。当前没有求介电张量或对 $\alpha$ 求导。

`FiniteQTDA(..., low_rank_exchange="all")` 或 `--low-rank-exchange all` 在原胞活性带窗内分解 $X_k^T$，行对应 $k+Q$ 的电子，列对应 $k$ 的空穴。使用[低秩 RI 交换](../ri/README.md#低秩-ri-交换)时，半变换跨 $Q$ 复用，无需展开 $Q$ 相容超胞。默认 `off` 保持原有路径。可以与小群分块、代表格点结合，不能同时指定实空间交换块约化或非 `ao` 的 `symmetry_exchange`。半变换和格点缓存共用 `symmetry_memory_mib` 预算。

命令行也接受基态 NPZ。下例采用 $\alpha=0.32$ 的 [H₂ 输入](../dfpt/examples/h2-ddh)，与 DFPT 共用全带 KS 态。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m dft dfpt/examples/h2-ddh --output h2-ddh.npz
.venv/bin/python -m lr.finite_q h2-ddh.npz --kernel pbe0 --q 1/3 0 0 --output tda-ddh.npz
```

## 运行

以下命令使用 ABACUS 文件。

基态用 `basis_type lcao`、`nspin 1` 或 `nspin 2`、`symmetry -1`、`out_wfc_lcao 1`，并用 `nbands` 留出空带。算例目录包含 `INPUT`、`STRU`、`KPT`、`OUT.<suffix>`，以及输入中指向的轨道和赝势。$q$ 用原胞倒格分数坐标，每个 $k$ 必须能在已有全网格中找到等权重的 $[k+q]$。同一份基态可以重复用于满足这个条件的多个 $q$。文件入口的局域 XC 核使用价电子密度，目前要求 UPF2 的 `core_correction` 为假。[基态读取与原胞轨道](src/periodic_orbitals.py)

下面以岩盐 LiF 的 $4\times4\times4$ 网格为例。轨道和赝势目录采用 SG15 和 Orb-v2 的布局，可以把前两条路径改为本机的位置。只运行谱时，Python 环境需要 [pyabacus-int](../ao/README.md#安装)、NumPy、SciPy，以及对应核使用的 Libxc 或 pylri。计算特征标时再安装带有限 $q$ 支持的 stateid，本次验证使用提交 `f04ff36`。[LiF 输入](examples/lif/INPUT) · [原胞和轨道文件名](examples/lif/STRU) · [k 网格](examples/lif/KPT)

```bash
pp="$HOME/work/pp_orbs/SG15_ONCV_v1.0_upf"
orb="$HOME/work/pp_orbs/Orb-v2"
work=build/lif-q
mkdir -p "$work"
cp lr-mbpt/examples/lif/{INPUT,STRU,KPT} "$work/"
printf 'pseudo_dir %s\norbital_dir %s\n' "$pp" "$orb" >> "$work/INPUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$work" && abacus > scf.log)

.venv/bin/python -m pip install -e '../stateid[symmetry]'
.venv/bin/python -m lr.finite_q "$work" --q 1/4 0 1/4 --nocc 3 --nvirt 4 --nroots 4 \
    --groups 1,2 3 --stateid "$work/delta.json" --output "$work/delta.npz"
mpiexec -n 2 .venv/bin/python -m lr.finite_q "$work" --q 1/2 0 1/2 --nocc 3 --nvirt 4 --nroots 5 \
    --groups 1,2 --stateid "$work/x.json"
```

Python 中可以直接取得结果。下面两次求解共享基态的轨道、AO 重叠矩阵和格点采样，在匹配的杂化基态上，连续求解展开周期相同的动量时也复用 LibRI 交换积分。MPI 下所有 rank 以相同顺序求解，特征标可以只在 rank 0 上计算。

```python
from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals

ground = PeriodicOrbitals("build/lif-q")
for q in ([0.25, 0, 0.25], [0.5, 0, 0.5]):
    roots = FiniteQTDA(ground, q, kernel="pbe", nocc=3, nvirt=4).solve(nroots=4)
    if ground.comm.rank == 0:
        report = roots.analyze([[1, 2]])
        print(roots.energies_ry[:2], report["little_co_group"])
        for op in report["subspaces"][0]["operations"]:
            print(op["rotation_fractional"], op["translation_fractional"], op["character"])
```

- 闭壳层 `roots.amplitudes` 的四个轴依次是根、空穴 $k$、占据带 $i$、空带 $a$。`roots.to_stateid()` 将 `X`、$C(k)$ 和 $S(k)$ 的内存数组、实球谐 AO 标签、晶胞、能量及 $k\to[k+q]$ 索引放进 `TDAData`。可选的 NPZ 和 JSON 分别保存谱和分析报告。
- `nocc` 从 HOMO 向下取，`nvirt` 从 LUMO 向上取。纯 KS 输入默认使用所有已保存的带。读取已有 `ks-lr` 输入时沿用其带窗口。各 $k$ 的占据端和空带端使用带的全局序号。
- `analyze([[1,2],[3]])` 中根从 1 开始计数。省略分组时按相邻能量差 $10^{-4}$ eV 分组。所选带窗口、网格和根子空间须在小群操作下闭合。若最后一根切断多重态，增加 `nroots` 或指定前面完整的根组。默认报告激发算符的特征标，可传 `scope="total_state"` 包含基态行列式的相位。报告保留 Seitz 平移及复特征标。`little_co_group` 是相应旋转点群的 Hermann–Mauguin 符号。

## 固定 $q$ 扇区中的矩阵作用

令 $K=[k+q]$，$w_k$ 的和为 1。$\psi_{nk}=\sum_\mu\chi_{\mu k}C_{\mu n}(k)$ 采用 ABACUS 的 $e^{+2\pi i k\cdot R}$ 原胞 Bloch 相位。`X` 存在带 $\sqrt{w_k}$ 的正交跃迁坐标中，满足 $\sum_{kia}|X_{kia}|^2=1$。在一次矩阵向量乘中先构造有向跃迁密度

$$
t_{kia}(r)=\psi_{ik}^*(r)\psi_{aK}(r),\qquad
d_q(r)=\sum_{kia}\sqrt{w_k}\,t_{kia}(r)X_{kia}.
$$

把 $d_q=e^{i q_{\rm cart}\cdot r}\tilde d_q$ 的周期部分作 FFT。Hartree 在 Ry 中的乘子是 $8\pi/|G+q_{\rm cart}|^2$，使用基态电荷截断，只在总波矢为零时置零。非零 $q$ 的 $G=0$ 项参与计算。单重态的 Hartree 响应另乘 2。PBE、PBE0 和 HSE 中对响应密度求梯度和对响应通量求散度都用 $i(G+q_{\rm cart})$，基态密度梯度用 $iG$。[FFT 与 Bloch 相位](../periodic/bloch.py) · [Libxc 导数](../xc/libxc.py)

记单重态局域响应势为 $v_q[d]$。它包含上述 Hartree 项和选定泛函的绝热 XC 响应，本地密度核以 Hartree 给出时，LDA 项为 $4f_{\rm xc}(r)d_q(r)$。最终作用是

$$
(AX)_{kia}=(\epsilon_{aK}-\epsilon_{ik})X_{kia}+
\sqrt{w_k}\int_{\Omega}t_{kia}^*(r)v_q[d_q](r)\,dr
+\alpha(K_{\rm x}X)_{kia}.
$$

最后一项用于 HF、PBE0、HSE 和 RSH。Hartree 和半局域 XC 只需对单坐标响应场剥去 $q$ 相位，始终在原胞计算。精确交换依赖两个端点的有向跃迁密度，满足 $P_q(r+R,r'+R)=e^{2\pi i q\cdot R}P_q(r,r')$。周期 RI 接口按两个端点同时平移后矩阵不变来还原实空间块。因此只显式展开使 $q$ 相位为 1 的最小对角周期。均匀含 Γ 的完整直积网格上，若第 $j$ 轴有 $N_j$ 点且 $q_j=m_j/N_j$，该方向展开 $L_j=N_j/\gcd(N_j,m_j)$ 胞，保留 $M_j=N_j/L_j$ 个超胞动量。Spencer 截断仍按完整 Born–von Kármán 体积计算。

记 $n=\prod_j L_j$，$M=\prod_j M_j$，$nM=N_k$。用 $e^{2\pi i k\cdot s}/\sqrt n$ 将两端轨道嵌入显式晶胞内的第 $s$ 个原胞，记为 $U(k)$。$k,K$ 折到同一超胞动量 $\kappa=[Lk]=[LK]$。空穴在左、电子在右，故相对平移 $T$ 的 Fourier 相位为正。

$$
P(0,T)=\frac1M\sum_\kappa e^{2\pi i\kappa\cdot T}
\sum_{k\to\kappa}U_o(k)^*X_k U_v(K)^T,\qquad
(K_{\rm x}X)_k=U_o(k)^T\left[\sum_T e^{-2\pi i\kappa\cdot T}H^x(0,T)\right]U_v(K)^* .
$$

[周期交换](src/periodic_exchange.py)在原胞完成带与 AO 的变换。将上式的 $U$ 展开，记 $t,s$ 为超胞内空穴和电子所在的原胞，$R=s-t+LT$ 为相对原胞平移，$LT$ 表示分量相乘。把超胞内的 $1/n$ 和剩余网格的 $1/M$ 合到一次原胞逆 FFT 中，

$$
\begin{aligned}
 D(R)&=\frac{1}{N_k}\sum_k e^{2\pi i k\cdot R} C_o(k)^* X_k C_v(K)^T,\\
 P_{ts}(0,T)&=e^{2\pi i q\cdot s}D(s-t+LT),\\
 \bar H(R)&=\frac1n\sum_{t,s,T:\,s-t+LT\equiv R}
              e^{-2\pi i q\cdot s}H^x_{ts}(0,T),\\
 (K_{\rm x}X)_k&=C_o(k)^T
       \left[\sum_R e^{-2\pi i k\cdot R}\bar H(R)\right] C_v(K)^* .
\end{aligned}
$$

同余按完整 Born–von Kármán 周期判断。LibRI 仍在 $q$ 相容晶胞中分别收缩实部和虚部，得到已含交换负号和 Ry 换算的 $H^x$，外层乘一次杂化比例。原生 AO 布局合计有 $N_k n N_{\rm AO}^2$ 个元素，带变换只需处理 $N_k N_{\rm AO}^2$ 个原胞元素。每个进程只变换本地分片覆盖的不同原胞 AO 行，不保存展开的超胞轨道。不同 $q$ 可复用相同的拟合布局，平移相位按当前 $q$ 更新。

局域项使用与 DFPT 共用的 [原胞格点积分](../ao/README.md#有限动量的原胞积分)。记 $C_o,C_v$ 为所选占据和空带系数，格点收缩的电子端在左，`X` 的存储顺序为空穴在前。对每个自旋通道先形成 $P_k=C_v(K)X_k^T C_o(k)^\dagger$，将 $\sqrt{w_k}$ 传给 `density`。`project` 得到局域算符 $V_{Kk}$ 后按 $\sqrt{w_k}[C_v(K)^\dagger V_{Kk} C_o(k)]^T$ 投回跃迁空间。即使 $q=0$ 也保留复数有向矩阵。显式采样的 KS 波函数仅用于[测试对照](../ao/test/sampled.py)。

MPI 将原胞实空间格点沿 $x$ 分片，FFT 转置到倒空间的 $y$ 分片。各 rank 累加本地格点投影。交换的 RI 几何和有向 AO 矩阵都按第一原子分片。KS 系数、$S(k)$、跃迁向量和求出的根在各 rank 保留一份。局域核和杂化核均默认按需计算矩阵向量乘。直接求解时 rank 0 按列组装显式矩阵，所有 rank 协作计算每次作用。部分谱的 LOBPCG 使用 $k\to[k+q]$ 的跃迁能隙预条件，并按同一对动量构造初猜。[并行 FFT](../periodic/domain.py) · [初猜及求解器选择](../linalg/README.md)

## LiF 的小群和激子特征标

同一岩盐原胞和 $4^3$ 体网格，PBE，取最高三条价带和最低四条导带，共 768 个跃迁。对前两根组成的二维子空间取表示矩阵的迹。原点取 Li，$C_4$ 和 $C_2$ 均绕 Γ–X 轴，$i$ 表示以原点为中心的反演。表中能量为该双重态的单根激发能。

| 原胞倒格坐标 $q$ | 小余群 | 操作代表数 | 激发能 (eV) | $\chi(E)$ | $\chi(C_4)$ | $\chi(C_2)$ | $\chi(i)$ | 表示 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| $(1/4,0,1/4)$，Γ–X 中点 | $C_{4v}$（4mm） | 8 | 9.583053 | 2 | 0 | −2 | 不属于小群 | $E$ |
| $(1/2,0,1/2)$，X | $D_{4h}$（4/mmm） | 16 | 10.076492 | 2 | 0 | −2 | −2 | $E_u$ |

这两个双重态的逐操作特征标等于横向极矢量的迹 $\operatorname{tr}R-\hat q^T R\hat q$，$R$ 是笛卡尔旋转，最大差分别为 $1.55\times10^{-9}$ 和 $1.09\times10^{-9}$。Γ–X 中点和反向动量前八根的最大能差为 $3.5\times10^{-13}$ Ry。实空间原胞平移 $L$ 在激发算符上给出 $e^{-2\pi i q\cdot L}$，例如沿第一原胞基矢平移在两个中点分别给出 $-i$ 和 $+i$。

在此体网格上，中点第三根为 10.482654 eV，四个镜面的特征标均为 $-1$，属于 $A_2$。另用 Γ–X 轴上的四点网格试算，同一动量下的第三根是 $A_1$（10.785138 eV）。

体网格的第 6 至第 9 条 KS 带在部分 $k$ 点发生简并，只取最低一条导带会触发 stateid 的轨道闭合检查。算例保存九条带并保留完整的四条导带。作为独立检查，在已有 ABACUS 的 $2^3$ 网格 LiF 基态上采用其五占据带、一空带窗口，$q=0$ 的最低六根与原生 PBE-TDA 最大差为 $5.16\times10^{-10}$ Ry。

## 超胞折叠验证

独立参考是在 H₂ 三倍超胞运行原生 ABACUS 的 Γ 点 KS-LR/LAPACK。原胞每个 $q$ 有三个跃迁，$q=0,\pm1/3$ 的九根合起来覆盖超胞完整跃迁空间。令 $W_q=U_o^*\otimes U_v$，轨道重叠 $U$ 在两次独立 SCF 的规范间变换。除全部本征值外，还逐元素比较每个 $q$ 扇区的矩阵及 $A_{\rm sc}W_q-W_q A_q$，后者也检验扇区间的泄漏。[可重跑的折叠验证](test/verify_finite_q.py)

| 核 | $\max\lvert A_q-W_q^\dagger A_{\rm sc}W_q\rvert$ (Ry) | 九个激发能的最大差 (Ry) |
|---|---:|---:|
| RPA | $1.52\times10^{-8}$ | $4.79\times10^{-10}$ |
| LDA | $9.93\times10^{-9}$ | $4.81\times10^{-10}$ |
| PBE | $9.88\times10^{-9}$ | $7.46\times10^{-10}$ |
| HF | $1.99\times10^{-8}$ | $4.06\times10^{-9}$ |
| PBE0，$\alpha=0.32$ | $1.24\times10^{-8}$ | $5.04\times10^{-9}$ |
| HSE | $1.12\times10^{-8}$ | $1.05\times10^{-9}$ |

```bash
.venv/bin/python -m lr.test.verify_finite_q --work build/h2-lr-fold \
    --abacus /path/to/abacus --pp-orb tests/PP_ORB
OMP_NUM_THREADS=2 mpiexec -n 2 .venv/bin/python -m lr.test.verify_finite_q --work build/h2-lr-fold --reuse
```

PBE0 使用 v3.11.0-beta13 本地构建，其他五种核使用 v3.11.0-beta14。双进程通过相同对照。另一项解析平面波回归检验非零 $q$ 的 Coulomb 首项、跨区折回和独立轨道相位。内存接口的回归对占据/空轨道和二维简并根同时施加复数规范变换，并逐操作核对特征标。[相位与内存接口回归](test/test_finite_q.py)

## 在小表示中缓存交换

闭壳层杂化 TDA 可选 `--symmetry-exchange matrix`，也可以用 [`--symmetry-exchange ri` 或 `ri-aux`](../symbasis/README.md) 保留半变换并按需收缩。该选项启用小表示求解，可结合 `--irreps` 指定块。默认 `ao` 保留逐次 AO 收缩，`auto` 在预算足够时缓存，否则使用既有路径。Python 入口为 `FiniteQTDA(..., symmetry_exchange="matrix")`。普通 `apply` 和 `full_residuals()` 保留独立的 AO 检查能力。

在完整等权的 Γ 中心网格上，按原胞拟合 RI，半变换在同一基态和带窗口下跨 $Q$ 复用。按 $(k,l)$ 同时变换的轨道分批投影，先对全部伙伴取迹，再用轨道大小和伙伴数加权。已含反序对的轨道只计算一次。每个 MPI 进程先合并各原子行的半变换，再按动量对分工，最终每个进程持有相同的小矩阵。

`--symmetry-memory-mib`（Python 的 `symmetry_memory_mib`）默认 1024，单位 MiB，按进程限制新增表、半变换及投影列的批大小。显式选择 `table` 或 `orbitals` 时先预留格点空间，再判断自动交换缓存是否可用。跨 $Q$ 共享的半变换若占用了所需空间，会释放并退回 AO 交换。显式要求的矩阵无法放入时报告内存错误。这个预算不包含原生积分器、FFT、求解器和瞬时收缩工作区，实际进程峰值会更高。

## 缓存代表点的格点数据

`--symmetry-grid`（Python 的 `symmetry_grid`）与交换选项独立。两者任一选用非 `ao` 值就按小表示求解。不指定表示时遍历所有非空块。

| 值 | 每个小表示的格点处理 |
|---|---|
| `ao` | 默认的 AO 密度与势回投 |
| `table` | 在格点轨道代表上缓存所有伙伴的跃迁密度表 |
| `orbitals` | 只缓存代表点上的左右轨道，随试探向量收缩 |
| `auto` | 按上述内存预算依次尝试表、轨道和 AO 路径 |

两种缓存都用完整 Seitz 操作和跨胞相位恢复原 FFT 网格上的密度。Hartree 和 GGA 仍在原网格上计算，势按恢复操作的伴随累加。MPI 只在本地格点代表上保存表或轨道。示例在给定的小表示中求两根。

```bash
python -m lr.finite_q scf.npz --q 0 0 0 --irreps 0 --nroots 2 \
    --symmetry-exchange auto --symmetry-grid auto --symmetry-memory-mib 1024
```

轨道、格点、基组、KS 规范或带窗口有变化时重新构造基态和响应对象。小表示计算要求带窗口在小群下闭合，并安装 stateid 的对称性依赖。
