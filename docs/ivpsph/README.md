# IVPSPH / Implicit Velocity Projection

参考论文：Min Hyung Kee, Jinhyung Ahn, Sehyun Park, Kiwon Um, JungHyun Han，
*Implicit velocity projection method for incompressible SPH fluids*，SIGGRAPH Asia 2026，
[DOI: 10.1145/3829340.3842220](https://doi.org/10.1145/3829340.3842220)。

参考代码：[medialab-ku/ImplicitVelocityProjection](https://github.com/medialab-ku/ImplicitVelocityProjection)，
核对版本 `6488b0bffbc944bcb87cae5574f8a0c5e67a25b2`（`scripts/sim/forces/pressure/ip.py`、
`pressure_base.py`、`sph_kernel.py`）。上游称此方法为 **IP**；本仓库使用 **IVPSPH** 名称。
上游 MIT 许可保存在 [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt)。论文 PDF 不随仓库分发。

实现：[solver_ivpsph.py](../../solver/sph/solver_ivpsph.py)。

## 压力投影

沿用论文 Algorithm 1、式 (29)、(30) 和附录 C。令 `d = dt * v`、
`c = rho - rho0`，一次外层更新为：

```text
r      = c + J d
phi    = max(r, 0)
active = (r > 1e-12)
D      = diag(J M^-1 J^T) + epsilon
A      = M + omega J^T diag(active / D) J
rhs    = omega J^T (phi / D)
A delta = rhs                    # matrix-free CG, starting from zero
d      = d - delta
```

每个子步仅在初态位置建立一次邻域、计算密度和对角系数；每轮外层更新重新确定激活约束，
一次 CG 内保持激活约束不变。`J` 与 `J^T` 使用同一梯度离散，包含不等质量和固定粒子，
使 `A` 在动态自由度上保持对称正定。不会组装全局稀疏矩阵，也没有 DFSPH 的压力系数截断。
邻居编号和梯度在子步开始时缓存，包含用于黏性的固定邻居，CG 不重复查询 HashGrid。
缓存按 `[neighbor_slot, particle]` 排列，使相邻 GPU 线程读取连续的粒子列。
初始每粒子容量为 64；若有溢出，会扩容并重建整个缓存，不会截断邻居列表。
缓存占用约 `particle_count * neighbor_capacity * 16` 字节。

与论文 Section 7 一致，密度使用三维 cubic spline，投影梯度使用 spiky 梯度，
支持半径为 `h = 2 * spacing`。因此投影使用的 `J` 是这套混合核离散的密度梯度近似，
不等于 cubic 密度的严格解析导数。黏性使用仓库已有的显式 cubic 梯度模型。

外层停止条件是动态流体粒子的 `mean(max(r, 0) / rho0) <= density_tolerance`。
对均匀 `rho0`，它就是论文式 (30) 的相对误差。CG 停止条件是
`||residual|| <= max(cg_absolute_tolerance, cg_relative_tolerance * ||rhs||)`。
相对 CG 阈值适合本仓库的米制质量尺度，与作者代码的绝对残差平方阈值不同。
密度约束未激活时允许零次更新；外层达到迭代上限仍未收敛，默认抛出异常。
CG 达到上限会保留近似解，并通过 `last_cg_converged=False` 记录。

CUDA 支持条件图时，默认把完整外层投影与内层 CG 循环、归约和收敛判断捕获为
嵌套 CUDA 条件图，每个子步结束才回读统计与迭代历史。
CG 每批记录 `cg_batch_size` 个迭代槽位；每次迭代均检查收敛，剩余槽位可提前停止更新。
固定工作区的分块归约避免条件体内动态分配，迭代数不会超过配置上限。
两个 Newton 状态缓冲各有缓存图；邻居缓存扩容、投影刚度、容差、迭代上限或批量大小变化时重新捕获。
`use_cuda_graph=False` 可使用逐迭代回读的参考路径；CPU 和不支持条件图的 CUDA 环境自动使用该路径。
矩阵乘法还融合了 `D^-1 * active` 缩放，非激活行直接跳过邻域循环。

## 边界和接入范围

本实现使用**静态箱壁体积粒子**，并非论文中 Bender et al. 2023 的完整刚流体耦合实现。
在箱体外侧按约一个流体粒子间距填充至少 `h` 厚的壳层；壳层体素互不重叠，
质量为 `boundary_density * cell_volume`。它们贡献密度、`J_ii` 和 `D`，
不增加 Newton 模型的流体粒子数量，也不参与流体体积统计、表面重建和 USD 粒子输出。

每轮外层更新在评估残差前，将位移投影至半径内缩的箱体范围。
这样停止判断对应于实际可执行的位移，避免积分末尾的墙面截断破坏已计算的密度约束。
积分时处理法向碰撞速度，默认无回弹、无切向摩擦。
关闭 `boundary_particles` 只移除墙面密度贡献；传入 `bound_lo=None, bound_hi=None` 则关闭整个箱体边界。

当前范围：一个 Newton 粒子 world、静止的 `sph:particle_mask != 0` / 零逆质量粒子、
静态箱壁、重力、`state.particle_f` 和显式黏性。非活跃粒子保持原状态且不参与邻域贡献。
Newton 刚体和关节状态原样传递，`contacts` / `control` 不参与流体求解；
尚未移植任意形状边界、运动刚体双向耦合、隐式黏性、隐式表面张力或弹性。

## 使用 solver

```python
from solver.sph.solver_ivpsph import SolverIVPSPH

builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
SolverIVPSPH.register_custom_attributes(builder)
# builder.add_particles(...), mass=rho0*spacing**3, radius=spacing/2
model = builder.finalize(device="cuda:0")
solver = SolverIVPSPH(model, SolverIVPSPH.Config(
    particle_length=spacing,
    bound_lo=(-1.2, -0.28, 0.0),
    bound_hi=(1.2, 0.28, 1.2),
))
state_in, state_out = model.state(), model.state()
solver.step(state_in, state_out, control=None, contacts=None, dt=1/240)
```

模型自定义属性：`sph:rest_density`（默认 1000）、`sph:viscosity`（运动黏度，默认 `1e-6`）、
`sph:particle_mask`（0 为动态）。状态属性：`sph.rho`、`sph.rho_star`。
`rho` 是积分前的 SPH 密度，`rho_star` 是最后一次投影的线性预测值。
`last_density_error`、`last_outer_iterations`、`last_cg_iterations`、`last_cg_residual`、
`last_converged`、`last_cg_converged` 和两个 iteration history 列表可用于诊断。

独立调用者负责 CFL 和显式黏性的时间步限制；solver 的 `step()` 不再细分给定的 `dt`。
公共 IVPSPH 示例使用 `dt <= 0.4 * h / vmax`，其中 `h=2*spacing` 为完整核支持半径，
与作者 `Framework.forward()` 的 CFL 定义一致；同时完整推进每个 `1/60 s` 显示帧。
`--ivpsph-cfl-factor 0.2` 可恢复初版 `0.4*spacing/vmax` 的时间步限制。
IVPSPH 把剩余时间均分为满足 CFL 的子步，避免帧尾出现任意短的剩余子步：
密度漂移修正以位移表示，极短 `dt` 会在 `v=d/dt` 时放大数值速度。

## 示例与验证

见 [溃坝示例与运行命令](../../examples/dam_break/README.md#ivpsph-隐式速度投影)。
默认 `omega=10`、相对密度误差容差 `1e-3`、外层上限 50、CG 上限 100、
CG 相对容差 `1e-4`、CG 批量槽数 4。
`ivpsph_preview.py` 使用独立的性能预设：5 万目标粒子、`omega=20`、CG 相对容差 `0.1`、
批量槽数 2，外层密度预测容差仍为 `1e-3`；它与高精度入口的轨迹不同。
体积粒子边界、非压力力和上游不同，因此不声称复现论文的性能数据。

```bash
python -m unittest unit_test.unit_test_ivpsph unit_test.unit_test_dam_break -v
```

测试包括独立 NumPy 稠密矩阵对照、不等质量/固定/非活跃粒子、
对角系数、正定性、CG 解、压缩收敛、动量守恒、外力、零时间步、墙面密度与转置关系、
不收敛报告、邻居缓存自动扩容、CFL 无短尾步与浮点取整、CPU/CUDA 对照、
批量 CG 与原生 CG 的解和真实残差对照、投影图缓存失效、图与普通水面的几何对照，
以及三个场景的完整帧推进。
2026-12-25 的[集成复测](../../examples/dam_break/validation/ivpsph_integration.json)包括两套环境、完整 300 帧、预览计时和 USD 回读。
初版 GPU 运行记录见 [ivpsph_summary.json](../../examples/dam_break/validation/ivpsph_summary.json)。
性能优化、更新后的 CFL 检查和预览配置见 [性能说明](performance.md)。
线性预测的平均压缩误差小于容差，不代表积分后每个粒子的密度误差或长期体积误差都小于该值。
