# IVPSPH 预览帧率与精度设置

## 2026-12-25 集成复测

在 RTX 4090、Python 3.12.14、Newton 1.6.0、Warp 1.17.0 下，用下文的 50,232 粒子预览参数单独跑了一轮 EGL 离屏计时。1280×720、含 UI 和每帧水面，300 帧共重建 300 次，剔除前 6 帧后平均 **41.32 FPS**，平均帧耗时 24.20 ms，P95 为 28.88 ms。此次未复测真实 X11 桌面窗口。版本和负载有差异，跨次结果不用于推算加速比。详见[复测命令与结果](../../examples/dam_break/validation/ivpsph_integration.json)。

## 2026-11-16 桌面和离屏计时

2026-11-16，在 RTX 4090 上，**50,232 粒子、1280×720 真实 X11 窗口、
各向异性水面和 UI，平均 36.19 FPS**。完整运行 300 帧、推进 5 秒模拟时间，
每帧重新提取水面，没有跳过模拟时间或复用上一帧水面。
这是下述实时预览配置的结果；内层 CG 精度与对照入口不同。

### 完整过程测量

Python 3.12.13、Newton 1.7.0、Warp 1.19.0；每组在独立进程运行。
前 6 帧用于编译和图捕获预热，统计第 7–300 帧，共 294 个完整帧。
计时包含求解、有限值检查、定期完整诊断、水面重建、上传、GUI、绘制和窗口交换，
在帧末等待 CUDA 与 OpenGL 完成。FPS 为 `1000 / mean(frame_ms)`，
不是各阶段 FPS 或瞬时 FPS 的平均值，不计启动加载、预热与退出写文件。

| 显示方式 | 平均 FPS | 平均帧耗时 ms | P95 ms | P99 ms | 最大 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 真实 X11 桌面窗口，含 UI | **36.19** | 27.63 | 34.14 | 35.55 | 36.08 |
| EGL 离屏窗口，含相同 UI，第 1 次 | 37.14 | 26.93 | 33.28 | 34.80 | 35.71 |
| EGL 离屏窗口，含相同 UI，第 2 次 | 37.09 | 26.96 | 33.79 | 35.52 | 36.16 |

三组均完成 300 帧和 300 次水面重建，最终水面为 63,592 个三角形。
桌面实测平均超过 35 FPS；**还不能稳定锁定 35 FPS**：最后 60 帧平均 32.67 FPS，
整个计时窗口的 P95 帧耗时对应约 29.3 FPS。
机器上有其他 GPU 工作，窗口分辨率、显示系统和 GPU 负载也会影响结果。
原始逐帧记录位于本地 `examples/dam_break/output/ivpsph_realtime/`；
可随仓库查看的摘要及数值检查见
[ivpsph_realtime.json](../../examples/dam_break/validation/ivpsph_realtime.json)。

桌面组按 CPU 墙钟区间观察，求解约 22.64 ms、水面 1.80 ms、绘制 2.58 ms。
这些区间默认不逐段插入 GPU 屏障，GPU 工作可以跨区间完成；
应以独立计量的完整帧耗时为最终 FPS 依据。
需要归属分析时使用 `--synchronized-phases`，它增加同步开销。

上一轮的 **17.19 FPS** 只统计第 7–16 帧短窗口，不能代表整个溃坝过程。
当前测试窗口、执行路径和预览求解参数都已改变，因此不以两者计算纯执行加速比。
[旧记录](../../examples/dam_break/validation/ivpsph_performance.json)保留用于历史对照。

## 实时预览的精度设置

| 参数 | `ivpsph_preview.py` | `ivpsph.py` / solver 默认 |
| --- | ---: | ---: |
| 目标粒子数 | 50,000 | 400,000 |
| 水面体素 m | 0.012 | 0.007 |
| 窗口 | 1280×720 | 1920×1080 |
| 投影刚度 `omega` | 20 | 10 |
| 内层 CG 相对残差容差 | **0.1** | **0.0001** |
| 每次条件图体内的 CG 迭代槽数 | 2 | 4 |
| 外层平均正向密度预测误差容差 | 0.001（0.1%） | 0.001（0.1%） |
| 外层 / CG 迭代上限 | 50 / 100 | 50 / 100 |
| 基础子步 / CFL | 4 / `0.4*h/vmax` | 4 / `0.4*h/vmax` |

实时预览采用较松的内层线性解，减少 CG 次数，再由外层继续校正至原有密度预测门限。
**它不等价于高精度入口的数值轨迹**，36.19 FPS 也不适用于 `1e-4` 的内层容差。
CG 槽数只改变条件判断的批量大小：设备仍在每次迭代后检查收敛，
达到容差或迭代上限后本批余下槽位不更新解。
计算保持 FP32，密度误差汇总使用 FP64。

标准场景用此预览配置检查 300 帧；双柱、高柱各检查 180 帧。
位置、速度和密度保持有限，每个显示帧最后子步的外层误差均不超过 0.001，
相应 CG 均达到配置的残差阈值；各子步未触发外层不收敛异常。
该门限针对线性预测的平均正向压缩，不能解释为每粒子密度、实际体积或长期静水误差上界。
27 项算子、收敛、CFL、CUDA 图和示例检查通过；
Newton 1.5.0 / Warp 1.16.0 上的 17 项 IVPSPH 检查中通过 16 项，
1 项因旧版 Newton 缺少 `ParticleSurface` 跳过。

## 执行优化

- 完整外层投影与内层批量 CG 放入嵌套 CUDA 条件图；每个子步结束才回读统计和历史，
  消除各轮外层与 CG 的 CPU 往返。固定工作区的分块归约避免条件体内动态分配。
- 邻域和梯度每子步缓存一次，按 `[neighbor_slot, particle]` 连续排列；
  矩阵乘法融合激活约束与对角缩放，黏性复用邻居列表。
- 水面重建复用 CUDA 图，工作区按箱体与体素估算，当前预览容量为 1,975,050 个网格单元。
  体素、各向异性和光滑参数没有进一步降低，溢出仍报错。
- 静态箱体与水位刻度只上传一次。
- 修正浮点取整偶尔增加第 5 个基础子步的问题；运动较快时仍根据 CFL 增加子步，
  每个显示帧完整推进 `1/60 s`。

CPU 和不支持条件图的 CUDA 环境保留参考路径；
`--ivpsph-no-cuda-graph` 关闭整个投影条件图。

## 运行与重测

```bash
conda activate fluid-simulation

# 上表的实时预览配置
python examples/dam_break/ivpsph_preview.py

# 50k 粒子，恢复高精度内层线性解；不承诺 35 FPS
python examples/dam_break/ivpsph_preview.py \
  --ivpsph-cg-relative-tolerance 1e-4 --ivpsph-omega 10

# 40 万目标粒子、高精度求解和原水面分辨率
python examples/dam_break/ivpsph.py

# 真实桌面窗口，完整 300 帧计时，平均低于 35 FPS 则返回失败
env -u PYGLET_HEADLESS PYOPENGL_PLATFORM=glx \
  python examples/dam_break/benchmark.py --solver ivpsph --particles 50000 \
  --surface --surface-voxel-size 0.012 --with-ui --width 1280 --height 720 \
  --ivpsph-omega 20 --ivpsph-cg-relative-tolerance 0.1 --ivpsph-cg-batch-size 2 \
  --frames 300 --warmup 6 --target-fps 35 \
  --output examples/dam_break/output/ivpsph_realtime/desktop.json
```

EGL 离屏重测时，将命令前缀换为 `PYOPENGL_PLATFORM=egl PYGLET_HEADLESS=1`，
仍保留 `--with-ui` 以实际渲染 GUI。每组单独运行，避免测试进程互相争用 GPU。
`--reference-ivpsph /path/to/old_solver_ivpsph.py` 可载入旧 solver；
`--no-surface-cuda-graph` 可单独关闭水面图，`--surface-max-grid-cells` 可覆盖工作区容量。
