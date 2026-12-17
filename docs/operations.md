# 安装与复测

## 212 已配置的环境

在宿主机仓库根目录运行 `bash scripts/run-212.sh 1 make test-npu`。脚本在现有 `jpl_drive` 容器内加载 CANN，限制本进程可见卡数量为一，保留原有 Python 依赖搜索路径，并把当前源码放在最前。不会重启容器或修改系统代理。物理卡号需按实时负载选择。

| 组件 | 实测配置 |
|---|---|
| 硬件与指令集 | Ascend 910B3，Linux AArch64 |
| 容器内 CANN | 9.0.1 |
| Python | 3.11.16 |
| PyTorch / torch_npu | 2.6.0+cpu / 2.6.0 |
| MuJoCo / NumPy | 3.5.0 / 1.26.4 |
| 融合渲染 | triton-ascend 3.2.1，使用 212 容器的预装编译工具链 |
| 仅用于对照 | mujoco-warp 3.5.0.2 / warp-lang 1.12.0 |

PyTorch 的版本标记包含 `+cpu`。设备由独立的 torch_npu 扩展注册。确认运行位置应检查状态张量的 `device`、实际芯片名和图回放测试。

## 从干净检出复建

在已配置上述 PyTorch、torch_npu 与 CANN 的容器内执行。下例使用 212 的基础解释器，其他机器请换成对应的 Python 3.11。仓库已有 .venv 时直接使用，不需重建。此环境继承基础包并隔离本项目新装的依赖。

```bash
source /usr/local/Ascend/cann/set_env.sh
/root/miniforge3/envs/automot/bin/python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-build-isolation -e '.[ascend,dev,reference]'
make lint test
ASCEND_RT_VISIBLE_DEVICES=1 make test-npu
ASCEND_RT_VISIBLE_DEVICES=1 make compare
ASCEND_RT_VISIBLE_DEVICES=1 make bench
```

基础环境需有 setuptools ≥ 77 和 wheel。安装普通运行包可省略 dev 和 reference。实机使用 `make build` 生成 wheel 和源码包。在相同平台安装已构建的 wheel 时，可在已满足所有依赖的虚拟环境中执行 `python -m pip install --no-deps dist/mjwarp_ascend-0.3.0-py3-none-any.whl`。

## CPU 开发

在 Python 3.11 虚拟环境中安装匹配平台的 torch 2.6.0、setuptools 和 wheel，然后执行以下命令。

```bash
python -m pip install -e '.[dev]'
make lint test
python examples/friction_sweep.py --device cpu
```

CPU 测试跳过 NPU 专用图回放。新的并行相机图测试还需要 Triton Ascend。上游差分另需 reference 依赖。Warp 在 ARM64 上运行 CPU 参考程序时可能打印缺少 CUDA 驱动的提示。差分报告中的 `reference_device` 和 `candidate_device` 分别给出两侧的设备。

## 排查建议

- 无可见卡时先检查容器设备映射、CANN 和 torch_npu 版本，以及物理卡筛选。脚本中只暴露一个设备，进程内使用逻辑编号 0。
- 遇到模型拒绝加载时先确认报错中涉及的关节、几何组合和求解器。保留碰撞几何的物理意义，避免仅为通过加载而禁用接触。
- 轨迹出现非有限值时，使用 `mask = data.invalid()` 保存异常世界编号，隔离日志，再用 `mjw.reset_data(model, data, mask)` 重置。重置会恢复初始摩擦参数。长期稳定性需结合轨迹误差与任务成功率判断。
- 初次编译图、JIT 和数据回读会影响计时。基准工具预热后同步设备，用整段物理步进耗时计算吞吐量。图捕获使用固定地址，重新分配张量或修改模型后必须重新捕获。
