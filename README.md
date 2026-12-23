# MJWarp Ascend

基于 PyTorch 和 torch_npu 的 MuJoCo Warp 刚体仿真移植，当前版本 0.6.6。以 MuJoCo 3.5.0 和 MuJoCo Warp 3.5.0.2 为数值基线，在昇腾 910B3 实测。支持多环境仿真、接触与摩擦、传感器、轨迹和相机观测。生产部署前需在目标模型和业务负载上完成验收。

视觉环境、训练、采集与相机基准默认每路 384×384。可用 `--size` 覆盖，双相机基准使用 `--sizes`。恢复旧策略时请指定训练时的分辨率。相同视角与环境数下，384×384 的像素数是 64×64 的 36 倍，大批量训练前请检查显存占用。

## 视觉强化学习

支持图像伺服、移动机器人导航和平行夹爪抓取。使用多种渲染后端、按环境随机化、非对称 Actor-Critic、PPO、行为克隆及 DAgger。另提供独立的 Panda 七轴抓取环境，支持多视角 RGB-D 及语言示范采集。

- [Panda Ascend C / 0.6.6](docs/ascendc-panda.md)
- [Panda 在线物理与双相机基准 / 0.6.5](docs/online-physics.md)
- [Panda 相机计算图与延迟测试 / 0.6.4](docs/live-camera.md)
- [Panda 纹理、软阴影与高质量 RGB-D 重放 / 0.6.1](docs/panda-rendering.md)
- [Panda / YCB / Mode-B / 多任务示范 / 0.6.0](docs/panda.md)
- [SpatialRT / RGB-D / VLA / 0.5.0](docs/spatialrt.md)
- [Studio RGB-D / 0.4.0](docs/studio.md)
- [运行训练、继续训练和独立评估](docs/training.md)
- [并行相机、点云、标签、纹理及高斯合成](docs/vision.md)
- [0.3.0 实机实验与兼容限制](docs/validation-v3.md)

在 212 的项目根目录，用以下命令运行单卡示例。物理卡号应按当前资源使用情况调整。

```bash
bash scripts/train-212.sh 3 --task servo --backend triton --graph --worlds 256 --size 32 --updates 10 --checkpoint artifacts/demo.pt
bash scripts/run-212.sh 3 python tools/evaluate_visual.py artifacts/demo.pt --backend triton --graph --ablate
bash scripts/run-212.sh 3 make vision-bench
```

## 从 212 开始

仓库位于 `/mnt/sfs_turbo/j00610714/mujoco-warp-npu`。在 212 宿主机执行下列命令。示例中的物理卡号 7 可以更换，进程内选中的卡为逻辑设备 `npu:0`。

```bash
cd /mnt/sfs_turbo/j00610714/mujoco-warp-npu
npu-smi info
bash scripts/run-212.sh 7 python examples/friction_sweep.py --graph
bash scripts/run-212.sh 7 python examples/humanoid.py
bash scripts/run-212.sh 7 make test-npu
bash scripts/run-212.sh 7 make compare
```

第一个示例给四个滑块相同的初始速度，设置不同的接触摩擦系数并输出位移和速度。测试与基准使用仓库里的源码。复建环境和安装 wheel 见[运行指南](docs/operations.md)。

## 嵌入训练循环

```python
import mujoco
import mjwarp_ascend as mjw

host = mujoco.MjModel.from_xml_path("examples/arm.xml")
model = mjw.put_model(host, device="npu:0")
data = mjw.make_data(model, nworld=256)
graph = mjw.StepGraph(model, data)

data.ctrl[:, 0].fill_(0.4)
graph.replay()
mjw.forward(model, data)
print(data.qpos.shape, data.qpos.device)
```

每次更新控制量时用 `data.ctrl.copy_(actions)`，然后调用 `graph.replay()`。调试时可将设备改成 `cpu` 并用 `mjw.step(model, data)` 替代图捕获和回放。请求 NPU 时，运行库缺失或没有可见卡会直接报错。数据以世界数为第一维。仿真步进不依赖原版 Warp，原版仅用于数值对照。

## 支持范围

| 模块 | 已移植能力 | 需要注意 |
|---|---|---|
| 动力学 | 铰链、滑动、球和自由关节，前向与逆动力学、重力补偿、质心外载荷、惯性盒流体 | 稠密矩阵、固定拓扑。未移植柔性体、插件、椭球流体 |
| [控制与肌腱](docs/forces.md) | 关节、站点、肌腱、曲柄滑块、黏附，肌肉和带激活的执行器。支持滑轮和球柱绕行 | 绕行肌腱不支持附加惯量。暂不支持控制延迟和用户回调 |
| 约束 | Newton、CG、两种摩擦锥、干摩擦、关节与肌腱限位、connect / weld / joint / tendon 等式 | 固定迭代，未实现 PGS、NoSlip、稀疏分岛和热启动 |
| [碰撞](docs/collision.md) | 19 种组合，包括盒对盒、胶囊对盒、部分凸网格和高度场。支持逐环境摩擦与接触力查询 | 未实现通用凸网格互撞和 SDF。圆柱对要求轴线始终平行 |
| [积分与轨迹](docs/trajectory.md) | Euler、RK4、implicit、implicitfast，分步控制、批量控制序列、位姿积分与差分 | 分步模式下 RK4 按 MuJoCo 规则使用 Euler |
| [状态](docs/state.md)与[传感器](docs/sensors.md) | 局部重置、关键帧、动捕、快照、雅可比、IMU、接触、力矩、子树、能量和测距 | 同步采样。部分传感器受对象或约束类型限制 |
| [相机](docs/vision.md)与[射线](docs/raycast.md) | 多视图 RGB-D、点云、分割、法线、网格光栅化、二维纹理、小规模高斯叠加 | 融合算子支持透视平面、球和盒体。未实现通用 PBR、BVH、阴影或 OptiX |
| 运行时 | 单卡多环境、物理与相机 NPUGraph、多卡 DDP 训练 | NPU 使用 FP32，深度缓存使用 FP16。未实现 Warp 编译器或可微物理 |

## 应用迁移

用 `import mjwarp_ascend as mjw` 接入。常用的 `put_model`、`make_data`、`put_data`、`forward`、`step`、`inverse` 与 `reset_data` 均有对应入口。状态采用 PyTorch 张量。原版中的 Warp 数组、`wp.kernel`、内部分配参数和未公开的工作区需要按应用改造。模拟阶段不调用原版 Warp，也不会在 NPU 出错后切换到 CPU 仿真。

新场景可先用[模型检查工具](docs/audit.md)定位不支持的特性，再用任务控制序列验证长轨迹。对已有控制器，`step1` 刷新观测后修改 `data.ctrl`，`step2` 使用新控制推进。直接调用 `contacts(model, data)` 可取得每个候选对的批量接触位置、方向、力和力矩。示例和数据时序见[设计说明](docs/design.md)。

## 目录

```text
src/mjwarp_ascend/
  rendering/                                  相机批处理、Triton、网格与高斯
  environments/                               向量环境、奖励、终止与随机化
  tasks/                                      随包分发的 MJCF 任务
  training/                                   视觉策略、PPO、示范及分布式训练
  model.py, io.py, state.py                   模型编译、批量状态、主机传输
  dynamics.py, math3d.py, support.py           运动学、惯量、雅可比
  forces.py, activation.py, transmission.py   驱动与传动
  spatial_tendon.py, tendon_*.py, fluid.py     肌腱、流体
  collision*.py                               候选对与几何求交
  contact.py, equality.py, cone.py, cg.py      约束求解
  linear.py, forward.py, trajectory.py         动力学求解与积分
  sensor*.py, contact_sensor.py               观测和传感器
  camera.py, render.py, ray*.py, graph.py      成像、射线、NPU 图
examples/                                     机械臂、滑块摩擦、Humanoid
tests/                                        数值对照、接口与回归用例
tools/                                        兼容性检查、上游对照、吞吐基准
scripts/                                      212 容器入口
docs/                                         设计、验证记录、部署与使用
```

参见[0.2.0 物理实测](docs/validation.md)、[环境复建](docs/operations.md)和[贡献指南](CONTRIBUTING.md)。项目采用 Apache-2.0 许可，来源和改动见 NOTICE。
