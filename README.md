# MJWarp Ascend

基于 PyTorch 和 torch_npu 的 MuJoCo Warp 刚体仿真移植，当前版本 0.1.0。独立 Python 包，处于实机验证阶段。已在昇腾 910B3 上执行批量步进、约束求解、图回放和相机观测。

## 从 212 开始

仓库位于 `/mnt/sfs_turbo/j00610714/mujoco-warp-npu`。在 212 宿主机执行下列命令。示例中的物理卡号 1 可以更换，进程内选中的卡为逻辑设备 `npu:0`。

```bash
cd /mnt/sfs_turbo/j00610714/mujoco-warp-npu
npu-smi info
bash scripts/run-212.sh 1 python examples/friction_sweep.py --graph
bash scripts/run-212.sh 1 make test-npu
bash scripts/run-212.sh 1 make compare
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

## 功能边界

| 模块 | 已实现 | 当前限制 |
|---|---|---|
| 动力学 | 铰链、滑动、球和自由关节，树形多刚体、惯量、重力、外力 | 稠密矩阵，固定拓扑，无柔性体、肌腱、流体或重力补偿 |
| 控制 | motor、position、velocity、仿射增益与偏置、限幅 | 驱动铰链和滑动关节，暂不支持带内部状态的执行器 |
| 约束 | 关节限位、干摩擦、接触摩擦、显式碰撞对、优先级与按环境摩擦 | 金字塔摩擦锥，固定迭代 Newton，无等式约束、NoSlip 或椭圆锥 |
| 碰撞 | 平面与球、盒、胶囊，球与球、盒、胶囊 | 仅这六种组合，不支持盒与盒、胶囊与胶囊或网格碰撞 |
| 积分 | 半隐式 Euler、隐式关节阻尼、四元数更新 | 不支持 RK4、implicit、implicitfast |
| 相机 | 固定模式透视相机，RGB、光轴深度、几何编号 | 基础着色，暂不支持网格渲染、纹理、3DGS 或 OptiX |
| 运行时 | 单卡多环境、原地状态更新、局部重置、NPUGraph | NPU 使用 FP32，不支持自动微分、分布式调度或通用 Warp 内核编译 |

本仓实现了上游常用接口中的一部分，使用独立包名和 torch.Tensor。原版含 `wp.kernel`、Warp 数组或 MJWarp 内部字段的应用需单独改造。导入模型时会对未实现的主要功能报错。每个新模型都应先做差分和长轨迹验证，再扩大规模。

## 目录

```text
src/mjwarp_ascend/
  model.py, io.py             模型编译、状态、主机传输
  dynamics.py, math3d.py      刚体树、质量矩阵、运动学
  forces.py                   关节与执行器
  collision.py, contact.py    碰撞流形、约束和 Newton 迭代
  linear.py, forward.py       线性求解、前向动力学和积分
  graph.py, render.py         图回放和相机渲染
examples/                     MJCF 场景与摩擦实验
tests/                        单元、差分和轨迹测试
tools/                        上游对照和吞吐基准
scripts/                      212 容器入口
docs/                         设计、实测、部署与使用
```

阅读[算法与上游映射](docs/design.md)、[相机说明](docs/rendering.md)、[验证记录](docs/validation.md)和[贡献指南](CONTRIBUTING.md)。项目采用 Apache-2.0 许可，来源和改动见 NOTICE。
