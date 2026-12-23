# Panda 在线物理的 Ascend C 后端

## 适用范围

`PandaEnv(physics="ascendc")` 在 910B3 上执行内置 Panda、双指夹爪、桌面与三个 YCB 盒体代理的在线接触动力学。脚本提供目标关节角，物体运动由实时求解得到。使用任意不同的 MJCF、通用传感器和完整派生状态时，请继续使用默认的 `physics="tensor"`。原生实现校验随包发布的模型文件与接触对顺序。

一个向量核任务处理一个环境，一次启动执行 5 个 2 ms 子步。关节驱动、重力补偿、质量矩阵、盒体分离轴测试与接触面裁剪、椭圆摩擦锥牛顿求解、隐式速度更新和四元数积分共享片上缓冲。保留 14 对候选体、每对最多 8 点和最多 8 次牛顿迭代。加速度在 FP32 下完全不再变化时结束迭代。单一物体接触机械臂时合并对应的 15 个自由度，多个物体相互接触时使用完整 27 维系统。

`advance` 接收 NPU 上的 FP32 绝对关节目标，形状为 `[环境数,8]`。每次更新 `qpos`、`qvel`、`qacc`、`qacc_warmstart`、时钟和任务状态。支持修改每环境滑动摩擦、广义外力和刚体外力。原生后端直接执行控制步骤，绕过 StepGraph，不依赖 Triton。相机采集会刷新姿态。读取质量矩阵、力或其他派生量之前，显式调用 `mjwarp_ascend.forward(env.model, env.data)`。

## 构建与验证

212 使用现有容器与 CANN 9.0.1。以下命令从仓库根目录执行。复用之前安装的项目环境时请同时重编两个动态库。wheel 包含 Python 接口，原生库从源代码构建。使用安装版时，将 `MJW_PANDA_DIR` 和 `MJW_SPATIALRT_DIR` 设为仓库下 `build/panda` 和 `build/spatialrt` 的绝对路径。

```bash
bash scripts/run-212.sh 5 bash scripts/build-panda.sh
bash scripts/run-212.sh 5 bash scripts/build-spatialrt.sh
bash scripts/run-212.sh 5 env TASK_QUEUE_ENABLE=0 MJW_PANDA_TEST=1 MJW_SPATIALRT_TEST=1 python -m unittest discover -s tests
bash scripts/run-212.sh 5 env TASK_QUEUE_ENABLE=0 python tools/benchmark_online.py --physics ascendc --worlds 1 --frames 100
```

在创建环境前选中设备。仅在创建它的流中运行。数据采集工具 `tools/record_panda.py` 也支持 `--physics ascendc`，采集格式沿用原有接口。仅需 RGB 的控制循环如下。

```python
import torch
from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.live import LiveCamera

torch.npu.set_device("npu:0")
with PandaEnv(1, physics="ascendc") as env:
    with LiveCamera(env, ("free", "wrist"), rgb_only=True) as camera:
        env.reset([5])
        for _ in range(100):
            for _ in range(4):
                success, invalid = env.advance(env.expert())
            rgb = camera.capture()  # [1, 2, 3, 384, 384], reused on next capture
```

## 实测口径与限制

每组画面前推进 20 个子步，即 40 ms 仿真时间。两路同时交付，保留纹理、阴影和各自的视场角。SpatialRT 私有描述符通过带标记的 shadow_mode 传递第二路的毫度视场角，仅在支持扩展的动态库上启用。两个视角各分配 24 个行任务。旧库、超过 384 像素或多环境继续按视角依次绘制。

下表为单卡预热后的同步测量。包含脚本控制与实时物理，排除初始化、策略网络推理、主机图像回传、视频编码及网络。每次完整抓取放置共 400 次控制。单环境使用固定种子 4171，连续重复三轮同一任务。六环境单独运行一轮六种任务。

| 场景 | 物理和控制均值 | 双路渲染均值 | 合计 P95 | 每环境画面组/秒 |
|---|---:|---:|---:|---:|
| 单环境，300 组 | 13.84 ms | 18.83 ms | 36.07 ms | 30.61 |
| 六环境，100 批 | 15.06 ms | 85.87 ms | 107.21 ms | 9.91 |

三轮单环境 300 组的最长耗时为 39.15 ms，启用状态记录后的循环吞吐为 30.06 至 30.45 组/秒。另一次单独测试中 100 组有 2 组超过 40 ms。此结果不保证硬实时。六环境各任务均成功，成功和异常标记与 0.6.5 张量路径逐控制周期一致，采样点物体位置的最大分量误差约 6.71 微米。结果只覆盖这些场景及动作，修改控制分布后应重新验证。

更多原始基线与通用路径见[在线物理基准](online-physics.md)。
