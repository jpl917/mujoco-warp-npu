# SpatialRT 双相机抓取工作台

在 212 的 `/mnt/sfs_turbo/j00610714/mujoco-warp-npu` 根目录执行示例。卡号 7 按空闲情况调整。已有模型、采集结果和预览留在服务器的 `artifacts/0.5.0/`。推荐权重为 `workcell-bc.pt`。初次短测权重 `workcell.pt` 仅用于排查训练链路。

## 场景与边界

工作台由本项目用 Blender 3.5 Cycles 生成。固定主相机和侧相机分别烘焙 640×640 的 sRGB 颜色和光轴深度，背景只读并跨世界共享。工具柜、零件盒、急停按钮和导轨属于布景，不提供独立碰撞或操作能力。动态前景包括平行夹爪、升降机构和半径 4 厘米的橙色球体。碰撞和奖励继续使用 `grasp.xml` 中的笛卡尔机构。四个运动部件共 884 个顶点、752 个三角形。橙球是当前唯一抓取目标。

使用 [SpatialRT 上游](https://github.com/xkqin/SpatialRT/tree/fbdd7296f723fa32bacb602d2f25956250647aec/ascend_npu) 的原生 Ascend C 固定视角 G-buffer 接口。坐标从 MuJoCo 米制世界反射 X 轴后转换到厘米，四元数由 wxyz 变换为 (x, -y, -z, w)。每个视角独立设置焦距，使用实测深度和动态网格做遮挡。工作垫的接触阴影由适配层近似。传感器输出 RGB 字节、米制光轴深度、相机位姿。此接口无几何体分割，`geom_id` 全部填 -1。当前仅支持 `grasp` 的 `main` 和 `side`，不支持腕部或移动相机，不能叠加 `--studio`。不提供任意场景全局光照。固定相机关闭位姿扰动，保留颜色增益、目标位置和摩擦随机化。更换相机或工作台布局后需重新校准并烘焙。

## 构建与运行

服务器已完成编译。重建需要完整源码、CANN、CMake 和对应的 torch_npu。Python wheel 包含工作台场景和适配器，平台相关原生库由源码构建。安装 wheel 后将 `MJW_SPATIALRT_DIR` 指向对应的 `build/spatialrt` 绝对路径。每进程只使用一张 NPU，保持构建传感器时使用的流。引用编译产物需要保留相邻的 `lib` 目录。

```bash
bash scripts/run-212.sh 7 bash scripts/build-spatialrt.sh
bash scripts/run-212.sh 7 env MJW_SPATIALRT_TEST=1 python -m unittest discover -s tests -p test_spatialrt.py -v
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/benchmark_spatialrt.py --steps 5
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/visual_grasp.py --backend spatialrt --graph --size 128 --worlds 128
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/evaluate_visual.py artifacts/0.5.0/workcell-bc.pt --graph --worlds 128 --seeds 913 1107 3919 --ablate
```

`--graph` 在此后端仅捕获物理步进。原生库通过当前 ACL 流读取 NPU 张量地址，启用主机任务队列时显式同步。测速和采集均在启动进程前设置 `TASK_QUEUE_ENABLE=0`。支持边长为 16 倍数的 32 到 512 方形相机。两个视角各自执行一次原生调用。上游自由视角库作为构建依赖存在，未接到训练接口。

## 示范采集与 VLA 数据

```bash
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/record_workcell.py artifacts/demo/rollout-01 --size 128 --worlds 8 --seed 4171
```

目录必须是新目录。每个世界保存首个回合，自动重置之后的帧被排除。文件清单 `manifest.json` 最后写入，包含时间步长、成功标记、字段约定和 SHA-256。示范由读取真值的脚本教师产生，部署用视觉策略不读取目标真值。下列代码按回合读取，切分训练集时应按回合或场景切分。

```python
from pathlib import Path
import json
import numpy as np

root = Path("artifacts/0.5.0/demos")
meta = json.loads((root / "manifest.json").read_text())
for episode in meta["episodes"]:
    with np.load(root / episode["path"], allow_pickle=False) as data:
        images = data["rgb"]  # [T, 2, H, W, 3], uint8
        depth = data["depth_m"]  # [T, 2, H, W], FP16
        states = data["proprio"]  # [T, 16]
        actions = data["action"]  # [T, 4]
        language = data["instruction"].item()
        print(language, images.shape, actions.shape)
```

图像顺序是主视角、侧视角。K 使用整数像素中心。axes 的列向量是右、上、后，eye_m 是米制光心。观测、状态和时间戳均采自动作执行前，奖励、成功和终止标记对应执行后。控制周期为 10 毫秒。动作为 [-1, 1] 内的 xyz 相对位置设定值和夹爪开合，xyz 满量程 5 厘米，-1 张开、+1 闭合。示范仅有一种文字指令，不包含语言理解或多任务泛化证据。

## 训练复现

```bash
bash scripts/run-212.sh 6 env TASK_QUEUE_ENABLE=0 python -m mjwarp_ascend.training.cli --task grasp --backend spatialrt --graph --size 32 --views main side --worlds 256 --horizon 8 --minibatch 512 --substeps 5 --episode-steps 155 --clone-epochs 18 --dagger-rounds 2 --updates 0 --epochs 1 --lr .000003 --initial-std .2 --eval-steps 155 --checkpoint artifacts/demo-new/workcell-bc.pt --metrics artifacts/demo-new/bc.jsonl
```

先用 256 个世界执行行为克隆，再做两轮 DAgger。该训练在线生成示范，未使用上面的 8 条样例文件。PPO 另做过短测，继续微调可通过 `--init-actor artifacts/0.5.0/workcell-bc.pt` 初始化相同任务、视角和图像尺寸的策略。

重新生成场景需要 Blender 3.5 以及 Python 环境中的 Pillow 和 NumPy。在独立生成目录运行以下命令，第二条会更新包内工作台资源。

```bash
blender --background --factory-startup --python-exit-code 1 --python tools/bake_workcell.py -- build/workcell 640
python tools/pack_workcell.py build/workcell
```

## 212 实测记录

硬件为 Ascend 910B3，CANN 9.0.1，PyTorch 和 torch_npu 2.6.0。工作台原生库在目标服务器编译。512 个世界、每世界两个视角，预热 4 批后计时三轮，每轮 5 批。取整批中位耗时，含位姿更新、RGB-D 输出及工作垫阴影，不含物理步进、网络训练或数据落盘。

| 分辨率 | 并行世界 | 批耗时 ms | 视图/秒 |
|---|---:|---:|---:|
| 64×64 | 128 | 15.98 | 16,018 |
| 64×64 | 512 | 54.15 | 18,909 |
| 128×128 | 128 | 21.07 | 12,152 |
| 128×128 | 512 | 76.02 | 13,470 |

- 新策略每个控制步使用双视角 32×32 图像与本体观测。种子 913、1107、3919 各 128 个随机初始位置，成功数依次为 97、98、103，合计 298/384（77.60%）。相同种子下将 RGB 和深度均置零，合计 0/384。评估限于现有桌面和球形目标。第一次短测仅用一轮 DAgger 和三次 PPO 更新，在种子 913 下成功 0/128。
- 使用已知橙色、球形、尺寸及工作区的几何控制器，在初始位置静止时根据双视角 128×128 RGB-D 定位后执行抓取。种子 913 成功 128/128，最大球心误差 0.276 毫米。该控制器无需学习，不能代表学习策略的准确率。
- 采集示例位于 `artifacts/0.5.0/demos/`，共 8 个回合、1,088 个时间步和 2,176 张 RGB-D 视图。可用 `sequence.png` 查看首个示范的四个阶段。更大规模的语言条件训练还需多物体、多任务及不同指令。
- 仓库中的原始结果位于 `docs/results/0.5.0/`。发布前检查包含原生投影、遮挡、世界隔离、双相机同步和深度有效性。这里只验证了目标服务器的软件环境。
