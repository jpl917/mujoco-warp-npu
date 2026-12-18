# Panda 多物体抓取和 SpatialRT Mode-B

参见 [0.6.1 画质改进与完整位姿采集](panda-rendering.md)。

版本 0.6.0。项目目录为 212 上的 `/mnt/sfs_turbo/j00610714/mujoco-warp-npu`。以下命令从该目录执行，示例使用物理卡 7，容器内映射为 npu:0。需要 torch_npu、原生 SpatialRT 库和项目虚拟环境，采集预览图另需 Pillow。安装 wheel 后，请把环境变量 `MJW_SPATIALRT_DIR` 指向源码构建的 `build/spatialrt` 绝对路径。每个进程使用一张卡，在同一流中创建和调用相机。

## 运行

```bash
# 首次安装或升级原生库时执行
bash scripts/run-212.sh 7 bash scripts/build-spatialrt.sh
# 回归测试，包含原版 MuJoCo 的 18 种组合
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 MJW_SPATIALRT_TEST=1 python -m unittest discover -s tests -p test_panda.py -v
# 指定一个尚不存在的输出目录
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/record_panda.py artifacts/panda-run-01 --worlds 6 --size 96 --views main wrist free --stride 10 --seed 4171
```

`artifacts/0.6.0/panda-rgbd/` 中有一批示例，查看 `views-0.png` 和 `views-5.png`。列依次为主视角、腕部和自由视角。原始资产包为 `artifacts/0.6.0/panda-sources.tar.gz`，解压到独立目录后，可按 `third_party/panda_assets/SOURCES.md` 重新生成训练资产。

## 控制与传感器

```python
from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.camera import LightField

with PandaEnv(worlds=6, device="npu:0", seed=4171) as env:
    camera = LightField(env, ("main", "wrist", "free"), size=96)
    camera.set_view((1.12, -0.55, 0.63), (0.49, 0, 0.10))
    for t in range(400):
        if t % 10 == 0:
            image = camera.capture()
        command = env.expert()
        success, invalid = env.advance(command)
    print(env.instructions, success.tolist(), invalid.tolist())
```

每个世界都有 Panda 七个转动关节、两指和三个独立自由刚体。动作是设备上的 FP32 张量 [B,8]，前七维为绝对关节目标（弧度），最后一维为单指半开度（0 至 0.04 米）。控制周期 10 ms，每次推进五个 2 ms 物理子步。状态 [B,18] 依次为九个关节的位置和速度。使用上下文管理器释放计算图。

`env.reset([0,1,2,3,4,5])` 批量重置，每个世界指定一个任务。物体在三处横向位置随机排列。调用者控制时长和重置，示范时长为 400 步。返回值是每个世界的当前成功标志和异常标志。异常轨迹应丢弃。成功要求连续 10 个控制步满足相应判据。

| 目标 | 抬起并保持 | 移到蓝色区域后松开 |
|---|---|---|
| 泡沫砖 | 0 | 3 |
| 明胶盒 | 1 | 4 |
| 番茄汤罐 | 2 | 5 |

英文指令模板为 `Lift the {object} and hold it above the table.` 和 `Move the {object} to the blue strip and release it.`。抬起判据包括目标中心高于 12.5 cm、夹爪闭合程度及速度限制。放置要求之前抬起，之后张开夹爪且目标中心在蓝区内并低速稳定。

`main` 和 `side` 为固定相机，`wrist` 刚性连接手部，`free` 使用 `set_view(eye, target)` 在世界坐标中指定米制位置和注视点，各世界共享自由相机。支持 32 至 256 的正方形分辨率，边长为 16 的倍数。实时 RGB 为 [B,V,3,H,W] 字节，深度为 [B,V,H,W] 米。无分割输出，几何编号填 -1。

## 数据契约

每条 NPZ 对应一个世界，使用 `np.load(path, allow_pickle=False)`。清单 `manifest.json` 保存种子、任务、目标、槽位、最终成功标志和各文件 SHA-256。按完整轨迹和初始布局划分训练验证集，避免相邻帧泄漏。

| 字段 | 内容 |
|---|---|
| rgb, depth_m | [F,V,H,W,3] uint8 和 [F,V,H,W] float16 |
| views, K | 相机名称和 [V,3,3] 像素内参，左上像素中心为 (0,0) |
| eye_m, axes | [F,V,3] 世界坐标位置，旋转矩阵的列依次为右、上、后。转为 OpenCV 相机到世界旋转时右乘 diag(1,-1,-1) |
| instruction, dt_s | 每条轨迹的英文指令和控制周期 |
| image_step | 每帧图像对应的动作索引，默认 0,10,…,390 |
| qpos_qvel, action, success | [400,18] 动作前状态，[400,8] 命令和 [400] 动作后成功标志 |

默认 10 Hz 图像对应 100 Hz 控制。第 i 帧与 `action[image_step[i]:image_step[i]+10]` 配对。脚本专家使用任务、物体槽位和逆运动学生成动作，物体由接触动力学移动。六条演示用于校验采集链路，不能据此估计视觉模型的泛化成功率。

## 旧版抓取 PPO

现有四维动作的 `grasp` 环境可用下列命令验证多视角 PPO。该入口和八维 Panda 动作空间分开，旧策略权重不能直接驱动 Panda。

```bash
bash scripts/run-212.sh 1 env TASK_QUEUE_ENABLE=0 python -m mjwarp_ascend.training.cli --task grasp --backend lightfield --views main wrist free --worlds 8 --size 64 --graph --updates 1 --horizon 4 --minibatch 32 --epochs 1
```

## 精度边界

- 训练画面由单个六面房间探针、近场桌面和分批深度合成的运动网格组成。单探针在大位移和遮挡处会有误差。自由相机宜在桌面上方工作区内使用。场景没有实时全局光照。
- Menagerie 网格经减面，YCB 贴图转换为顶点颜色。主要模拟手指、桌面和物体接触。汤罐等物体的碰撞体使用盒近似，不适合评估精确滚动。未覆盖机械臂各连杆碰撞和自碰撞。
- 重力补偿、关节增益和质量参数面向仿真示范。部署到实体机器人前还需要独立标定、动力学辨识和安全验证。
