# 视觉训练与评估

在 212 宿主机仓库根目录运行示例。卡号用作示例，先查看 `npu-smi info`。单卡实验使用物理卡 3，容器内按 `npu:0` 寻址。新权重请写到自己的目录，指定同一路径会原子替换上一次保存的文件。

## 使用已有策略

```bash
cd /mnt/sfs_turbo/j00610714/mujoco-warp-npu
bash scripts/run-212.sh 3 python tools/evaluate_visual.py artifacts/0.3.0/servo.pt --backend triton --graph --ablate
bash scripts/run-212.sh 3 python tools/evaluate_visual.py artifacts/0.3.0/navigation.pt --backend triton --graph --ablate
bash scripts/run-212.sh 3 python tools/evaluate_visual.py artifacts/0.3.0/grasp.pt --backend triton --graph --worlds 128 --seeds 913 --ablate
bash scripts/run-212.sh 3 python tools/visual_grasp.py --graph
```

前三项读取 212 上训练的权重。评估使用确定性动作，只统计各世界的第一个回合，提前结束的世界不会重复计分。`--ablate` 以相同种子将 RGB 和深度一起置零，本体感知保留。最后一项使用双视图标定、颜色筛选和球面拟合，不读取策略权重。该控制器仅适用于已知橙色、半径 4 厘米、初始静止且可见的球体。

## 复现训练

以下命令分别训练桌面伺服、导航和抓取。建议使用 `--metrics artifacts/demo/run.jsonl` 单独写入 JSONL 指标，避免编译进度符号混入标准输出。仅 rank 0 写入，已存在的文件不会被覆盖，续训需用新文件名。每次更新的吞吐量包含采样与优化，排除日志落盘、评估和保存。启用环境随机化时，每个回合更新目标或物体位置、视角平移、颜色、亮度和摩擦。传入 `--no-randomize` 仅关闭外观、视角与摩擦扰动，任务位置仍随机。

```bash
bash scripts/train-212.sh 3 --task servo --size 32 --worlds 256 --backend triton --graph --horizon 16 --epochs 3 --minibatch 512 --updates 160 --episode-steps 64 --eval-steps 64 --save-every 40 --checkpoint artifacts/demo/servo.pt
bash scripts/train-212.sh 3 --task navigation --size 32 --worlds 256 --backend triton --graph --substeps 5 --iterations 4 --horizon 16 --epochs 3 --minibatch 512 --updates 144 --episode-steps 104 --eval-steps 104 --save-every 48 --checkpoint artifacts/demo/navigation.pt
bash scripts/train-212.sh 3 --task grasp --size 32 --worlds 128 --backend triton --graph --substeps 5 --horizon 8 --minibatch 512 --episode-steps 155 --updates 0 --clone-epochs 14 --dagger-rounds 2 --eval-steps 155 --checkpoint artifacts/demo/grasp.pt
```

`--resume PATH` 恢复模型、优化器和更新编号，要求 PPO 配置、任务、图像尺寸与相机顺序相同。恢复时重新开始回合，未保存仿真中间状态和随机数序列。`--updates` 指新增更新次数。`--init-actor PATH` 只迁移策略，使用新的价值网络和优化器，可用 `--initial-std` 设置探索强度。只加载可信的本项目权重。

## 任务定义

| 任务 | 观测和动作 | 判定标准 |
|---|---|---|
| servo | 俯视相机与二维工具的位置、速度。输出两轴速度 | 末端与目标的平面距离小于 0.055 米。超出工作区失败 |
| navigation | 机载前视图与机体坐标系速度。动作决定前进速度与转速 | 距离目标小于 0.25 米。撞墙或碰障碍扣分，到达率不等于无碰撞到达率 |
| grasp | 主相机，可增配 side 或 wrist。策略读取五轴位置、速度和控制计时，控制三轴增量与夹爪开合 | 球心高度超过 0.135 米，靠近闭合夹爪，球速小于 0.35 米每秒并持续四次控制。掉落或离开区域失败 |

三者均提供上一动作和图像有效标记。抓取为笛卡尔夹爪，夹爪与球、球与桌面有动力学接触，桥架和指垫的桌面碰撞由场景过滤。目标位置、完整仿真状态和持稳计数可用于奖励、示范或 Critic。执行策略只收 RGB-D 与本体传感器。球面拟合控制器另需相机标定信息。

## 批处理与内存

- `--substeps` 定义一次动作保持的物理步数。`--camera-stride` 定义两次成像之间的控制步数。默认每次控制都采集。降低相机频率时重复最近图像，若某世界刚重置，下一次采集前输出黑帧和无效标记，避免跨回合泄漏。状态仍在每个控制步更新。
- `--worlds`、`--minibatch` 和缓存按每个进程配置。每卡样本数为 worlds × horizon，必须能被 minibatch 整除。PPO 预分配时间优先的缓存，图像占用约 5 × worlds × horizon × views × size² 字节，RGB 为 uint8，深度为 FP16。1024 世界、16 步、两台 64² 相机的图像缓存约 640 MiB。模型激活、优化器、图和物理工作区另计。
- GAE 对真正终止的状态不自举。时间截断使用重置前的状态估值，两个边界均截断跨回合的优势递推。动作使用高斯采样加 tanh，在变换前计算新旧分布比。熵项对应未经压缩的高斯分布。每个小批量检查非有限梯度并裁剪。
- 示范阶段会额外存储完整回合。DAgger 在学生访问的状态上请求脚本控制器给出标签，合并各轮样本再训练。只在单卡新任务中启用。建议从小批量开始，检查 `invalid`、评估到达率和内存余量。

## 单机多卡

```bash
bash scripts/train-212.sh 5,7 --task servo --size 32 --worlds 16 --horizon 4 --minibatch 32 --updates 2 --backend triton --graph
```

启动脚本按卡启动独立进程，使用 torchrun、HCCL 与 DistributedDataParallel，同步梯度。进程按 rank 派生随机种子，只有 rank 0 写检查点。在共享服务器按本次作业设置 HCCL 动态端口，避免修改系统配置。参见[昇腾通信端口说明](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md)。双卡检查只验证训练链路，扩展效率需另测。
