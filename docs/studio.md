# Studio 相机与训练

在 212 的 `/mnt/sfs_turbo/j00610714/mujoco-warp-npu` 目录执行下列命令。示例中的卡号按空闲情况调整。现有策略默认保留训练时的图像分布。用 `EnvConfig(studio=True)` 或训练参数 `--studio` 启用精细模式，评估时可以用 `--studio` 或 `--no-studio` 强制覆盖。

## 查看与测速

```bash
bash scripts/run-212.sh 3 python tools/studio.py --size 448 --samples 2 --output dist/comparison.png
bash scripts/run-212.sh 3 python tools/studio.py --graph --steps 8
bash scripts/run-212.sh 3 python tools/studio.py --graph --tasks grasp servo --worlds 128 --steps 5
```

预览按列依次是抓取、导航、伺服。前两行显示默认模式，后两行显示 Studio，每组依次为主相机和侧相机。两次渲染共用初始种子，关闭外观、相机和摩擦扰动。预览依赖 Pillow，`--samples 2` 在每个轴上取两次样本。训练按请求的原始分辨率运行，保持深度和标签的离散边界。只做推理与训练时不需要 Pillow 或 SciPy。材质随 wheel 分发，开发者可安装 `.[studio-tools]` 并执行 `python tools/bake_studio.py` 从固定种子的程序化设计生成纹理。生成器会覆盖包内纹理，不同字体或依赖版本可能导致差异。

Studio 使用相同物理状态和相机内外参。Triton Ascend 负责求交，torch_npu 完成纹理查询、圆角法线、窗光、高光、接触遮蔽和投影近似。纹理根据输出分辨率预滤波。超过每批 2,097,152 像素的图模式按世界分块回放，尾块只回写有效行。单世界超过上限时仍保留完整视图。图输出可能复用存储，跨步保存请复制。深度单位为米，沿光轴测量。

- 抓取场景为原来的笛卡尔夹爪添加随动连接件和外壳。装饰件可遮挡 RGB 和深度，分割标签映射到所属夹爪部件。腕部视角可能看见更多自身部件。
- 导航从室内相机补齐上部墙面和天花板。墙面继承下方墙体标签，天花板有深度但无物理几何体，标签为 -1。顶视图保留开放式屋顶。墙上门窗、箱体把手和工作台刻线均为材质图案，不能作为可操作物体或测量标定板。
- 伺服使用同一几何体，改变表面外观。三套任务的接触、动力学和奖励定义不变。只支持包内固定布局与轴对齐的盒体。软阴影是接收平面上的解析近似，未实现材质间多次反射、真实镜头噪声或任意场景全局光照。

## 训练与迁移

```bash
bash scripts/train-212.sh 3 --studio --task servo --backend triton --graph --worlds 128 --size 32 --horizon 16 --minibatch 512 --updates 10 --checkpoint artifacts/demo/servo-studio.pt
bash scripts/run-212.sh 3 python tools/adapt_studio.py artifacts/0.3.0/navigation.pt artifacts/demo/navigation-studio.pt --epochs 12
bash scripts/train-212.sh 3 --studio --task grasp --size 32 --worlds 128 --backend triton --graph --substeps 5 --horizon 8 --minibatch 512 --episode-steps 155 --updates 0 --clone-epochs 16 --dagger-rounds 2 --eval-steps 155 --checkpoint artifacts/demo/grasp-studio.pt
bash scripts/run-212.sh 3 python tools/evaluate_visual.py artifacts/0.4.0/grasp.pt --worlds 128 --graph --backend triton --seeds 913
```

`tools/adapt_studio.py` 在单卡使用旧版伺服或导航策略生成目标动作。两种相机共享一个仿真状态与外观扰动，第一轮由教师执行，后续轮次由学生执行并重新标注。要求每个控制步都拍摄，使用新的输出文件名。学生的价值网络和 PPO 优化器从头初始化。抓取从脚本示范开始训练。三套权重均为仿真实验，部署前需要在额外的种子、不同布局和真实传感器上验证。

## 212 实测

2026-12-17，Ascend 910B3，共享服务器。Triton 加图回放，双视图 64×64，预热 3 批后计时 3 轮。导航每轮 8 批，抓取和伺服各 5 批。表中为每批中位耗时，只含位姿和相机计算。

| 场景 | 世界数 | 默认 ms | Studio ms | Studio 视图/秒 |
|---|---:|---:|---:|---:|
| 抓取 | 128 | 1.49 | 19.11 | 13,398 |
| 伺服 | 128 | 1.09 | 13.45 | 19,033 |
| 导航 | 128 | 1.97 | 22.67 | 11,293 |
| 导航 | 512 | 5.94 | 67.92 | 15,077 |
| 导航 | 1024 | 11.11 | 143.73 | 14,249 |

并发负载会影响实际性能。导航另一次 1024 世界的共享卡测试中位数为 314.69 ms，见 `docs/results/0.4.0/shared.json`。吞吐敏感时可调整 `--camera-stride`，注意降低采样频率会改变策略观测。

在相同随机种子 913、128 个世界、单相机 32×32、确定性动作下，每个世界只统计第一回合。旧权重来自 0.3.0，抓取采用 grasp-ppo.pt。两列均输入 Studio 图像。结果为单次仿真评估，不能代表陌生场景或真机能力。

| 任务 | 直接套用旧权重 | 适配后的权重 |
|---|---:|---:|
| 伺服 | 9/128 | 124/128 |
| 导航到达 | 0/128 | 127/128 |
| 抓取持稳 | 0/128 | 34/128 |

导航允许碰撞扣分。抓取为固定半径球体。训练日志和权重在服务器 `artifacts/0.4.0/` 下，未包含在安装包中。所有生成的权重为模仿学习阶段的结果，PPO 更新计数为 0。旧权重直接尝试 PPO 迁移时，默认学习率引起了很高的 KL 偏移。将学习率调低到 0.000003 并将初始标准差调为 0.18 后，6 次试验更新的近似 KL 均低于 0.008。该短测仅用于验证链路，未计入表格。
