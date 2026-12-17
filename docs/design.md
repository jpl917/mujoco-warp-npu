# 实现与兼容范围

## 与上游的对应关系

以 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 的前向仿真流程为参考。数值基线锁定为 PyPI 的 mujoco-warp 3.5.0.2 和 MuJoCo 3.5.0。另核对过上游提交 `636d2f5e06e6b7e7a9dd4ed13f535ba52ef76d72` 的接口和积分实现。该提交属于更新的开发版本，未作为数值验收基线。

| 原有模块或概念 | 本仓模块 | 移植决策 |
|---|---|---|
| io、types | model、io | CPU 解析 MJCF，编译静态拓扑。常量与状态分离，在指定设备分配连续的批量状态 |
| smooth、math | dynamics、math3d | 世界坐标递推刚体位姿、速度偏置和雅可比，在主惯量坐标系计算陀螺项 |
| passive、forward、smooth | forces、transmission、activation、spatial_tendon | 共享长度和雅可比，支持肌肉、几何绕行和激活状态，投影世界系外载荷 |
| collision_driver、collision_primitive、collision_convex | collision 系列模块 | 编译阶段确定候选对，按世界并行求解距离、接触点和法线 |
| constraint、solver | contact、cone、equality、cg、linear | 稠密原始问题，支持 Newton 和预条件非线性共轭梯度 |
| forward、inverse、derivative | forward、dynamics、forces | 四种积分器、连续时间逆动力学及速度导数 |
| support、sensor | support、state、sensor、sensor_frames、contact_sensor | 快照、雅可比、力、传感器通道和接触归约 |
| CUDA Graph | graph.StepGraph | 捕获一帧 NPUGraph，恢复初值，再对原地缓冲区回放 |
| ray、render | ray、raycast、camera、render | 批量求交、距离、法线、成像和几何编号 |

这是算法级移植。没有为 Warp 语言增加 CANN 编译器，也没有接管原版 `mujoco_warp` 的导入路径。上游 Warp 只在差分工具中参与计算。CPU 和 NPU 共用本仓张量实现。CPU 可用双精度辅助定位问题，NPU 模式只接受 FP32。

## 每一步的数据流

1. 从 `qpos[B,nq]` 和 `qvel[B,nv]` 构造刚体位姿、质心运动、质量矩阵 M 和偏置力。使用标量在前的四元数。自由关节的线速度使用世界坐标，角速度使用刚体局部坐标。
2. 姿态确定后，计算安装点、空间肌腱路径及传动矩阵。肌腱惯量加入编译模型允许的质量矩阵条目。对站点链用距离的二阶导数计算偏置力。读取控制、激活状态及外载荷，求无约束加速度。
3. 构造等式约束、限位、干摩擦和接触。金字塔摩擦锥按边处理，椭圆锥在缩放坐标中区分分离、滑动和粘着。关节和肌腱干摩擦使用对称 Huber 代价。等式约束用逐环境的 `eq_active` 掩码控制。
4. Newton 对分段代价求解析梯度和 Hessian。CG 用质量矩阵预条件，采用 Polak–Ribière+ 更新并在非下降方向时重启。两条路径均沿预设步长批量求方向导数。默认执行 8 次迭代，可用 `put_model(..., iterations=...)` 调整。未读取 XML 迭代容差或稀疏选项。`qacc_warmstart` 可保存和恢复，目前不作为求解初值。
5. Euler 使用半隐式速度更新和可选隐式关节阻尼。RK4 在位姿流形上取四个阶段。implicitfast 考虑被动和驱动力的速度导数，implicit 额外计算偏置力的速度导数。隐式系统使用无主元稠密 LU，四元数通过指数映射更新。

## 状态、接触与时序

- `forward(m,d)` 填充当前状态的派生量。`inverse(m,d)` 以给定的连续加速度求 `qfrc_inverse`，不推进时间。调用 `step1` 时会做完整的前向计算，传感器可读。修改控制后 `step2` 会重新算力并推进，分步 RK4 按 Euler 处理。
- `step` 更新状态和时间。传感器和能量对应步首。RK4 的末次中间计算可能改变派生动力学量，其他积分方式的派生量对应积分前。需要最新状态的观测或相机时再次调用 `forward`。
- `qM[B,nv,nv]`、`ten_J[B,ntendon,nv]`、`actuator_moment[B,nu,nv]` 为稠密张量。读回 `get_data_into` 时只拷贝布局兼容的状态和观测字段，跳过这些矩阵、求解工作区、接触列表及逐世界材质覆盖。主机回读会同步设备。
- `contacts(m,d)` 执行前向更新，返回每个候选对的 `ContactBatch`。距离为几何有符号距离，负值表示穿透。仅使用 `active` 为真的槽位。法线和第一切向、作用在第二个刚体接触点的力与力矩均用世界坐标。求刚体原点力矩还需加入力臂叉乘。
- `StepGraph` 捕获前会预热、备份并在捕获后恢复状态。批量大小、模型、设备或缓冲区位置更改后必须重新捕获。图回放用例覆盖了机械臂、盒体摩擦和控制输入变更，新场景需单独验证捕获与回放。

## 成本与边界

- 模型和关节树在一个批次中固定。对不同控制输入、初始状态和动态接触材质可以并行计算。显式 pair 使用自己的静态摩擦值。全局惯量和质量由模型编译确定。
- 设 B 为环境数，V 为自由度数，R 为静态约束行数。稠密质量矩阵占用量正比于 B·V²，约束雅可比占用量正比于 B·R·V。部分小矩阵与椭圆锥计算会产生 B·R·V² 规模的临时张量。候选对构造最多检查所有几何体的两两组合。大型场景先用小批量试跑。
- 全批次执行静态分支，未实现动态压缩、碰撞 BVH、稀疏分岛或自动收敛终止。非正主元会让相关世界产生 NaN，`data.invalid()` 可检测状态或加速度中的非有限值。有限值本身不能证明求解收敛。
- 图回放依赖固定设备地址。单进程内串行捕获，使用同一流更新输入并回放，禁止调整缓冲区大小或替换存储。仿真默认不建立自动微分图。
- 局部接触切换、近奇异质量矩阵、很小的摩擦系数和高速穿透都可能放大 FP32 误差。应通过步长扫描、增大求解迭代数和任务级回归检验新模型。
