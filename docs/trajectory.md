# 批量轨迹与位姿运算

## 给定控制序列推进仿真

下面的 `m` 是 `put_model` 创建的模型，`d` 是 `make_data` 创建的批量状态。控制张量与模型使用相同设备和精度，时间维在最前。

```python
from mjwarp_ascend import forward
from mjwarp_ascend.trajectory import rollout

controls = d.ctrl.new_zeros((128, d.nworld, m.nu))
history = rollout(m, d, controls)
last_position = history.qpos[-1]
forward(m, d)
last_observation = d.sensordata.clone()
```

`rollout` 每步将一行控制量写入 `d.ctrl`，随后调用 `step`。执行结束后 `d` 保留最终状态，包含各世界的时间、最后一次控制量和更新后的驱动器激活状态 `d.act`。连续调用会从该状态继续推进。若要从相同初始条件重放，请先保存并恢复[积分状态](state.md)。

返回的 `Rollout` 是具名元组。设 `T` 为步数、`B` 为世界数、`t₀` 为各世界起始时间、`h` 为仿真步长。索引 `k` 从零开始。

| 张量 | 形状 | 第 k 行所对应的时刻 |
|---|---|---|
| 输入 `controls` | `[T, B, nu]` | 在 `t₀ + k h` 写入 |
| `history.qpos` | `[T, B, nq]` | 第 k 次积分后，`t₀ + (k + 1) h` |
| `history.qvel` | `[T, B, nv]` | 第 k 次积分后，`t₀ + (k + 1) h` |
| `history.sensordata` | `[T, B, nsensordata]` | 本次 `step` 的观测，积分前 `t₀ + k h` |

返回值不额外记录初始位置、初始速度或激活历史。控制生效时刻遵循各驱动器动态和 `actearly` 配置。若需要末状态传感器值，请像示例那样再执行一次 `forward`。没有驱动器或传感器时，相应张量末维为 0。零步序列返回空轨迹并保留原状态。

三个输出是一次预分配的设备存储上的独立连续视图，不与仿真状态共享内存。输出空间约为 `T × B × (nq + nv + nsensordata) × 元素字节数`，仿真计算另需工作空间。仅保留单个切片会引用整块存储。如需长期保存少量帧，可复制该切片。长轨迹可拆分多次调用。各世界并行，时间步按顺序执行。该接口不记录反向传播图。

## 广义位置积分和差分

```python
from mjwarp_ascend.trajectory import integrate_pos, differentiate_pos

dt = m.timestep
next_q = integrate_pos(m, d.qpos, d.qvel, dt)
velocity = differentiate_pos(m, d.qpos, next_q, dt)
```

两项运算均返回新张量，位置形状为 `[B, nq]`，速度形状为 `[B, nv]`。积分按给定常速度进行，不执行力学求解。时间间隔为有限实数，允许负值，差分时不得为零。

- 标量关节直接积分和差分，不对铰链角度取模。
- 自由关节前三项沿世界坐标轴平移。自由关节的转动部分和球关节使用单位四元数，顺序为 w、x、y、z，角速度在局部坐标系中表示。
- 四元数差分沿最短旋转求角速度。相邻帧转角超过 π 时无法仅从两帧恢复原有圈数。恰好半周时，以相对四元数的轴为准。使用者应传入有效单位四元数。

`tests/test_trajectory.py` 对照 MuJoCo 的 `mj_integratePos`、`mj_differentiatePos` 和逐步 `mj_step`，检查反号四元数、驱动器激活状态、传感器时序和输入校验。
