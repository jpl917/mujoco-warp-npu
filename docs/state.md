# 状态快照、雅可比矩阵与外力

`state.py` 按 MuJoCo 的 `mjtState` 位顺序拼接状态，行对应世界。每行的长度由 `state_size(m, sig)` 给出。签名可以使用 `mujoco.mjtState`、`mjwarp_ascend.state.State` 或它们按位或生成的整数。

## 保存与恢复

下面假定 `m` 是 `put_model` 的返回值，`d` 是对应的批量数据。

```python
import torch
from mjwarp_ascend import forward, step
from mjwarp_ascend.state import State, get_state, set_state, state_size

sig = State.INTEGRATION
saved = d.qpos.new_empty((d.nworld, state_size(m, sig)))
get_state(m, d, saved, sig)
step(m, d, nstep=5)

# 仅恢复偶数编号的世界，其他世界继续使用推进后的状态。
active = torch.arange(d.nworld, device=m.device) % 2 == 0
set_state(m, d, saved, sig, active=active)
forward(m, d)
```

- `get_state(m, d)` 默认新分配完整积分状态并返回。传入已有输出张量时，函数原地更新并返回同一个张量。
- `active` 是与模型在同一设备上的一维布尔张量。保存时，未选中行保留目标缓冲区原值。自动分配的缓冲区未选中行初值为零。恢复时，未选中世界和签名未包含的字段保持原值。
- 张量的第二维必须等于指定签名对应的宽度。数据类型和设备均应与模型一致。状态不会在设备间隐式迁移。每次恢复后调用 `forward` 重算位姿、力和传感器。
- 快照使用相同的模型拓扑和字段顺序。跨程序保存时，请同时记录模型版本、签名和精度。FP32 和 FP64 的可表示精度不同，和 CPU 的对照采用数值容差。
- 快照不包含模型参数、每个世界的摩擦修改、外部控制器、随机数生成器、传感器读数或渲染结果。若要重现实验，应另行保存这些输入。自定义插件及延迟历史缓冲区不在支持范围内。

| 签名 | 主要字段 |
|---|---|
| `State.PHYSICS` | `qpos`、`qvel`、`act` |
| `State.FULLPHYSICS` | 物理状态及时间 |
| `State.USER` | `ctrl`、`qfrc_applied`、`xfrc_applied`、`eq_active`、`mocap_pos`、`mocap_quat`、`userdata` |
| `State.INTEGRATION` | 完整物理状态、用户输入及 `qacc_warmstart` |
| `State.QPOS \| State.QVEL` | 只打包位置与速度 |

等式约束开关在快照中占用浮点列，保存为 0 或 1。恢复时按布尔值转换。运动捕捉坐标依次为 x、y、z，四元数依次为 w、x、y、z。字段次序与 `mj_getState`、`mj_setState` 对齐。

## 空间量与广义坐标

`support.py` 中的计算基于当前 `qpos`、`qvel`、`mocap_pos` 和 `mocap_quat`。函数通过调用方提供的缓冲区返回结果。下例中模型至少包含一个非世界刚体。

```python
from mjwarp_ascend.support import apply_ft, jac, mul_m, xfrc_accumulate

forward(m, d)
point = d.xpos[:, 1]  # 世界坐标
jp = d.qpos.new_empty((d.nworld, 3, m.nv))
jr = torch.empty_like(jp)
jac(m, d, jp, jr, point, body=1)

total = d.qfrc_applied.clone()
xfrc_accumulate(m, d, total)
external = torch.empty_like(total)
apply_ft(m, d, d.xfrc_applied, external, flg_add=False)
momentum = torch.empty_like(d.qvel)
mul_m(m, d, momentum, d.qvel)
```

- `jac` 可传入一个共用的刚体编号，或设备上的 `int32`、`int64` 向量，每个世界一个有效编号。输入点形状为 `[B, 3]`，平移和旋转雅可比矩阵形状均为 `[B, 3, nv]`。未使用的输出可以传 `None`。
- `apply_ft` 接收 `[B, nbody, 6]` 的外力数组。前三项是作用在刚体质心的力，后三项是力矩，方向均在世界坐标系中表示。`flg_add=True` 时累加到现有广义力，否则覆盖。仅需累加 `d.xfrc_applied` 时使用 `xfrc_accumulate`。
- `mul_m` 计算每个世界的质量矩阵与向量的乘积。可传入 `M` 指定形状为 `[B, nv, nv]` 的稠密矩阵，否则依据当前状态计算。布尔向量 `skip` 中为真的行保留输出原值，与快照接口 `active` 的含义相反。

`tests/test_state.py` 使用 MuJoCo 的状态、雅可比矩阵、质量矩阵和外力接口作为数值参考，并验证掩码和非法布局。
