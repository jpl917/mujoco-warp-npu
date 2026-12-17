# 批量世界坐标射线

`RayCaster` 使用[相机渲染](rendering.md)的设备端几何求交函数。输入起点和方向分别为形状 `[B, N, 3]` 的张量，B 是世界数，N 是每个世界的射线数。每个世界和每条射线都可以使用不同的世界坐标。

示例中，`host` 为原始 MuJoCo 模型，`m` 为从它编译的设备模型，`d` 为对应的批量数据。每个世界从两个位置向下测距。

```python
from mjwarp_ascend import forward
from mjwarp_ascend.raycast import RayCaster

caster = RayCaster(host, device=m.device, dtype=m.dtype)
origins = d.qpos.new_tensor([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0]])
origins = origins.expand(d.nworld, -1, -1)
directions = d.qpos.new_tensor([0.0, 0.0, -1.0]).expand_as(origins)

forward(m, d)
hits = caster.cast(d, origins, directions)
valid = hits.geom_id >= 0
points = origins + hits.distance[..., None] * directions
```

`cast` 读取已计算的 `d.xpos` 和 `d.xmat`。初始化、重置、推进仿真或改变位置后，应先用 `forward` 刷新位姿。同一时刻多次查询只需刷新一次。输入张量的设备和精度与模型保持一致。

## 输出

返回具名元组 `RayHits`。计算交点时只使用 `valid` 为真的条目。

| 字段 | 形状 | 命中时 | 未命中时 |
|---|---|---|---|
| `distance` | `[B, N]` | 最近非负射线参数 t | −1 |
| `geom_id` | `[B, N]` | 模型几何体编号，int32 | −1 |
| `normal` | `[B, N, 3]` | 世界坐标系下的单位法向 | 零向量 |

与 MuJoCo 的 `mj_ray` 相同，交点为起点加上 t 倍方向向量。方向向量为单位向量时，t 才是模型长度单位下的实际距离。零方向返回未命中。三角网格按双面处理，法向朝向入射射线一侧。棱边、顶点和等距离重合处可能存在多个合法法向或几何体编号。

## 筛选与开销

- `geomgroup` 为六个整数或布尔值组成的掩码。默认接受所有组。设置 `geomgroup=[1, 1, 0, 0, 0, 0]` 只保留组 0 和组 1。几何体组编号被限制在 0 到 5 的范围。
- `flg_static=False` 跳过与世界焊接的几何体。默认包含静态物体。完全透明的几何体跳过。
- `bodyexclude` 取 −1 时不排除任何刚体。构造时可以指定一个刚体编号。调用 `cast` 时可覆盖该值，传入单个编号、形状为 `[N]` 的逐射线编号，或 `[B, N]` 的逐世界逐射线编号。张量应是模型设备上的 int32 或 int64 类型。只排除直接附着在指定刚体上的几何体。
- 支持单面平面、球、盒、胶囊、圆柱、椭球和三角网格。初始化时缓存静态几何信息，逐几何体处理批量射线。复杂网格按三角面分块求交，未构建空间加速树。大批次可沿射线维分块查询。

`tests/test_raycast.py` 对照原生 `mj_ray` 检查多世界、运动物体、网格、分组、静态过滤、刚体排除及非单位方向，并检查旋转盒体的世界法向。
