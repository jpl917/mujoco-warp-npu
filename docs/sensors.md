# 批量传感器

在 MJCF 的 `<sensor>` 中按顺序声明观测项。模型编译时解析对象、参考系和通道布局。每个世界的输出位于设备张量 `d.sensordata`，形状为 `[nworld, nsensordata]`。使用宿主模型的 `sensor_adr` 和 `sensor_dim` 取出对应列，勿把传感器编号直接当作列号。

```python
import mujoco
import mjwarp_ascend as mjw

host = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <body pos="0 0 2">
      <freejoint/>
      <geom type="sphere" size=".1"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <gyro site="imu"/>
    <accelerometer name="acc" site="imu"/>
  </sensor>
</mujoco>
""")
m = mjw.put_model(host, device="npu:0")
d = mjw.make_data(m, nworld=16)
mjw.forward(m, d)
i = host.sensor("acc").id
start = int(host.sensor_adr[i])
specific_force = d.sensordata[:, start : start + int(host.sensor_dim[i])]
```

上例中的传感器随刚体自由落体，因此比力接近零。静止在地面且朝向与世界一致的加速度计，在默认重力下应读到约 `[0, 0, 9.81]`。视图共享 `d.sensordata` 的存储，若要保留历史帧需调用 `.clone()`。重置、手动改写状态或完成积分后，调用 `forward` 刷新当前位置上的读数。

## 支持范围

| 分类 | MJCF 元素 | 说明 |
|---|---|---|
| 关节 | `jointpos`、`jointvel`、`jointactuatorfrc`、`jointlimitpos`、`jointlimitvel` | 标量转动和移动关节。限位通道仅在越过有效限位时有读数 |
| 球关节 | `ballquat`、`ballangvel` | 四元数采用 w、x、y、z 顺序 |
| 驱动与肌腱 | `actuatorpos`、`actuatorvel`、`actuatorfrc`、`tendonpos`、`tendonvel` | 采用驱动模块支持的传动方式 |
| IMU | `gyro`、`accelerometer`、`velocimeter`、`magnetometer` | 按 site 局部坐标系表示，包含偏心安装产生的速度和加速度 |
| 力与力矩 | `force`、`torque` | 按子树牛顿–欧拉平衡计算父级反力，扣除施加在质心的外力和外力矩，以及跨子树边界的接触载荷。要求 site 位于非世界刚体，不含等式约束 |
| 接触 | `touch`、`contact` | `touch` 汇总有效感测区域的法向力。`contact` 按指定的对象或区域筛选接触，并分槽输出或求合力 |
| 坐标系 | `framepos`、`framequat`、`framexaxis`、`frameyaxis`、`framezaxis`、`framelinvel`、`frameangvel`、`framelinacc`、`frameangacc` | `body` 使用惯性系，`xbody` 使用刚体原点。支持 geom、site 和固定模式相机。相对速度包含旋转参考系修正 |
| 子树 | `subtreecom`、`subtreelinvel`、`subtreeangmom` | 按质量归约，角动量相对于子树质心 |
| 几何 | `distance`、`normal`、`fromto`、`insidesite` | 复用碰撞模块支持的图元对，排除盒体对盒体。距离搜索上限由 `cutoff` 指定，建议显式设置正值。多个最近点等距时，选取顺序可能与 MuJoCo 不同 |
| 测距与投影 | `rangefinder`、`camprojection` | 沿 site 的 +Z 轴测距，跳过同一刚体上的图元，无命中返回 −1。支持[渲染模块](rendering.md)中的射线图元。相机投影输出像素坐标 |
| 时间和能量 | `clock`、`e_potential`、`e_kinetic` | 世界时间、势能、动能 |

实数读数使用双侧截止，正值读数仅应用上限。四元数、单位轴和 `fromto` 不做逐分量截断。支持同步观测，不注入随机噪声。未实现延迟、历史采样、`tactile` 阵列、用户自定义传感器和限位力读数。未支持的类型在模型编译时会被拒绝。

## 接触传感器

以下示例假设模型定义了名为 `floor` 的几何体和名为 `foot` 的刚体。

```xml
<sensor>
  <contact name="deepest" geom1="floor" subtree2="foot"
           reduce="mindist" num="2" data="found force dist pos normal"/>
  <contact name="resultant" geom1="floor" subtree2="foot"
           reduce="netforce" data="found force torque pos"/>
</sensor>
```

每次仿真复用求解器的有效接触点、力和力矩。可以指定 `geom1/2`、`body1/2`、`subtree1/2` 或以 `site` 限定感测空间。支持球、椭球、长方体、圆柱体和胶囊体区域。

- `data` 的字段遵循 MuJoCo 的固定顺序。依次为 `found`、`force`、`torque`、`dist`、`pos`、`normal`、`tangent`。只输出所选字段，宽度依次为 1、3、3、1、3、3、3。每个有效槽位的 `found` 为匹配总数，可能大于 `num`。
- 默认按求解器顺序取前 `num` 个接触。指定 `mindist` 时按有符号距离升序选取，`maxforce` 时按力的模长降序选取。空槽填零。多个接触的排序值相同时使用当前求解器的槽顺序，与 CPU 碰撞枚举顺序可能不同。
- 逐点输出时，位置、法向和第一切向采用世界坐标，力和力矩采用接触坐标。交换两个对象会改变法向、第一切向和力矩表示的方向。
- `netforce` 在世界坐标中合并所有匹配接触，位置为按力模长加权的接触中心，力矩相对该中心计算。结果写入第一槽，距离为零，法向和切向固定为世界 +X 和 +Y，无匹配时仍保留此坐标基。请使用 `found` 判断是否匹配。

`tests/test_sensors.py` 以独立的 MuJoCo `mj_forward` 为参考，在多个世界上逐传感器比对数值。
