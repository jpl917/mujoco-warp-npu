# 批量相机观测

`Camera` 将 MuJoCo Warp 的 `render.py`、`render_util.py` 和 `ray.py` 中的针孔投影、图元求交和最近命中选择移植到 PyTorch 设备张量上。用于为并行仿真生成几何观测。它直接读取当前刚体位姿，无需创建 OpenGL 窗口。

## 示例

下面从上方观察一个自由下落的红球。把 `device` 设为 `"cpu"` 可在开发环境验证。

```python
import mujoco
import mjwarp_ascend as mjw
from mjwarp_ascend.render import Camera

device = "npu:0"
scene = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <camera name="top" pos="0 0 3" fovy="50"/>
    <geom type="plane" size="0 0 .1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size=".2" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
""")
model = mjw.put_model(scene, device=device)
data = mjw.make_data(model, nworld=8)
camera = Camera(scene, "top", width=160, height=120, device=device)
mjw.step(model, data, nstep=10)
mjw.forward(model, data)
frame = camera.render(data)
print(frame.rgb.shape, frame.depth.device)
```

相机与仿真必须使用相同的模型、设备和精度。创建相机时会缓存投影参数、颜色和局部几何。修改这些静态配置后需重新创建相机。初始化、重置、手动写入 `qpos` 或执行 `step` 后，要观察最新姿态，请先调用 `forward` 刷新 `xpos` 和 `xmat`。多台相机可以共享同一次刷新。

## 输出

图像以左上角为原点，列向右、行向下。相机局部视线沿 −Z 轴，采样点为每个像素的中心。返回的张量均位于仿真设备上。

| 字段 | 形状 | 含义 | 未命中 |
|---|---|---|---|
| `rgb` | (B, H, W, 3) | RGB 顺序，uint8 | 黑色 |
| `depth` | (B, H, W) | 沿相机光轴的深度，单位与模型一致 | 0 |
| `geom_id` | (B, H, W) | 原始模型的几何体编号，int32 | −1 |

## 范围与开销

- 支持由 `fovy` 定义的透视相机，模式为 `fixed`。相机可以安装在运动刚体上。其他相机模式、正交投影和自定义传感器内参会报错。
- 支持单面平面、球、长方体和胶囊体。平面按局部 X、Y 半尺寸裁剪，零表示该方向无限延伸。使用模型近裁面，未施加远裁面。完全透明的几何体被跳过，其余按不透明处理。
- 颜色采用几何体或材质的基础色、固定相机灯和环境光。不读取场景灯光或纹理，不支持阴影、网格、3DGS 或 OptiX。深度和几何体编号更适合做训练标签。
- 每个几何体独立处理全部像素，计算量随世界数、像素数和几何体数量的乘积增长。渲染器按世界分块，每块目标为 262144 个像素，最小块为一个完整画面。输出仍需要容纳整个批次，显存不足时优先降低分辨率或并行世界数。
- `tests/test_render.py` 在移动相机和移动物体的两个世界中逐像素对照 MuJoCo 的 `mj_ray`，验证深度及几何体编号，并检查中心像素颜色和无命中值。
