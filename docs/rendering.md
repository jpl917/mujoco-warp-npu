# 批量相机观测

本页描述兼容接口 `Camera.render`。训练用的通道优先图像和新后端见[并行视觉](vision.md)。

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

相机与仿真必须使用相同的模型、设备和精度。创建相机时会缓存投影参数、颜色和局部几何。修改这些静态配置后需重新创建相机。初始化、重置、手动写入 `qpos` 或执行 `step` 后，要观察最新姿态，请先调用 `forward` 刷新 `xpos` 和 `xmat`。

## 多相机批处理

模型中声明多个相机后，可向同一个 `Camera` 传入按输出顺序排列的名称列表。多个视角共享几何资源、物体变换和一次 `forward` 的结果。每次调用同时处理整组相机。以下示例假定模型已有两台名为 `top`、`wrist` 的相机。

```python
rig = Camera(scene, ["top", "wrist"], 160, 120, device=device)
images = rig.render(data)
wrist_rgb = images.rgb[:, 1]
```

传入单个字符串时使用下表形状。传入列表时，第二维为相机编号，RGB 形状为 `[B, C, H, W, 3]`，深度和几何体编号形状为 `[B, C, H, W]`。列表中即使只有一台相机，也保留相机维。每组相机使用相同输出尺寸，分辨率不同时可分组渲染。

## 输出

图像以左上角为原点，列向右、行向下。相机局部视线沿 −Z 轴，采样点为每个像素的中心。返回的张量均位于仿真设备上。

| 字段 | 形状 | 含义 | 未命中 |
|---|---|---|---|
| `rgb` | (B, H, W, 3) | RGB 顺序，uint8 | 黑色 |
| `depth` | (B, H, W) | 沿相机光轴的深度，单位与模型一致 | 0 |
| `geom_id` | (B, H, W) | 原始模型的几何体编号，int32 | −1 |

## 范围与开销

- 支持透视和正交投影。透视相机可采用角度 `fovy`，或由 `sensorsize`、焦距、主点定义的内参。内参模式下按目标宽高比居中裁剪传感器。正交相机的 `fovy` 表示视野高度，使用模型长度单位。
- 支持全部五种安装模式。`fixed` 随附着刚体一起旋转和移动。`track`、`trackcom` 保持初始朝向，分别跟随刚体原点或子树质心。`targetbody`、`targetbodycom` 分别朝向指定刚体原点或子树质心。视线完全竖直时水平轴取世界 +X。
- 支持单面平面、球、长方体、胶囊体、圆柱体、椭球体和三角网格。平面按局部 X、Y 半尺寸裁剪，零表示该方向无限延伸。使用模型近裁面，未施加远裁面。完全透明的几何体被跳过，其余按不透明处理。
- 网格沿用 MuJoCo 编译后的局部顶点和三角面，双面求交并采用面法线。按三角面分块限制临时显存，未构建 BVH。适合低面数模型，复杂网格耗时随三角面数增长。只作视觉展示的网格可设置 `contype="0" conaffinity="0"`，独立设置碰撞图元。
- 颜色采用几何体或材质的基础色、固定相机灯和环境光。不读取场景灯光或纹理，不支持阴影、地形高度场、3DGS 或 OptiX。深度和几何体编号更适合做训练标签。
- 每个几何体独立处理全部像素，计算量随世界数、相机数、像素数和几何体数量的乘积增长。渲染器按世界分块，每块目标为 262144 个像素，最小块为一个世界内的全部相机画面。输出仍需要容纳整个批次，显存不足时优先降低分辨率或并行世界数。
- `tests/test_render.py` 在移动相机和移动物体的两个世界中逐像素对照 MuJoCo 的 `mj_ray`，验证深度及几何体编号，并检查中心像素颜色和无命中值。
