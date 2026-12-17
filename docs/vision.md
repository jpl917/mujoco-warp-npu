# 并行视觉

`Imager.capture` 使用世界与相机两个批量维度，保留旧版 `Camera.render` 接口。分辨率和视图在编译相机时确定。RGB 是 [B,V,3,H,W] 的 uint8，深度和几何体 ID 为 [B,V,H,W]。深度沿相机光轴，未命中为零，背景几何体编号为 −1。

```python
import mjwarp_ascend as sim
from mjwarp_ascend.environments import EnvConfig, VisualEnv

env = VisualEnv(EnvConfig(task="grasp", worlds=64, views=("main", "wrist"), backend="triton"))
sim.refresh_poses(env.model, env.data)
frame = env.camera.capture(env.data, env.style)
rgbd = frame.rgbd(far=5.0)
body_ids = frame.labels(env.camera.instances)
points = env.camera.points(frame)
normals = env.camera.normals(frame)
```

`refresh_poses` 只刷新刚体位置与旋转，避免成像时重复执行接触和约束求解。传感器、雅可比或几何体姿态需要完整的 `forward`。按几何体编号构造设备整数表，即可用 `frame.labels(table)` 映射语义标签。点云来自标定射线和深度反投影，默认使用世界系。法线根据同一几何体的邻域差分估计，边界和无效邻域返回零。

## 后端选择

| backend | 适用范围 | 限制 |
|---|---|---|
| tensor | PyTorch 参考实现，支持[兼容相机](rendering.md)的几何与投影 | 按世界分块并逐物体求交，受像素和几何体数乘积影响 |
| triton | 910B3 训练场景，任意位姿的透视相机、球、盒、平面 | 依赖容器内 Triton Ascend，基础颜色和相机头灯，不采样纹理。其他几何显式拒绝 |
| raster | 透视三角网格、带 UV 的二维 RGB 纹理、带平铺纹理的平面 | 使用分块齐次边函数和逆深度 Z 缓冲。无屏幕分桶和 BVH，按最近像素采样，仅处理基础颜色纹理 |

融合路径提前计算每个相机与物体的相对变换，每个程序处理 512 个像素，在一次内核中筛选可见表面并写出三个缓冲区。物体数量增加仍会提高成本。首次启动会编译算子，缓存目录在 212 的 `.checks/triton-v3`。参考 [Triton Ascend 编程指南](https://github.com/Ascend/triton-ascend/blob/main/docs/en/programming_guide/index.md)。

`CameraGraph(m,d,camera,style).replay()` 捕获位姿刷新和成像，返回缓冲区在下一次回放时复用。应持有图对象，将需要保留的结果复制到自有存储。只允许原地修改输入。模型、设备、布局或批量变化时重新捕获。训练采集器已按此规则复制图像。

## 小规模高斯叠加

`GaussianLayer(camera, centers, scales, rotations, opacity, colors)` 接收与相机同设备的 FP32 张量。中心和标准差为 [N,3]，旋转为 [N,4] 的 wxyz 四元数，透明度为 [N]，颜色为 [N,3]。外观数值在 0 至 1 之间。`layer.composite(frame)` 投影三维协方差，按中心深度排序并对可见高斯做透明度合成。刚体表面遮挡更远的高斯。只修改返回的 RGB，物理、几何深度和标签不变。

该实现用于小规模静态图层，未实现 PLY 读取、球谐系数、动态重建或大场景瓦片剔除。像素与高斯数量的乘积决定计算成本。未验证照片级重建或真实机器人部署。

## 测量

在仓库根目录运行 `bash scripts/run-212.sh 3 make vision-bench`。每个后端均包含位姿刷新，预热后计时三轮，轮首尾同步设备。比较同一布局下的几何体 ID、深度和字节颜色。轮廓处可能因 FP32 的求交顺序不同而切换可见面，深度评估要同时看编号差异、全图最大误差及同编号最大误差。结果见[实机记录](validation-v3.md)。
