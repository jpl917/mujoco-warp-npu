# Panda 抓取画质与离线重放

## 昇腾训练画面

默认保留快速路径。使用 `LightField(env, ("main", "wrist"), 128, textured=True)` 或为采集命令加上 `--textured` 来启用物体局部坐标纹理查询和桌面软阴影。它依赖随包分发的 `tasks/ycb_maps.npz`，物体轮廓和遮挡仍由 SpatialRT 的减面网格决定。纹理来自原始 UV 贴图，烘焙为每个物体六张 256×256 方向图。凹面、边缘及远处小字可能有采样误差。启用后会增加逐像素运算与显存使用量。

新腕部机位在手掌局部坐标 (0.105, 0, 0.032) m，向前看向 (0, 0, 0.148) m。抓取点按夹爪掌部与物体顶部的净空调整。旧数据的腕部标定不适用于新图像。仍需在真实机器人上标定。

```bash
bash scripts/run-212.sh 7 env TASK_QUEUE_ENABLE=0 python tools/record_panda.py artifacts/texture-demo --worlds 6 --stride 4 --size 128 --views main wrist --textured
```

新录制文件包含每个图像时刻的完整 `qpos[F,30]` 和采集间隔 `image_dt_s`，可独立于实时图像重放。每行包括七关节、两指、三个物体各自的 xyz 和 wxyz。0.6.0 早期记录缺少物体四元数，需要重新采集。

## 双相机离线重放

使用完整 OBJ、原始 YCB UV 和 Cycles，按同一物理状态生成两路同步 RGB 和光轴深度。此流程适合检查接触细节和生成示范，不在 NPU 训练循环内执行。展示时绕汤罐轴线调整扫描件贴标朝向 221°，保持物理坐标与碰撞代理不变。主相机使用工作区近景，腕部使用相同安装位姿和独立的 85° 水平视场。每个视角都有单独内外参。

1. 按 `third_party/panda_assets/SOURCES.md` 准备原始资产与 Python 环境。212 已保留 `artifacts/0.6.0/panda-sources.tar.gz`。将其解压目录设为 SOURCES。
2. 使用 Blender 3.5。默认使用 CPU，支持的 GPU 可选 `--device OPTIX` 或 `--device CUDA`。视频编码需要 ffmpeg、Pillow、NumPy、支持 EXR 的 OpenCV，以及中文字体。将字体路径设为 FONT。
3. 使用新的输出目录。仅在完全相同的轨迹、相机和渲染设置下使用 `--resume`。输出目录和素材都应在 Git 工作树的忽略目录下。

```bash
python tools/panda_replay/prepare.py "$SOURCES" artifacts/mesh-cache
# 仅在更新训练纹理资源时需要重新烘焙
python tools/panda_replay/bake.py artifacts/mesh-cache
blender -b --factory-startup --python-exit-code 1 --python tools/panda_replay/render.py -- artifacts/mesh-cache artifacts/texture-demo/episode-0005.npz artifacts/frames --width 896 --samples 18
OPENCV_IO_ENABLE_OPENEXR=1 python tools/panda_replay/encode.py artifacts/frames artifacts/export --font "$FONT"
```

本次重放还可使用 `artifacts/0.6.0/panda-rgbd/panda-clearance.npz`，其 `dt_s` 为位姿采样间隔 0.04 s。视频先以原速播放，再以半速回放一次。色标仅用于视频，亮色近、暗色远。压缩包中每个视角每帧对应彩色 PNG、16 位深度 PNG 和标定 NPZ。深度值乘 0.0001 得到米。内参 K 使用整数像素中心。相机到世界矩阵前三列为右、上、后，位置以米表示。
