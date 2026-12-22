# Panda 双相机渲染计算图

`LiveCamera` 适用于稳定形状的主相机、自由视角和腕部 RGB-D 观测。它把每次发射需要的参数放在独立的 NPU 存储中，预热后捕获位姿刷新、SpatialRT 光场、几何绘制、纹理和深度合成。复用原有 Ascend C 内核，要求本项目的 SpatialRT 0x300 原生库及其相邻依赖。升级原生库时应重新确认 ABI 和测试输出。

## 使用方式

每路默认输出 384×384。可通过构造参数 `size` 或基准命令的 `--sizes` 覆盖。SpatialRT 的几何绘制、纹理采样和颜色合成在昇腾 NPU 上运行。`capture()` 返回设备张量，只有显式调用 `.cpu()` 才会把画面传到主机。

安装包中包含 Python 模块。使用源码中的 `scripts/build-spatialrt.sh` 构建原生库。使用已安装的 wheel 时，设置 `MJW_SPATIALRT_DIR` 为构建目录的绝对路径。进程启动前设置 `TASK_QUEUE_ENABLE=0`，每进程使用一张卡。

```python
from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.live import LiveCamera

with PandaEnv(1, device="npu:0") as env:
    with LiveCamera(env, ("free", "wrist"), textured=True) as cam:
        cam.set_view((0.85, -0.56, 0.45), (0.52, -0.075, 0.13))
        for step in range(400):
            if step % 4 == 0:
                frame = cam.capture()
                # Consume here. Clone each field needed after the next capture.
            success, invalid = env.advance(env.expert())
```

相机在创建流中使用，退出上下文后释放计算图。使用 `copy_` 原地更新状态。返回的图像和标定张量均借用图内存，下次渲染会覆盖，跨帧保存需复制。可动态调用 `set_view`。更改环境数量、分辨率、模型、设备或视角列表时重建相机。边长为 16 的倍数，范围 32 到 512。超过 256 会走原生内核的通用读取路径。大批量高分辨率同时开启时注意显存占用。此模式使用标准网格，可开 YCB 纹理与桌面软阴影。高细节演示的精细网格和三次采样需另外评测。

## 212 复测

```bash
bash scripts/run-212.sh 6 env TASK_QUEUE_ENABLE=0 python tools/benchmark_live.py artifacts/0.6.1/npu-demo/sim.npz --stride 4 --sizes 128 256 512
bash scripts/run-212.sh 6 env TASK_QUEUE_ENABLE=0 MJW_SPATIALRT_TEST=1 python -m unittest discover -s tests -p test_live_camera.py -v
bash scripts/run-212.sh 6 env TASK_QUEUE_ENABLE=0 python tools/record_panda.py artifacts/live-episodes --views main wrist --camera-graph --textured --size 256 --worlds 6 --stride 4
```

首条命令使用已保存的 400 步轨迹，每四步取一帧。也可传入包含 qpos[T,30] 的单条采集文件，此时文件已按相机时钟采样，通常不再设置 stride。第三条命令实际推进物理仿真，输出目录需尚未存在。

单张 910B3、一个世界、两路同时生成、100 个变化姿态、预热后逐帧同步。统计包含设备上更新关节和物体姿态，排除首次编译、物理步进、编码和网络。每组包含两路 RGB 与两路深度。P95 为计算图模式单帧延迟，单位毫秒。

| 单路边长 | 普通调用组/秒 | 计算图组/秒 | 计算图 P95 | 加回传主机组/秒 |
|---|---:|---:|---:|---:|
| 128 | 18.12 | 66.50 | 15.40 | 65.56 |
| 256 | 17.77 | 54.58 | 18.63 | 53.39 |
| 512 | 16.14 | 32.43 | 31.09 | 31.53 |

在 100 个样本中，计算图和计算图加回传两种测试的 40 ms 超时次数均为零。共享卡负载会影响结果，不能由短时测试保证硬实时。另测以单世界实际推进四个控制周期再取一次 256 双相机观测，平均物理耗时 1.284 秒，渲染 18.34 毫秒，合计约 0.77 组/秒。

## 只输出 RGB

在创建计算图时选择输出格式。默认保留 RGB-D 接口。仅需要颜色时，使用以下方式获取 NPU 上的 `torch.uint8` 张量，形状为 `[环境数, 视角数, 3, 高, 宽]`。下一次采集会覆盖同一缓冲区。普通模式也可以调用 `LightField.capture(rgb_only=True)`。

```python
with LiveCamera(env, ("free", "wrist"), rgb_only=True) as cam:
    rgb = cam.capture()
```

渲染内部保留遮挡和纹理采样所需的深度，仅跳过最终深度合成、辅助输出打包与回传。双相机每个时刻计为一帧。复测时使用同一个包含 `qpos` 的轨迹文件，去掉 `--rgb-only` 即可测量默认输出。

```bash
TASK_QUEUE_ENABLE=0 python tools/benchmark_live.py episode.npz --stride 4 --rgb-only
```

在 212 单卡 910B3 上使用标准纹理场景，按 RGB-D、RGB、RGB、RGB-D 的顺序交替回放，每轮 100 个姿态。每项统计 200 次同步采集。三种分辨率在 100 个姿态上的双路 RGB 与默认模式逐像素相同。下表不含物理步进、编码和网络传输，回传终点为服务器内存。

| 单路边长 | RGB-D 组/秒 | RGB 组/秒 | RGB P95 毫秒 | RGB-D 加回传组/秒 | RGB 加回传组/秒 |
|---|---:|---:|---:|---:|---:|
| 128 | 65.73 | 66.38 | 15.49 | 64.99 | 65.74 |
| 256 | 53.69 | 54.63 | 18.64 | 52.63 | 53.97 |
| 512 | 32.12 | 32.64 | 30.89 | 31.44 | 32.29 |
