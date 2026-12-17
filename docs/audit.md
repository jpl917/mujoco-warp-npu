# 上游原始模型兼容性检查

212 上的 `mujoco-warp==3.5.0.2` 在 `.venv/lib/python3.11/site-packages/mujoco_warp/test_data/` 附带 39 个 XML 文件。这里的计数是文件数，包含不同用途和规模的场景，不能直接等同于 39 个独立仿真任务。脚本用已安装包的元数据定位目录，直接调用 `MjModel.from_xml_path`。它保留原始 XML、默认参数、相对引用和关联资源，不下载额外模型。

## 在 212 上运行

在宿主机仓库目录执行以下命令。第一条只检查编译，第二条对所有可执行的场景进行一步数值对照，第三条只检查驱动器样例。

```bash
cd /mnt/sfs_turbo/j00610714/mujoco-warp-npu
bash scripts/run-212.sh 1 python tools/audit_models.py --steps 0
bash scripts/run-212.sh 1 python tools/audit_models.py --steps 1 --output audit.json
bash scripts/run-212.sh 1 python tools/audit_models.py --pattern 'actuation/*.xml' --steps 3 --strict
```

默认使用逻辑设备 `npu:0`。在工作环境准备好后，也可直接运行 `python tools/audit_models.py --device cpu --steps 1` 检查移植实现的 CPU 路径。从其他目录读取模型时指定 `--root /path/to/models`，此时无需安装上游 Warp。请只检查可信来源的模型与资源。使用 `--pattern 'humanoid/humanoid.xml'` 可精确筛选子目录内的场景。

执行 `make audit` 对随仓库分发的 Humanoid 做严格的三步冒烟检查。复现 0.2.0 的完整上游清单使用以下命令。

```bash
bash scripts/run-212.sh 7 python tools/audit_models.py --max-nv 96 --max-geom 220 --steps 3 --output audit.json
```

PyPI 3.5.0.2 附带的 `collision_sdf/torus.xml` 引用缺失的 `torus.obj`。全量检查会保留这条加载错误并返回非零，其他场景的检查仍会完成。请查看生成的 JSON。

## 解读结果

进度写入标准错误流，完整 JSON 输出到标准输出或 `--output` 指定的 JSON 文件。报告记录时间、设备、版本、阈值和文件列表。每项包含相对路径与主 XML 的 SHA-256。哈希不包含引用文件。加载成功后还会列出关节、几何体、执行器、传感器、约束和求解器信息。

| 状态 | 含义 |
|---|---|
| `load_error` | 原生 MuJoCo 无法读取该文件或编译原始场景，例如依赖资源缺失。 |
| `static` | 场景没有运动自由度，未进行动力学编译。 |
| `over_limit` | 默认跳过 `nv > 32` 或 `ngeom > 64` 的模型。可通过 `--max-nv` 和 `--max-geom` 修改。上限在原生解析之后、设备编译之前生效，无法保证任意模型的内存占用。 |
| `unsupported` | 移植实现编译时显式拒绝该模型，原因见 `reason`。 |
| `compiled` | 仅执行了编译检查。 |
| `within_tolerance` | 对照的所有步中，位置和速度分量的最大绝对误差都在设置范围内。 |
| `outside_tolerance` | 至少一个分量超差。应结合模型尺度、初始接触和求解器设置分析。 |
| `error` | 其他异常，包括设备或算子报错、非有限数值、原生仿真警告。详见执行阶段和异常栈。 |

当 `--steps` 取 1 到 3 时，参考端为原生 MuJoCo CPU，候选端为指定设备的 FP32 移植实现。两个实现从同一份默认重置状态开始，不加载关键帧，也不施加额外动作。使用原始 `qpos` 和 `qvel` 分量逐步比较，不对四元数做符号对齐。默认容差分别为 `1e-4` 和 `1e-3`，可用 `--qpos-atol`、`--qvel-atol` 调整。短轨迹通过仅覆盖所访问的状态，无法证明长期稳定性或所有碰撞配置均正确。

脚本遇到 `load_error` 或 `error` 时在输出报告后返回非零状态。`--strict` 也会把超差视作失败。静态、超限和明确不支持的模型不会使整个检查失败。评估支持范围时同时查看 `total`、`compiled` 和 `counts`，避免把成功退出误读为全部场景可用。
