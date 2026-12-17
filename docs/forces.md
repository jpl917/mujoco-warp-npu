# 关节、肌腱与驱动

每个环境有独立的 `ctrl`、`act` 和 `act_dot`。输入控制量按执行器编号排列，激活状态按 MuJoCo 编译后的 `actuator_actadr` 排列。无状态执行器不占用激活状态，因此 `nu` 与 `na` 可以不同。

## 最小例子

下例让四个环境采用相同的目标输入。滤波器的时间常数为 20 毫秒，状态从零开始变化。

```python
import mujoco
import mjwarp_ascend as mjw

host = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <body>
      <joint name="arm" damping="0.1"/>
      <geom type="capsule" size=".04" fromto="0 0 0 .4 0 0" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="arm" dyntype="filterexact" dynprm=".02" actrange="-1 1"/>
  </actuator>
</mujoco>
""")
model = mjw.put_model(host, device="npu:0")
data = mjw.make_data(model, nworld=4)
data.ctrl[:, 0].fill_(0.5)
mjw.step(model, data, nstep=10)
mjw.forward(model, data)
print(data.act, data.actuator_force, data.qfrc_actuator)
```

## 数值约定

| 模块 | 处理方式 |
|---|---|
| 关节 | 支持铰链、滑动、球和自由关节的黏性阻尼与弹簧。球关节和自由关节的姿态误差取相对静止姿态的最短旋转向量。 |
| 重力补偿 | 在刚体质心施加补偿力，再通过位置和旋转雅可比映射到各自由度。`actuatorgravcomp` 可将指定关节的补偿计入执行器力。 |
| 流体阻力 | 根据质量和主惯量构造等效惯性盒。将世界坐标系的风速 `wind` 转到惯性主轴坐标系，再用 `viscosity` 和 `density` 计算线性阻力和二次阻力。隐式积分使用解析速度导数。 |
| 固定肌腱 | 按关节系数求长度与速度，弹簧仅在长度超出松弛区间时生效。阻尼在松弛区间内仍生效。支持按肌腱分组限幅。 |
| 空间肌腱 | 支持 `site` 链、`pulley` 分支、球面及圆柱面绕行。位置、阻尼、传感器和执行器共享每个环境当前姿态下的长度与雅可比。 |
| 传动 | 支持 `joint`、`jointinparent`、固定与空间 `tendon`、`site`、`site + refsite`、曲柄滑块和基于接触的黏附驱动。父坐标系下的力矩会随关节旋转更新。 |
| 驱动 | 支持固定与仿射增益、仿射偏置、肌肉主动力和被动力。激活动态支持积分器、一阶滤波、精确一阶滤波和带可选平滑切换的肌肉动力学。 |
| 积分 | `filterexact` 使用零阶保持的指数更新。`actearly` 使用本步预测并裁剪后的激活值。隐式积分的速度导数包含黏性阻尼、肌腱阻尼和驱动增益、偏置对速度的导数。 |

控制限幅先于激活动态。力限幅依次作用于肌腱总力、单个执行器力和关节合力。关节合力限幅不反向修改 `data.actuator_force`。带激活状态的控制器需要同时恢复 `data.act` 才能从断点继续运行。

## 空间肌腱路径

下例引用模型中预先定义好的端点、导向几何和侧向定位点。第一条分支从 `anchor` 经 `guide` 到 `tip`。滑轮开启第二条独立分支，长度和雅可比均乘以 `1/2`，两条分支之间没有额外连线。

```xml
<tendon>
  <spatial name="cable" stiffness="2" damping="0.1" springlength="0.5 0.7">
    <site site="anchor"/>
    <geom geom="guide" sidesite="outside"/>
    <site site="tip"/>
    <pulley divisor="2"/>
    <site site="left"/>
    <site site="right"/>
  </spatial>
</tendon>
```

球面绕行在球心和两个端点定义的平面上求切点。圆柱面绕行先在截面上求切点，再按展开路径长度分配轴向位移，忽略有限圆柱的端面。外部 `sidesite` 指定首选绕行方向，内部 `sidesite` 使用逆绕行求解。未指定侧向点时，处于对称位置的路径可能在数值扰动后切换绕行方向。当前带肌腱惯量的路径限于固定肌腱和由站点及滑轮组成的空间肌腱。

## 验证与边界

在已配置的环境中执行 `python -m unittest discover -s tests -p 'test_drive.py'`。默认以 CPU 双精度作对照，设置 `MJW_TEST_DEVICE=npu:0` 可在 NPU 上执行单精度版本。每个场景以相同状态调用 MuJoCo 的 `mj_forward` 和 `mj_step`，检查广义力、局部力、激活值及其导数、传动长度与速度、弹性势能。速度雅可比通过中心差分复核。

流体模型可用于风场中的刚体，例如在 MJCF 中添加 `<option density="1.22" viscosity="0.000018" wind="2 0 0"/>`。验算时可以先将风速和速度都设为零，再只增加横向风速，观察自由刚体是否沿风向加速。

执行 `python -m unittest discover -s tests -p 'test_spatial.py'` 可检查不同姿态下的站点链、滑轮、球与圆柱绕行。测试逐个施加单位广义速度，通过原生 MuJoCo 的 `ten_velocity` 恢复每一列肌腱雅可比，并比较传动、被动力、弹性势能和阻尼导数。

目前不支持带延迟的控制历史、用户回调、插件驱动、椭球流体模型或柔性体。旋转角接近 π 时最短旋转向量存在分支切换，曲柄滑块接近死点时传动力臂对几何误差敏感，建模时应单独验证这些边界。
