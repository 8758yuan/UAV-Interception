# P 论文 PS-LOS 改进

依据本地 P 论文《Planar-Sector LOS Guidance for Interception of Agile
Targets with Lifting-Wing Quadcopters》式 (12)–(21)。在线普通多旋翼控制器
采用 PS-LOS；底层 `OuterLoopConfig.planar_sector=False` 保留 H 圆锥基线，
供公式回归和相同模型对照使用。

## 控制范围

仅替换视线势函数及其平移、转动梯度。沿用现有
`v_d = -(k1 + v_c / ||p_r||) p_r` 及其完整解析导数、三轴位置/速度增益、
SO(3) 姿态反馈、推力投影、执行器约束和 PX4 流程。
普通观测器输入和控制器真值测试共用这一实现。
现有 DKF 已包含非线性传播、四元数归一化和延迟回放，本次不改估计器。
带翼气动力及协调转弯不适用于当前普通多旋翼，本次不引入。

## 统一符号与视线项

沿用 `p_r = p_vehicle - p_target`。相机光学坐标系的 x 为图像横向、
y 为图像纵向、z 为前向光轴。令 `R` 为机体到世界的旋转，`C` 为已有的
相机到机体旋转，`n` 为图像反投影得到的世界系单位视线。

```
a_parallel = R C e_y
a_lateral  = R C e_x
z1 = a_parallel.T n
z_lateral = a_lateral.T n
c = sin(safe_los_angle_deg)
Phi = 0.5 log(c² / (c² - z1²)) + 0.5 z_lateral²
G = z1 / (c² - z1²) a_parallel + z_lateral a_lateral
```

这里的 `z1` 保留符号。P 式 (13) 写成绝对值后，式 (16) 未显示导数中的
符号因子；采用有符号误差可使两侧反馈均沿势函数下降方向。
纵向使用严格 Barrier 定义域 `|z1| < c`，沿用已有数值合法性检查。
横向二次项是趋中项，不额外增加横向阈值或中断条件。

在约定的光心与机体参考点重合近似下，`d = ||p_r||`，视线控制项为

```
P = I - n n.T
a_visual = m / d P G
omega1_b = R.T (n × G)
a_d = v_d_dot - K_v (v_r - v_d) - K_p p_r + a_visual + a_target
```

保留当前实现已有的质量系数，对应加权能量 `m Phi`。
P 式 (15) 外层负号与其相对状态定义冲突，本实现沿用已确认的负位置/速度
反馈，不复制该负号。相机外参及已有几何计算不作调整，不增加反馈通道。
`designed_los_pitch_deg` 继续服务于视觉捕获；PS-LOS 拦截不再跟随该固定视线。

`ControlDebug.z1` 在线改为上述有符号纵向分量；现有 Barrier 余量
`c - abs(z1)` 直接适用。横向误差仍可由已记录图像坐标查看。

## 纵向边界

`design_parameters.yaml` 的 `safe_los_angle_deg` 在线改为 52.4°，
`k_b` 从 H 的 `1-cos(angle)` 改为 PS-LOS 的 `sin(angle)`。
现有相机 HFOV=120°、分辨率 1280×960，在相机对称面内的垂直半视场为

```
atan((960 / 1280) tan(120° / 2)) ≈ 52.4109°
```

52.4°取自这一物理视场，没有使用论文中超出当前垂直视场的 55°。
这是相机对称面内的纵向边界；横向二次项不能证明完整二维图像视场严格不变。
更换相机时须按实际内参设置该角度。未增加距离、速度或时间门控。

## 验证边界

新增测试对正负误差和非零相机旋转，使用独立几何投影与中心差分核对
平移、转动梯度；检查原 30°圆锥外的 ±50°纵向视线可计算，
并在正负纵向 Barrier 边界拒绝无定义公式。现有 H 公式仍作回归检查。
ROS 测试检查在线 PS-LOS 选择、角度到正弦边界的映射及相机旋转传递。

现有低速静态离线场景中，除视线模型和对应边界外沿用同一配置：
H 基线在 25.11 s 到达原 0.5 m 命中半径，PS-LOS 为 29.85 s；两者均满足
该离线场景原有速度、倾角检查。本次没有为改变这一结果调参。

这些检查验证公式与软件接入，不构成完整闭环稳定性、拦截成功率或速度提升
的证明。执行器实现误差、时变期望姿态及目标机动残差仍需在闭环中评价。

本次验证：86 项既有控制公式/几何测试、14 项 PS-LOS 测试、3 项既有离线
测试、36 项 ROS 控制接入/数据流测试、9 项真值输入接入测试通过，共 148 项。
`colcon build --packages-select ibvs_control --symlink-install` 及改动 Python
文件的 flake8 检查通过。未运行新的 Gazebo/PX4 拦截或实机飞行。

全量测试另有两处修改前已存在的问题，本次不修复：

- `test_los_priority.py` 引用 HEAD 中已不存在的 `los_convergence_constraint`
  和 `prioritize_los_rate`，导致收集失败。
- `test_paper_design_parameters_have_one_configuration_source` 的键集合断言
  未包含 HEAD 配置中已有的 `target_altitude_m`；上述 ROS 检查排除了这一项。
