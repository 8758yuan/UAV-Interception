# P 论文 PS-LOS 改进

依据本地 P 论文《Planar-Sector LOS Guidance for Interception of Agile
Targets with Lifting-Wing Quadcopters》式 (12)–(21)。在线普通多旋翼控制器
采用 PS-LOS；底层 `OuterLoopConfig.planar_sector=False` 保留 H 圆锥基线，
供公式回归和相同模型对照使用。

## 控制范围

采用 P 的视线势函数、平移/转动梯度、共用角速度增益及精确四元数传播。沿用现有
`v_d = -(k1 + v_c / ||p_r||) p_r` 及其完整解析导数、三轴位置/速度增益、
执行器约束和 PX4 流程。P 的模长推力提供显式复现选项，平台默认仍为投影推力。
普通观测器输入和控制器真值测试共用这一实现。
DKF 保留非线性几何投影、四元数归一化和延迟回放，姿态增量及对应雅可比
已从 H 的一阶形式更新为 P 式 (28) 的精确旋转形式。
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
a_visual = P G / d
omega1_b = c_omega R.T (n × G)
a_d = v_d_dot - K_v (v_r - v_d) - K_p p_r + a_visual + a_target
z_omega = 0.5 vex(R_d.T R - R.T R_d)
omega2_b = -c_omega z_omega
omega_cmd = sat(omega1_b + omega2_b, omega_max)
```

P 模式的视觉加速度不再使用 H 的额外质量系数，能量项对应 `Phi`。
`paper_c_omega` 是 P 式 (16)/(19) 的共用增益，默认 1.0，必须为有限正数。
P 式 (15) 外层负号与其相对状态定义冲突，本实现沿用已确认的负位置/速度
反馈，不复制该负号。相机外参及已有几何计算不作调整，不增加反馈通道。
`designed_los_pitch_deg` 继续服务于视觉捕获；PS-LOS 拦截不再跟随该固定视线。

`ControlDebug.z1` 在线改为上述有符号纵向分量；现有 Barrier 余量
`c - abs(z1)` 直接适用。横向误差仍可由已记录图像坐标查看。

## 推力分配及完整能量导数

令 `F_d = m(a_d-g)-f_drag`。当前平台默认采用投影推力
`clip((R e_3).T F_d, 0, f_max)`。设置 `paper_thrust_from_norm: true`
可显式采用 P 式 (21) 的 `clip(||F_d||, 0, f_max)`；这是固定配置选择，
没有自动切换、回退或新增门控。

直接使用模长推力，在现有低速静态离线基准中，`c_omega=1` 和 `2` 均持续
推力饱和并在 40 s 内未命中；相同配置仅改为投影推力时分别在 32.265 s、
32.255 s 命中。因此，模长推力已实现并完成公式检查，但不作为当前平台的
默认改进，不以调参或新增保护分支掩盖这一结果。

在光心重合、几何状态一致、零目标加速度误差的约定下，令

```
lambda = k1 + v_c / d
e_v = v_r - v_d
h = R.T (n × G)
w = h - z_omega
Psi = 0.5 tr(I - R_d.T R)
V = Phi + 0.5 p_r.T K_p p_r + 0.5 e_v.T e_v + Psi
```

实际加速度误差为 `delta_a = a_actual-a_d`，角速度实现误差为
`delta_omega = omega_actual-omega_cmd`，期望姿态运动折算到当前机体系为
`eta_d = R.T R_d Omega_d`。完整导数为

```
V_dot = -lambda p_r.T K_p p_r - e_v.T K_v e_v
        -w.T sat(c_omega w, omega_max)
        +e_v.T delta_a - w.T delta_omega - z_omega.T eta_d
```

目标加速度估计误差另产生 `e_v.T (a_target_hat-a_target)`。
新增中心差分检查同时覆盖推力投影/模长、角速度饱和及期望姿态变化残差，
没有把这些可能为正的执行误差删除。因此这不是任意执行器条件下的稳定性证明。

## P 的精确四元数传播

令 `u = (gyro-b_gyr) dt/2`，`a = ||u||`，采用

```
delta_q = [cos(a), sinc(a/pi) u]
q_next = normalize(q ⊗ delta_q)
```

这里 IMU 角速度在机体系，故右乘增量；与 P 使用惯性系角速度时的左乘形式一致。
`sinc` 按 NumPy 的归一化定义，在零角速度处有解析极限。陀螺偏置/噪声雅可比
同步对上述精确增量求导，归一化和派生图像的协方差映射继续保留。
不新增状态、传感器通道、目标加速度反馈或相机偏置补偿。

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

测试对正负误差和非零相机旋转，使用独立几何投影与中心差分核对
平移、转动梯度；检查原 30°圆锥外的 ±50°纵向视线可计算，
并在正负纵向 Barrier 边界拒绝无定义公式。现有 H 公式仍作回归检查。
ROS 测试检查在线 PS-LOS 选择、角度到正弦边界的映射及相机旋转传递。

离线命令现在默认采用 P 的 PS-LOS、共用增益和平台投影推力：

```bash
ros2 run ibvs_control offline_interception
ros2 run ibvs_control offline_interception --los-model conic
ros2 run ibvs_control offline_interception --paper-thrust-norm
```

输出明确记录 `los_model` 和 `thrust_model`。第二条是显式 H 控制基线对照，
第三条用于复现上述模长推力问题。低速基准的质量、位置/速度增益、`v_c`
和既有速度/倾角检查未调参，不代表在线设计参数下的飞行性能。

合成观测器闭环默认亦使用 P，覆盖静止、匀速目标，以及 70 ms 图像延迟、
正弦目标加速度和恒定外力加速度共同存在的场景。目标运动和外力仅作用于
被控模型，控制器只接收估计状态；按拍摄时间更新历史状态并回放到当前。
P 的视场验收采用当前相机的矩形视场，不再套用 H 基准的 39°圆形验收区。

这些检查验证公式与软件接入，不构成完整闭环稳定性、拦截成功率或速度提升
的证明。执行器实现误差、时变期望姿态及目标机动残差仍需在闭环中评价。

既有 `test_los_priority.py` 仍引用已经删除的 `los_convergence_constraint`
和 `prioritize_los_rate`，完整回归检查排除此旧接口测试，不恢复已撤回的控制律。
配置键集合断言已随新增 P 参数一并更新，包含配置中原有的 `target_altitude_m`。

## 本轮验证结果（2026-12-09）

- `ibvs_control` 功能回归：366 项通过，2 项 linter 测试未运行；排除上述
  旧接口测试及独立原生物理测试模块。改动 Python 文件的 flake8 检查通过。
- `colcon build --packages-select ibvs_control --symlink-install` 通过。
- P 精确增量在零角速度、极小角速度和较大转角下检查解析偏置雅可比、
  完整状态/噪声雅可比和分步一致性；延迟回放使用同一传播函数。
- 静止、匀速以及“70 ms 延迟＋正弦机动目标＋恒定外力”的合成闭环通过。

另使用实际 PX4 SITL、Gazebo、YOLO、在线 DKF 和 P 控制器运行两类场景，
均保留在线设计参数及投影推力，不使用目标真值驱动控制。目标初始位置为
`[12, 0, 10]` m，相机延迟 70 ms；运动目标采用现有半径 6 m、倾斜 45°、
速度 5 m/s 的圆周轨迹。

| 场景 | 结果 | 记录 |
|---|---|---|
| 静止目标 | 从 ACTIVE 到接触确认 3.20 s；随后恢复 HOVER；记录最高速度 6.37 m/s | [录包核对摘要](../results/paper_p_followup/sitl_g_n925xo/closed_loop_review.json) |
| 圆周运动目标 | 未命中，ACTIVE 后 2.052 s 因无效观测中止；记录最高速度 7.41 m/s | [故障链摘要](../results/paper_p_followup/sitl_zjv43bt7/closed_loop_review.json) |

静止场景有 640 条 ACTIVE 控制样本，均有效，接触与恢复悬停由实际消息确认；
完成后主动停止隔离仿真。两类场景的完整录包、PX4 日志和节点日志均在相应
`results/paper_p_followup/sitl_*` 目录中。

运动场景已证实的先后关系为：仿真时刻 30.476 s，记录到的真实目标图像
`[1.747, -1.431]` 已超出实际矩形视场；最后有效检测拍摄于 30.460 s，
30.496 s 起检测无效；30.640 s 的 DKF 状态因预测深度无效而失效，
30.648 s 控制器以 `controller_invalid` 进入 ABORT。末段角速度指令范数
约 0.88–0.98 rad/s、实际角速度约 1.23–1.31 rad/s，指令未达到 2 rad/s 限幅；
不能把限幅认定为该次中止的直接原因。P 的纵向 Barrier 有效不等于完整二维
视场始终有效，这一场景验证了该限制。

直接触发原因已经明确；现有记录尚不能把更早的失视问题唯一归因于增益、
目标状态预测或姿态响应。本次没有据此删除正深度检查、放宽失效保护、
追加视场门控、调参或引入新制导律。另有一次启动在 PRESTREAM 因
`vehicle_status_timeout` 中止；按现有“先视觉监测、后控制”的顺序启动后，
静止与运动场景均正常进入 ACTIVE，没有修改起飞流程或超时参数。

这些结果支持公式与实现正确接入、以及该静止场景可闭环拦截，不能据此认定
机动目标拦截性能已改善、达到 P 论文成功率或具备任意风扰下的稳定性。
