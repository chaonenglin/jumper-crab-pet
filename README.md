# 跳跳电子宠物 · jumper-crab-pet

给金钢科技开源的螃蟹机器人 [跳跳 Jumper](https://kingkong.tech/jumper) 装上一个 DeepSeek 大脑：在仿真客厅里，它自己溜达、看东西、躲家具、和猫和人互动，没电了自己回去充电，还会把心里话说出来。

![封面](video/cover/封面_16x9.png)

> 身体完全来自官方开源项目 [KingKongRobotics/jumper](https://github.com/KingKongRobotics/jumper)：控制器、行走策略和 12 个动作模式都是官方的。本仓库只做了上层的感知、导航和决策。感谢金钢科技开源跳跳。

## 做了什么

- **DeepSeek 当大脑**：根据看到的东西、电量和刚才做过的事，决定往哪走、跟着谁、做哪个动作，并附一句显示在画面上的心里话。
- **视觉**：机载相机 + YOLO26 实时识别，过滤掉机器人自己的钳子（不会把钳子认成雨伞）。
- **避障**：dToF 深度点云 + 短时记忆，贴近到几厘米但不碰；带 dToF 可视化面板。
- **自己充电**：电量低了走回充电桩趴下，充满再起来。
- **安全兜底**：摔倒保护、避障、回充由代码负责，DeepSeek 管不了；断网时自动换回规则大脑，恢复后再接管。
- **视频工具**：摆拍场景渲染、自动剪辑、原创 BGM 合成、封面生成（`video/`）。

## 快速开始

需要先装好官方仓库，两个仓库放在同一个目录下：

```
<工作区>/
├── jumper/            ← git clone https://github.com/KingKongRobotics/jumper
└── jumper-crab-pet/   ← 本仓库
```

官方仓库照它自己的文档装环境（`docs/AGENT_SETUP.md`；Windows 上有 `.venv`）。然后在它的环境里装本仓库的额外依赖：

```powershell
cd <工作区>\jumper
.\.venv\Scripts\python.exe -m pip install -r ..\jumper-crab-pet\requirements.txt
.\.venv\Scripts\python.exe ..\jumper-crab-pet\run_pet.py
.\.venv\Scripts\python.exe -m pytest ..\jumper-crab-pet\tests -q      # 纯逻辑单测，不需要 MuJoCo
```

官方仓库放在别处的话，设置环境变量 `JUMPER_REPO` 指向它。YOLO26 权重第一次运行时由 Ultralytics 自动下载。

viewer 里墙只画 32 cm 高（剖面图），机器人自己的相机看到的是完整的房间：

![viewer](docs/viewer_overview.png)

![onboard](docs/cam_to_sofa.png)

充电桩导航直接用仿真里的真实位姿（先走到桩前的空地，再直走进去），真机没有定位，这一段上真机要换方案。

## DeepSeek 当大脑

设置好 API key，DeepSeek 就会接管“下一步做什么”：往哪走、做哪个动作、跟踪哪个目标。具体怎么做仍然由代码完成，包括走路、避障、平衡和充电。

```powershell
# key 放在 jumper-crab-pet\deepseek.key（一行，已在 .gitignore 里）就行。
# 也可以用环境变量（优先于文件），换成你自己的真 key，别照抄这一行：
# $env:DEEPSEEK_API_KEY = "sk-xxxxxxxx"     # 只在当前窗口有效
.\.venv\Scripts\python.exe ..\jumper-crab-pet\run_pet.py              # 有 key 就用 DeepSeek，没有就用规则
.\.venv\Scripts\python.exe ..\jumper-crab-pet\run_pet.py --brain rules    # 强制用规则大脑
```

DeepSeek 每次收到电量、无聊度、正在做什么、前方净空，以及画面里占比超过 3% 的物体（最多 4 个），回一条指令：`move`、`track`（approach/follow/watch，可带到达后的动作）、`perform`、`emote`、`stay`、`wander`，外加一句显示在画面上的内心独白。最多 1 次/秒；没新东西、又有指令在执行时就不问。模型 `deepseek-flash`，关掉思考模式，用 JSON 输出。

代码优先、DeepSeek 管不了的：倾斜和安全模式、卡住脱困、正在播的动作、电量低回去充电、受惊，以及每条指令都要过的避障。回复不合法（未知动作、追一个画面里没有的东西）直接丢弃；超过 4 秒的旧决定也丢弃；12 秒没有好回复就换回规则大脑，之后继续试，DeepSeek 恢复了再接管。key 错误或余额不足（401/402）会直接停用 DeepSeek，不再重试。退出时打印请求次数、token 和估算花费。

![DeepSeek](docs/osd_deepseek.png)

相机窗口右边是 dToF 面板：上半是 54×42 的测距图（红近蓝远，0–1.5 m），下半是以跳跳为中心的俯视障碍记忆图，橙框是身体，深红是停车区（鼻子前 5 cm），黄框是减速区（25 cm），亮点是刚看到的障碍、暗点是记住的。`--no-tof-view` 关掉。

避障是“贴近但不碰”：前方 25 cm 内减速到慢爬，5 cm 停下；身体边缘 2.5 cm 内算接触，直接退开。仿真实测会停在离墙、沙发、桌腿 3.6–4 cm 的地方，全程不碰家具。

常用开关：`--seed N`（固定一只宠物）、`--speed 0`（不限速）、`--no-actors`（没有猫和访客）、`--no-yolo`（只走路避障）、`--no-camera-window`、`--log pet.log`（记录每个决策）、`--physics-hz 400`（物理频率，见下）。

## 跑的是什么

身体还是官方的：`out\bundle_example\jumper` 里的控制器扩展、`locomotion.onnx` 和其余 11 个策略，FSM 也是同一个，等于 `play --app` 那条路。区别只有两处。

一是“人”换成了宠物大脑。控制器以 `operators=False` 构建，大脑每 0.1 s 直接给出物理量指令（`set_command_axes`：vx、vy、wz、twist、pitch、roll、height），做动作时按对应的切换键（`set_key`，比如 `key_1` 是 hello，Ctrl+`key_1` 是 dance_crab，空格是跳）。动作播完以后，控制器自己回到 locomotion。

二是世界步进精简了。app 模式下观测由控制器自己构建，mjlab 的 observation、command、reward、termination 管理器算出来没人用，所以跳过了。每个控制周期从 4.8 ms 降到 1.5 ms（本机 CPU 实测）。物理默认 400 Hz（任务原本 1000 Hz）。实测 400 Hz 下策略跟踪照样好：指令 0.40 m/s 实际 0.39，2.0 rad/s 实际 1.85；降到 200 Hz 偏航开始漂。之前慢动作的主要原因，就是 1000 Hz 物理加上每步全套管理器。

## 结构

```
pet/perception.py   YOLO 框 → 稳定的目标；过滤机器人自己的爪子        纯 numpy
pet/avoid.py        dToF 点 → 前/左/右/后净空 + 指令修正               纯 numpy
pet/brain.py        精力/无聊度、行为选择 → Intent                      纯 python
pet/config.py       所有可调参数和每类物体的反应表
pet/llm.py          DeepSeek 决策层：提示词、指令校验、请求节流和兜底     纯 python，标准库发请求
pet/zh.py           显示用的中文名：行为、心情、模式、避障提示、COCO 80 类
pet/sim/osd.py      相机窗口的中文 OSD（Pillow 画字，OpenCV 自带字体没有中文）
pet/sim/            房间、猫和访客、相机/dToF、官方控制器                MuJoCo
pet/sim/detector.py YOLO 单独一个线程，推理时机器人照常走
run_pet.py          把以上串起来：大脑 10 Hz，YOLO 尽量快（CPU 约 9 fps），控制 200 Hz
```

前三个模块只吃数字、吐数字，以后接真机的相机和 dToF 时不用改。

## 爪子被认成雨伞

相机在两只前爪中间、离地 17 mm，两只红白爪壳占了画面底部两角（站姿下约 10% 像素）。YOLO 会把它们认成 `umbrella`，也有 `surfboard`、`stop sign`、`train`。现在用三层过滤：

1. 自身掩码。仿真里用 MuJoCo 分割渲染直接拿到“哪些像素是机器人”，一个框被机器人像素覆盖 30% 以上就丢掉，不管类别。
2. 形似类规则。`umbrella`、`kite` 这类贴着画面底部、又和掩码有一点重叠的框也丢掉，用来兜住手势里手臂在动、掩码跟不上的帧。
3. 持续性。最近 5 帧里至少出现 3 帧（约 0.5 s）才告诉大脑，一闪而过的误检不算。

实测一次 85 s 的运行里，过滤掉了 `umbrella 6, sports ball 4, train 3, stop sign 2, airplane 2, …`，全是爪子，没有一次被当成刺激。上真机时把第 1 层换成“站姿下的爪子掩码图”（标定一次即可），或者用关节角做正运动学投影。

## 行为

优先级从高到低：

1. 安全：控制器进了 `safe`（倾斜/摔倒）就原地等它恢复；命令走但走不动超过 2.5 s 判定卡住，后退再转向。
2. 惊吓：人、猫、球在框里快速变大（自己静止时才算），就后跳并站高。有 30 s 冷却。
3. 动作中：手势、跳跃、舞蹈播放时不打断。舞蹈随机播 8–16 s 后自己 Ctrl 退出（dance_crab 全长 235 s）。
4. 刺激：看到新东西时按 `config.py` 的反应表加权随机选一个：
   - 人：走过去打招呼（hello / salute / bow）、原地开心扭、害羞后退偷看
   - 猫：压低身子潜行然后扑（jump）、走过去伸爪（paw）、凑近闻、害羞
   - 球：潜行扑；杯子、瓶子、植物：凑过去低头左右闻
   - 其它物体：歪头看一眼，或者无视

   同一类 25 s 冷却。每见一次，兴趣乘 0.7（习惯化），所以墙上那张人像照片第一次很兴奋，后面就无视了。
5. 需要：精力低于 0.22 就趴下慢慢呼吸睡觉，有人或大东西靠近会醒，醒来先伸个懒腰。无聊度满了就自己表演一个手势、舞蹈或跳跃。
6. 闲逛：分段随机，有散步、横着走（螃蟹嘛）、原地转、扭身四处张望、停一下。走路时身体轻微上下点头。

所有输出最后都会钳在官方策略的训练范围内（vx ±0.8、wz ±4.0、twist ±0.52、pitch ±0.35、roll ±0.26、高度 0.07–0.15），实际用得更保守。

## 避障

dToF 是 54×42 区、约 55°×42° 视场，装在 0.12 m 高处平视。照搬画面会出两个问题，各有对策：

- 视野大半是地板，桌面又在头顶。每个命中点转成世界坐标，只保留离地 2.5–30 cm 的点。地板和 0.45 m 高的桌面都被滤掉，桌腿和椅子腿留下，所以它能从桌子底下钻过去。
- 只看得到前方 ±27°。点存进一个 3 cm 栅格的记忆，保留 12 s；机器人 0.6 m 以内的点永不遗忘。早先只记 4 s 时，转身后桌腿就“消失”了，结果在桌腿上蹭了 40 s。

净空按机身宽度的走廊算：0.70 m 内减速，0.36 m 停下转向更空的一侧，0.26 m 后退。任何点进入机身中心 0.36 m 内（腿和爪的扫掠范围），就沿反方向平移、不转向，因为转身会把爪子甩上去。走向目标时允许靠得更近，因为正前方常常就是目标本身。

实测（物理接触计数，每个种子 200–230 s）：改进前桌腿接触 4600 个物理步，改进后三个种子分别是 228、0、0。

## 已知的限制

- 帧率：相机渲染关掉了阴影和地面反射（场景默认 8192² 阴影贴图，一帧 234 ms → 35 ms），YOLO 放到独立线程并预热，输入 480。沙箱 2 核 CPU 实测 YOLO 约 9 fps、整体 0.96× 实时；GPU 上会自动用 fp16。`--imgsz 320` 再快一倍，但猫超过约 1 m 就认不出了。
- 访客和猫是贴图公告板，始终转向机器人。侧面看过去会变成一条线，所以这样做是故意的。
- 舞蹈和手势期间是控制器在动，宠物不避障。动作基本原地，实测没有碰撞，但靠墙时起舞可能会蹭到。
- 爪子模式（claw_left/right）没用：它的夹紧由扳机深度控制，宠物用不上。
- YOLO 的类别是 COCO 80 类。想让它认识你家的东西（比如它自己的充电座），得在真机画面上微调一个模型；那时爪子误检也可以直接作为负样本训掉。

## 想继续加的

- 名字和声音：板子有显示模块（`display_module_link`），可以按 `brain.mood` 显示表情。
- 充电座：精力低时去找一个特定物体（AprilTag 最简单）再睡。
- 记住人：同一个人 10 分钟内第二次出现时换个更熟络的反应。
- 移植真机：`perception`、`avoid`、`brain` 原样用，只需把 `sim/world.py` 换成读板载相机、dToF，并通过 DDS 发 `robot_control` 指令的版本。


## 许可

本仓库代码以 [Apache-2.0](LICENSE) 发布，和官方跳跳仓库一致。

注意依赖的许可：运行时用到的 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 是 **AGPL-3.0**，它不随本仓库分发，由你自己安装；如果你把本项目和 YOLO 一起做成产品或服务分发，需要自己确认是否满足 AGPL 的要求（或换用其他检测模型）。其他第三方内容见 [NOTICE](NOTICE)。
