# AGENTS.md

给 AI 编码助手的说明。访客看的介绍、快速开始和实测数据都在 [README](README.md)，
这里只写"改代码之前必须先知道的事"。

## 一句话

身体是官方 [jumper](https://github.com/KingKongRobotics/jumper) 的——控制器、12 个策略、
FSM 全来自它的 `out/bundle_example/jumper`。本仓库只做上层的**感知、导航和决策**。

## 环境

本仓库**不是独立的 Python 项目**：它跑在官方仓库的环境里，两个 checkout 并排。

```
<工作区>/
├── jumper/            ← 官方仓库，它自己的 .venv
└── jumper-crab-pet/   ← 这里
```

```powershell
cd <工作区>\jumper
.\.venv\Scripts\python.exe -m pip install -r ..\jumper-crab-pet\requirements.txt
.\.venv\Scripts\python.exe ..\jumper-crab-pet\run_pet.py
```

官方 checkout 在别处时用环境变量 `JUMPER_REPO` 指过去。YOLO26 权重第一次运行时自动下载，
不进仓库。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest ..\jumper-crab-pet\tests -q
```

73 个单测，**不需要 MuJoCo、不需要相机、不需要网络**——它们只喂数字、读数字。改纯逻辑模块
时应保持这一点：哪个测试开始需要仿真，就说明边界被破坏了。

## 代码边界（改之前先对号入座）

| 路径 | 约定 |
|---|---|
| `pet/perception.py` `pet/avoid.py` `pet/brain.py` | **只用 numpy / 标准库**。这三个要能原样搬到真机上，所以一行 `import mujoco` 都不能有 |
| `pet/sim/` | 唯一碰 MuJoCo 的地方（全仓库只有 `room.py`、`world.py` 两处 `import mujoco`） |
| `pet/config.py` | 所有可调参数集中在这里，别在别处硬编码数字 |
| `pet/llm.py` | DeepSeek 决策层，**只用标准库发 HTTP**（不引入 openai / requests 一类 SDK） |
| `pet/zh.py` | 显示用的中文名，COCO 80 类也在这里 |

## 不要做的事

- **不要改官方仓库或 bundle**（`out/bundle_example/jumper`）：本仓库只读它们。想改行为，
  改本仓库的模块。
- **不要提交 key**：`deepseek.key`、`mimo.key`、`*.key` 都在 `.gitignore` 里。测试里那个
  `sk-test-0123456789abcdef` 是假值，别换成真的。
- **不要把视频和权重搬进仓库**：`crab-pet/video/` 里有成片和素材（约 392 MB），而且**那个
  源目录里放着真实 key**——不要从那儿往回拷贝任何东西。
- **不要为图方便给 `pet/` 加 MuJoCo 依赖**（见上表）。

## 改动了就要一起更新的数字

README 里的实测数字都是真跑出来的，不是估计。动到相关参数时请一并更新，或说明为什么没变：

- 物理 400 Hz（原来 1000 Hz 是慢动作的主因），控制周期 1.5 ms（原 4.8 ms）
- 400 Hz 下策略跟踪：指令 0.40 m/s 实际 0.39；2.0 rad/s 实际 1.85（降到 200 Hz 偏航开始漂）
- YOLO 约 9 fps（CPU）、整体 0.96× 实时、输入 480；GPU 自动 fp16
- 避障最后停在离家具 3.6–4 cm；桌腿物理接触从 4600 步降到 0–228（三个种子）
- 爪子误检三层过滤：自身掩码 / 形似类 / 5 帧里 3 帧

## 三个已经踩过的坑（别重走）

1. **爪子会被认成雨伞**。相机在两只前爪中间、离地 17 mm，红白爪壳占画面底部约 10% 像素，
   YOLO 报 `umbrella`/`surfboard`/`stop sign`/`train`。三层过滤缺一层都会漏。
2. **dToF 不能照搬画面**。54×42 区、约 55°×42°，视野大半是地板，而且只有前方 ±27°。
   要按世界坐标只留离地 2.5–30 cm 的点（这样能从桌子底下钻过去），并把点存进 3 cm 栅格、
   保留 12 s 记忆——只记 4 s 时转身就把桌腿忘了，结果在上面蹭了 40 秒。
3. **舞蹈和手势期间宠物不避障**，那是控制器在动。靠墙起舞可能蹭到，已知且接受。

## 移植上真机时

`perception`、`avoid`、`brain` 原样用。要换的只有 `pet/sim/world.py`：读板载相机和 dToF、
通过 DDS 发 `robot_control` 指令。第一层爪子过滤换成"站姿下的爪子掩码图"（标定一次）或用
关节角做正运动学投影。
