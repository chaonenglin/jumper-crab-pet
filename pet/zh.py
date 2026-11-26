"""Chinese names for everything the pet shows: behaviours, moods, controller
modes, guard notes and the detector's classes.

Display only. Internal names stay English -- the brain, the tests and the
controller key on them -- and are translated where they are shown. Anything
without an entry is shown as it is, so a new behaviour or class still displays.
"""

from __future__ import annotations

import unicodedata

BEHAVIOURS = {
    "move": "走动", "stay": "原地看看", "follow": "跟踪",
    "wander": "溜达", "charging": "充电", "sleep": "睡觉", "wake": "起床",
    "trick": "表演", "approach": "靠近", "greet": "打招呼", "inspect": "凑近看看",
    "notice": "注意到", "happy_wiggle": "开心扭扭", "shy": "害羞", "stalk": "潜行",
    "startle": "受惊", "escape": "脱困", "recover": "恢复中", "idle": "发呆",
}

MOODS = {
    "curious": "好奇", "tired": "累了", "sleepy": "困了", "waking": "刚睡醒",
    "showing off": "得意", "interested": "感兴趣", "friendly": "友好", "puzzled": "疑惑",
    "happy": "开心", "shy": "害羞", "playful": "调皮", "startled": "吓一跳",
    "stuck": "卡住了", "dazed": "晕乎乎", "calm": "平静",
}

#: The controller's modes (`controller.toml`).
MODES = {
    "locomotion": "行走", "safe": "安全模式", "leave_motion": "退出动作",
    "gesture_hello": "挥手", "gesture_bow": "鞠躬", "gesture_paw": "伸爪",
    "gesture_salute": "敬礼", "dance_crab": "螃蟹舞", "dance_brazilian": "巴西舞",
    "dance_maze": "迷宫舞", "dance_dream_wings": "梦之翼", "jump": "跳跃",
    "claw_left": "左爪", "claw_right": "右爪",
}

#: `avoid.guard`'s reasons, and the brain's own notes.
GUARD = {
    "too close, backing off": "太近了，后退", "blocked ahead": "前方有障碍",
    "slowing": "减速", "blocked behind": "后方有障碍", "blocked left": "左侧有障碍",
    "blocked right": "右侧有障碍", "touching, stepping away": "碰到了，退开",
    "charging": "充电中",
}

#: COCO's 80 classes, the ones YOLO26n is trained on.
CLASSES = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车", "boat": "船",
    "traffic light": "红绿灯", "fire hydrant": "消防栓", "stop sign": "停车标志",
    "parking meter": "停车计时器", "bench": "长椅", "bird": "鸟", "cat": "猫", "dog": "狗",
    "horse": "马", "sheep": "羊", "cow": "牛", "elephant": "大象", "bear": "熊",
    "zebra": "斑马", "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
    "handbag": "手提包", "tie": "领带", "suitcase": "行李箱", "frisbee": "飞盘",
    "skis": "滑雪板", "snowboard": "单板滑雪板", "sports ball": "球", "kite": "风筝",
    "baseball bat": "棒球棒", "baseball glove": "棒球手套", "skateboard": "滑板",
    "surfboard": "冲浪板", "tennis racket": "网球拍", "bottle": "瓶子", "wine glass": "酒杯",
    "cup": "杯子", "fork": "叉子", "knife": "刀", "spoon": "勺子", "bowl": "碗",
    "banana": "香蕉", "apple": "苹果", "sandwich": "三明治", "orange": "橙子",
    "broccoli": "西兰花", "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "披萨",
    "donut": "甜甜圈", "cake": "蛋糕", "chair": "椅子", "couch": "沙发",
    "potted plant": "盆栽", "bed": "床", "dining table": "餐桌", "toilet": "马桶",
    "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标", "remote": "遥控器",
    "keyboard": "键盘", "cell phone": "手机", "microwave": "微波炉", "oven": "烤箱",
    "toaster": "烤面包机", "sink": "水槽", "refrigerator": "冰箱", "book": "书",
    "clock": "时钟", "vase": "花瓶", "scissors": "剪刀", "teddy bear": "泰迪熊",
    "hair drier": "吹风机", "toothbrush": "牙刷",
}


def behaviour(name: str) -> str:
    return BEHAVIOURS.get(name, name)


def mood(name: str) -> str:
    return MOODS.get(name, name)


def mode(name: str) -> str:
    return MODES.get(name, name)


def guard(note: str) -> str:
    return GUARD.get(note, note)


def cls(name: str) -> str:
    return CLASSES.get(name, name)


def width(s: str) -> int:
    """Terminal columns: a CJK character takes two."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, cols: int) -> str:
    """Left-align `s` in `cols` terminal columns (str.ljust counts CJK as one)."""
    return s + " " * max(0, cols - width(s))
