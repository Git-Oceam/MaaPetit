# 阎无殇鱼塘（Pond8）V35 原始实测版

本分支保留了在自建八池鱼塘中实机运行的原始实现，基于 [MaaPetit v0.2.6-beta.6](https://github.com/architect9331/MaaPetit/tree/065f35c6f3b6cb6c84cffa65d2f37b6a9ce92cec)。想查看抛竿定位，可以从 [fish_once 的接入点](src/maapetit/agent/action/pond_fish.py#L892-L965) 开始，再看 [PondAim 的松手前复核](src/maapetit/agent/action/pond_aim.py#L733-L856)。

[原始源码提交](https://github.com/Git-Oceam/MaaPetit/commit/145ac45ba4dc95dba29635fe4fcd9e1c23cfb9ab)里的代码与 V35 双开关版所附的定制源码一致，未加入后来的转角走位调整或通用适配。本页与校验清单在后续单独提交。

## 从鱼影到落点

| 环节 | 代码入口 | 主要判断 |
| --- | --- | --- |
| 单鱼与鱼群 | [pond_shadow.py](src/maapetit/agent/action/pond_shadow.py#L239-L368) | 将同帧颜色和轮廓候选与模型鱼影合并，夜间排除反光。对被白圈遮住的鱼群谨慎调整中心。 |
| 停步选鱼 | [pond_logic.py](src/maapetit/agent/action/pond_logic.py#L102-L163) | 两帧确认后选鱼。前一帧附近只有一个匹配的同类、同品质目标时才给出方向提示。 |
| 按键前复核 | [pond_fish.py](src/maapetit/agent/action/pond_fish.py#L819-L872) · [pond_aim.py](src/maapetit/agent/action/pond_aim.py#L236-L294) | 按键前复查鱼身中心。两段位移方向一致且目标周围有足够水面时，将小幅提前量并入第一次移动。 |
| 准星被遮挡 | [pond_fish.py](src/maapetit/agent/action/pond_fish.py#L93-L287) | 在瞄准界面检查红色残圈和白色虚线弧。连续两帧的位置吻合后，只能补充不可抛或未命中的位置。 |
| 进入瞄准视角 | [pond_aim.py](src/maapetit/agent/action/pond_aim.py#L410-L503) | 重新跟踪当前鱼影。切换镜头会带来整体位移，位置接近的另一条鱼可能干扰匹配。 |
| 松手前确认 | [coastal_vision.py](src/maapetit/agent/coastal_vision.py#L4506-L4621) · [pond_aim.py](src/maapetit/agent/action/pond_aim.py#L733-L856) | 根据新画面判断是否需要收心微调。修正后重新确认白实线，补出的残弧不能直接触发抛竿。 |

### 为什么以鱼身中心为准

单帧轮廓容易受水面反光、重叠和遮挡影响。V35 从实际观察到的鱼身或鱼群中心出发，通过位移估计游向，不强制判定鱼头。遇到交叉、急转、形状突变或前后帧不连贯时，放弃这次提前量。

[速度估计和背景检查](src/maapetit/agent/action/pond_aim.py#L33-L159)使用 1280×720 归一化坐标。在松手复核阶段，两帧清晰单鱼允许的提前量上限为 6 像素，三帧运动方向一致时为 12 像素。鱼群上限分别为 5 和 8 像素。实际值还受目标尺寸、速度、位移、镜头漂移和岸边水面限制。这些是鱼影中心的预测偏移上限，鼠标实际移动量还要经过原有倍率换算。

### 如何复查接入方式

- [任务选项](tasks/Pond8.json#L197-L236)中原始策略的内部值为 `pond`，显示为「鱼身居中 + 落点复核（默认）」。
- [动作注册](src/maapetit/agent/main.py)、[任务节点](resource/pipeline/pond8.json)和 [PondPatrol](src/maapetit/agent/action/pond8.py#L54) 负责进入八池流程。巡岸与转角判断依赖中央草地、右侧临水的站位。
- [aim_and_cast_reticle](src/maapetit/agent/coastal_vision.py#L4780) 与 `PondAim` 配合完成闭环瞄准。单独复制一个文件会缺少鱼影检测、岸线和控制器等依赖。
- [BUILD.txt](BUILD.txt) 为原包附带的构建说明。本分支已经把定制源码放到对应版本的上游目录。定制的任务清单、悬浮窗与统计代码一并保留，方便核对当时的运行环境。

## 验证范围与文件校验

原始版本在 Windows 11、1920×1080 的 16:9 游戏窗口、150% 系统缩放下做过自建八池实机测试。HDR 状态未记录。该验证仅适用于原始八池流程，未覆盖官方海岸和鱼塘路线中的通用适配版，也未验证全部天气和显示比例。

[SHA-256 清单](POND8-V35.sha256)覆盖定制源码包中的 46 个文件。其中 1 个文件与基线相同，4 个文件以 Git 属性保留原始 CRLF 换行。其余上游文件沿用基线。这里仅提供源码及配套说明，不含个人配置、运行账本、游戏画面或安装程序。

项目许可见 [LICENSE](LICENSE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。
