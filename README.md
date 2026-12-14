# 阎无殇鱼塘 V35 · 原始实测版

**这是在自建八池鱼塘实机测试过的 V35 原版。** 代码基于 MaaPetit `v0.2.6-beta.6`。想看角色为什么朝这个位置抛竿，可以从 [单竿入口 `fish_once`](src/maapetit/agent/action/pond_fish.py#L892-L965) 开始。

[定位算法导读](POND8-V35.md) · [原始源码快照](https://github.com/Git-Oceam/MaaPetit/tree/145ac45ba4dc95dba29635fe4fcd9e1c23cfb9ab) · [对照上游看改动](https://github.com/Git-Oceam/MaaPetit/commit/145ac45ba4dc95dba29635fe4fcd9e1c23cfb9ab) · [46 个文件的校验清单](POND8-V35.sha256)

> [!IMPORTANT]
> [官方草稿 PR #605](https://github.com/architect9331/MaaPetit/pull/605) 仅提交了**通用适配版，未经游戏实机测试**。查看原版请留在本分支。PR 的 [Files changed](https://github.com/architect9331/MaaPetit/pull/605/files) 展示的是适配代码。

## 想看哪一段

| 问题 | 直接看代码 |
| --- | --- |
| 怎么分辨单鱼、鱼群和夜间反光？ | [补检鱼影](src/maapetit/agent/action/pond_shadow.py#L335-L368) · [停步后用两帧选鱼](src/maapetit/agent/action/pond_logic.py#L102-L163) |
| 鱼还在游，瞄准哪里？ | [估计游向和提前量](src/maapetit/agent/action/pond_aim.py#L33-L159) · [镜头转动后找回目标](src/maapetit/agent/action/pond_aim.py#L446-L503) |
| 草岸遮住了部分准星怎么办？ | [红圈与白色虚线弧定位](src/maapetit/agent/action/pond_fish.py#L93-L285) |
| 什么条件下松开鼠标？ | [按最新鱼影微调](src/maapetit/agent/action/pond_aim.py#L733-L856) · [重新确认白实线](src/maapetit/agent/coastal_vision.py#L4506-L4621) |

## 从鱼影到抛竿

例如，一条鱼连续向右游动，且前方仍有足够水面，程序会瞄在鱼身中心稍靠右的位置。如果两条鱼交叉，方向难以判断，就沿用当前鱼身中心。残缺的圆弧只能帮助找回准星，松手还要看白实线。

```mermaid
flowchart TD
    A["停步，连续两帧确认鱼影"] --> B{"游向可靠且前方水面充足？"}
    B -->|是| C["沿游向略微提前瞄准"]
    B -->|否| D["瞄准鱼身或鱼群中心"]
    C --> E{"检查准星"}
    D --> E
    E -->|红叉或白色虚线| F["调整落点，必要时重新找鱼"]
    E -->|被遮挡| G["用连续两帧残弧辅助定位"]
    G --> F
    F -->|仍可调整| E
    F -->|超时或无法到达| H["取消本次瞄准"]
    E -->|白实线| I{"用新画面复核落点"}
    I -->|需要微调| F
    I -->|确认命中| J["松手抛竿"]
```

## 复现原版

1. 本分支已包含定制源码，按[构建说明](BUILD.txt)使用对应版本的依赖即可。鱼影、岸线与抛竿控制模块需要配合使用。
2. 在「阎无殇鱼塘」任务选择[鱼身居中 + 落点复核（默认）](tasks/Pond8.json#L197-L236)，内部选项为 `pond`。
3. 角色手持鱼竿站在八池中央草地内圈，面朝沿岸前进方向，右侧临水。先用「只观察」核对岸线与鱼影，再试钓一竿。

原版实测环境为 Windows 11、1920×1080 窗口、150% 系统缩放。下方保留 MaaPetit 上游项目说明，其中的官方下载链接提供上游发行版。

---

<div align="center">

<img src="resource/icon.png" alt="MaaPetit" width="220" height="220" />

# MaaPetit

**简体中文** · [English](README.en.md)

一款《星布谷地》（Petit Planet）游戏小助手

[![版本](https://img.shields.io/github/v/release/architect9331/MaaPetit?include_prereleases&label=release&color=2f7d57)](https://github.com/architect9331/MaaPetit/releases)
[![Stars](https://img.shields.io/github/stars/architect9331/MaaPetit?color=d6a24a)](https://github.com/architect9331/MaaPetit/stargazers)
[![下载量](https://img.shields.io/github/downloads/architect9331/MaaPetit/total?color=4a9f76)](https://github.com/architect9331/MaaPetit/releases)
[![平台](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-237483)](https://github.com/architect9331/MaaPetit/releases)
[![QQ用户群](https://img.shields.io/badge/QQ用户群-1131051992%20%7C%201139251633%20%7C%201129074063%20%7C%201140330401-4c8bf5)](#交流与反馈)
[![许可](https://img.shields.io/badge/license-AGPL--3.0--only-54665e)](LICENSE)

基于图像识别与 MaaFramework 构建，覆盖《星布谷地》日常领奖、3D 自动寻路、多场景自动钓鱼、常驻探索辅助，以及农作物、花朵杂交、料理食谱、友邻、生物与星海六合一离线手册与规划工作台。

Powered by [MaaFramework](https://github.com/MaaXYZ/MaaFramework) & [MXU](https://github.com/MistEO/MXU)

[官网](https://maapetit.com) · [下载最新版](https://github.com/architect9331/MaaPetit/releases) · [文档中心](docs/zh-cn/README.md) · [使用手册](docs/zh-cn/manual/README.md) · [更新日志](CHANGELOG.md) · [开发文档](docs/zh-cn/develop/README.md)

</div>

## 下载与安装

前往 [Releases](https://github.com/architect9331/MaaPetit/releases) 下载 **Windows x64 运行包**（`MaaPetit-v*-win-x86_64.zip`），完整解压到普通目录后启动 `MaaPetit.exe`。

[已有 Mirror酱 CDK？前往 Mirror酱高速下载 →](https://mirrorchyan.com/zh/projects?rid=MaaPetit&source=maapetit_readme)

首次配置请看[快速开始与安装](docs/zh-cn/manual/quick-start.md)，按游戏比例选择 16:9 窗口或 16:10 全屏配置，并核对按键与任务预设。开启了系统 HDR 的设备无需手动关闭 HDR，客户端默认通过 Windows WGC FP16 采集与 GPU 色调映射自动还原色彩（详见[连接、画面与 HDR](docs/zh-cn/manual/connection.md)）。软件内置 Mirror酱 与 GitHub（含自定义镜像站）在线增量更新。

## 功能一览

- 📅 **日常与福利**：按模块执行飞件箱、活动中心签到与领奖、络米足迹手册、万象收藏、星空街市每日交游与兑换码兑换；支持游戏自动启停，纯界面领奖任务可在后台借用鼠标完成。
- 🗺️ **3D 自动寻路**：开启地图信标自动奔跑、跳过低矮障碍并绕上栈桥台阶，可找艾莎莎尼传送至星空街市，或前往任意指定友邻身边。
- 🎣 **多场景自动钓鱼**：
  - **海岸巡逻**：离线 AI 识别全天候海域、木码头与普通/金边鱼影（兼容浅滩、黄昏、暗夜与 HDR），开阔岸线自动奔跑巡逻并贴边绕过木码头，支持按全部 / 金边优先 / 仅金边筛选鱼影、自动追踪瞄准抛竿收线、遇礁石尽头平滑转镜掉头，偏入内陆时自动开大地图定位返海。
  - **星空街市绕桥**：围绕街市拱桥四个桥角按 H 形路线往返巡航，内置运河专属识鱼、抢鱼回避与浮漂防游走实时收竿。
  - **鱼塘自动钓鱼**：沿鱼塘或内陆湖岸边铺设的白线巡逻，发现鱼影后自动靠岸抛竿，支持闭环和折返路线。
- 🧭 **常驻辅助与自动做菜**：支持全局快捷键（默认 `F9`）或鼠标侧键随手启停，内置自动对话（默认避开友邻功能菜单）、自动拾取（常规拾取、成熟作物采摘与雪球三项独立开关，支持自定义黑白名单）、自动提竿、自动吃食物、自动跳跃、自动疾跑、自动赶海、自动捕虫、星空街市自动节奏挑战、辅助做菜、足迹手册与万象收藏自动领取共 12 项常驻辅助；另设「自动做菜」独立任务，支持按蓝色/紫色/金色及以下自选食材品质范围，灶台连续烹饪并自动处理高品质确认弹窗。
- 🌱 **农作物与堆肥规划工作台**：收录 17 种作物与 68 种焕彩果王（含 17 种稀有材质）的九宫格诱变速查与 5 档保底计数、肥料桶隐藏 N-P-K 凑档及溢出计算器、格连菜市 12:00 / 20:00 行情与串门分配试算，以及 153 种果实图鉴与 1~12 级种植升级路线。
- 🌸 **花朵杂交工作台**：覆盖常驻、星海与赛季共 14 个花系 93 色，提供多代配方反查、空间与数量双约束排阵计算器（支持 4~300 株上限、地形涂抹、严格防串色与次日产出期望估算）及本地收集进度记录。
- 🍳 **料理食谱工作台**：收录全部 165 道料理（简单菜 44 / 招牌菜 43 / 宴客菜 32 / 自由烹饪 9 / 秘制菜 25 / 奇迹盛宴 8 / 神秘料理 4），支持按分类、厨具、品质、恢复力气、基础售价与 8 类 Buff 触发概率多维速查、宽屏双栏手头食材反查与图鉴收集统计。
- 📚 **友邻、生物与星海离线手册**：收录 10 位友邻、317 种生物与 45 座星屿图文详情，提供交互式星图检索、跨手册条目直达与本地收集进度记录。
- ⏱️ **状态看板、渔获日报与多主题**：提供中英双语全量适配界面、服务器时区 06:00 日切与格连菜市刷价倒计时、按游戏日汇总的运行统计与紫/金/焕彩渔获日报、浅色/深色模式与 8 套内置强调色，以及定时执行、局域网 Web 远程面板与运行结果 Webhook 推送。

![MaaPetit 主界面：日常任务、快捷工作台、常驻辅助与运行日志](docs/images/overview-light.png)

<details>
<summary>🎣 看看自动钓鱼与常驻辅助</summary>

![海岸巡逻自动钓鱼：鱼影目标策略、自动吃食物与渔获统计](docs/images/fishing-coastal.png)

![常驻辅助：探索与生活辅助开关，支持快捷键一键启停](docs/images/resident-assist.png)

</details>

<details>
<summary>🌱 看看农作物与堆肥规划工作台</summary>

![农作物工作台：17 种作物与 68 种焕彩果王九宫格诱变速查与保底计数](docs/images/crop-workbench.png)

![肥料桶 N-P-K 计算器：隐藏配比与推荐凑档方案一键填入](docs/images/crop-fertilizer.png)

</details>

<details>
<summary>🌸 看看花朵杂交工作台</summary>

![花朵杂交工作台：空间与数量双约束排阵计算器](docs/images/flower-workbench.png)

</details>

<details>
<summary>🍳 看看料理食谱工作台（全量 165 道）</summary>

![料理食谱工作台：全 165 道料理分类计数、Buff 触发概率与碎钱售价速查](docs/images/cooking-workbench.png)

![手头食材反查：宽屏双栏勾选食材，右侧实时展示立即可做与差 1 种食材料理](docs/images/cooking-pantry.png)

</details>

<details>
<summary>🌙 看看深色主题与多套配色</summary>

![深色主题主界面](docs/images/overview-dark.png)

![外观设置：多语言、昼夜主题与 8 套内置强调色](docs/images/settings-appearance.png)

</details>

## 文档导航

在线阅读可访问 [maapetit.com/docs/](https://maapetit.com/docs/)，仓库内完整文档位于 [`docs/`](docs/README.md)：

- **使用文档**：[手册导览](docs/zh-cn/manual/README.md) · [快速开始](docs/zh-cn/manual/quick-start.md) · [连接与 HDR](docs/zh-cn/manual/connection.md) · [日常与寻路](docs/zh-cn/manual/features/daily.md) · [自动钓鱼](docs/zh-cn/manual/features/fishing.md) · [自动做菜](docs/zh-cn/manual/features/cooking.md) · [常驻辅助](docs/zh-cn/manual/features/resident-assist.md) · [规划工作台](docs/zh-cn/manual/features/workbenches.md) · [设置与更新](docs/zh-cn/manual/settings.md) · [AI 助手](docs/zh-cn/manual/ai-assistant.md) · [常见问题](docs/zh-cn/manual/faq.md)
- **协议规范**：[协议总览](docs/zh-cn/protocol/README.md)（`interface.json` 任务配置、Pipeline 节点与模型约定、本地 stdio MCP 工具协议）
- **开发文档**：[开发者导览](docs/zh-cn/develop/README.md) · [系统架构](docs/zh-cn/develop/architecture.md) · [本地构建与打包](docs/zh-cn/develop/build.md)

## 参与开发

欢迎提交代码、分享实机截图与使用反馈。环境准备与构建流程见[本地构建与打包](docs/zh-cn/develop/build.md)，客户端与 Python Agent 协作方式见[系统架构](docs/zh-cn/develop/architecture.md)。

## 交流与反馈

- 💬 **用户 QQ 群**：**1131051992**（1 群） / **1139251633**（2 群） / **1129074063**（3 群） / **1140330401**（4 群）  
  日常使用问题、功能建议、实机截图反馈与闲聊交流，加入其中任意一个即可。
- 👨‍💻 **开发 QQ 群**：**1136899996**  
  仅用于技术讨论、代码贡献与开发调试，日常使用问题请前往用户群。

也可以直接提交 [GitHub Issue](https://github.com/architect9331/MaaPetit/issues) 反馈问题或建议。

如果 MaaPetit 帮你省下了时间，欢迎点个 [⭐ Star](https://github.com/architect9331/MaaPetit) 支持我们。

## 致谢

- [MaaFramework](https://github.com/MaaXYZ/MaaFramework)：自动化框架。
- [MXU](https://github.com/MistEO/MXU)：桌面客户端基础。
- [Mirror酱](https://mirrorchyan.com/zh/projects?rid=MaaPetit&source=maapetit_readme)：高速下载与更新分发。
- [XXB](https://github.com/mywen35-beep/XXB)：钓鱼咬钩图标与红线张力检测思路参考。
- [MaaCommonAssets](https://github.com/MaaXYZ/MaaCommonAssets) / [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：OCR 模型。

感谢参与开发、反馈问题和分享实机样本的朋友。

<a href="https://github.com/architect9331/MaaPetit/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=architect9331/MaaPetit" alt="Contributors" />
</a>

## Star History

<a href="https://www.star-history.com/#architect9331/MaaPetit&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=architect9331/MaaPetit&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=architect9331/MaaPetit&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=architect9331/MaaPetit&type=Date" />
 </picture>
</a>

## 开源许可

本项目代码采用 **[AGPL-3.0-only](LICENSE)**。第三方组件及素材的许可与来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [licenses/](licenses/)。
