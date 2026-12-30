<div align="center">

<img src="static/icons/icon-192.png" width="76" height="76" alt="OwnLens 图标" />

# OwnLens

**装在自己电脑里的照片与视频搜索库。不用先打标签、不用传上云端，想到什么画面直接搜出来。**

[![许可：Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![测试](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml/badge.svg)](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml)
![桌面与浏览器皆可用](https://img.shields.io/badge/runs%20on-Desktop%20%26%20Browser-0078d6.svg)
![免复杂配置](https://img.shields.io/badge/setup-zero%20config-3776ab.svg)
![100% 本地 · 零云端](https://img.shields.io/badge/privacy-100%25%20local%20%C2%B7%20zero%20cloud-2ea44f.svg)

<h3>
  <a href="https://github.com/fine-drizzle/ownlens/releases">⬇ 下载发布版本（.exe ／ 便携免安装 .zip）</a> · <a href="#快速开始">macOS / Linux 启动方式</a>
</h3>

[English](README.md) · [繁體中文](README.zh-TW.md) · **简体中文** · [日本語](README.ja.md)

</div>

<br />

[![观看 OwnLens 18 秒功能简介动画](docs/media/ownlens-preview.gif)](docs/media/ownlens.mp4)

<sub>点击动画观看 1080p MP4 完整版 · 18 秒无声快速导览</sub>

---

## 为什么会有 OwnLens？

硬盘里的照片、截图和视频一多，文件名基本都是 `IMG_4821.jpg` 或 `VID_20240812.mp4`。云端相册得把私人收藏上传到别人服务器，普通看图软件又只能搜文件名和日期。

OwnLens 把整套搜索搬回你自己的电脑，完全离线运行。选好文件夹就能直接用，不会改动、也不会上传你原本的任何文件。

| 你会在意的事 | OwnLens | 云端相册 | 普通看图软件 |
|---|---|---|---|
| **完全留在自己硬盘** | ✅ 离线、零云端 | ❌ 必须上传 | ✅ 本地 |
| **直接描述画面搜索** | ✅ 中英日通吃 | ✅ 云端处理 | ❌ 只能搜文件名 |
| **收藏与搜索视频时刻** | ✅ 直达秒数；按名称或画面搜 | ⚠️ 仅粗略片段 | ❌ |
| **视频暂停任意秒数即搜相似** | ✅ 任意时间点直接找 | ❌ | ❌ |
| **姿势、衣着、场景与多图组合** | ✅ 最多混搭 5 张参考图 | ❌ | ❌ |
| **多条件筛选＋可选裸露搜索** | ✅ 安全模式、裸露、人物、日期、标签 | ❌ | ❌ 仅基础字段 |
| **智能相册＋AI 自动建议加入** | ✅ 规则自动收录＆推荐可加入媒体 | ⚠️ 仅基础自动相册 | ❌ 全靠手动 |
| **自定义标签自动学习分类** | ✅ 标几张正反例自动排全库 | ❌ | ❌ 手动打标 |

---

## 可以做到什么

### 1. 描述画面就能搜、收藏精彩时刻，还能搜索大量时刻收藏

想到什么直接打字（中、英、日皆可），不用提前改文件名或打标签；打开可选的图中文字搜索后，截图、PPT 与票据里的字也能翻出来。

视频搜索会**直接跳到命中的那一秒**。喜欢的画面可以一键收藏（也能存成循环片段、编成重播清单），下次点开直接从那里接着看。就算存了几百、上千个时刻收藏，照样能用**名称**或**直接描述画面**快速找出来。

![视频暂停收藏时刻并即时搜索相似媒体示意图](docs/media/ui-moments-instant-search-zh-TW.webp)

[详细用法：视频播放、时刻收藏与即时找相似（EN）](docs/VIDEO-AND-MOMENTS.md) · [繁中](docs/zh-TW/VIDEO-AND-MOMENTS.md)

---

### 2. 视频任意秒数即时找相似，加上姿势、衣着、场景与多图组合

在视频的**任意时间点**停下来，立刻就能找相似画面；也能直接拖入本地外部图片以图搜图，不用先导入图库。

除了“整张像”，还能单独指定搜**姿势**、**衣着**、**场景**（自动排除人物）或**人物**——甚至混搭最多 5 张图，比如拿 A 的姿势、配 B 的背景、再套 C 的穿搭，或锁定姿势只换背景。

![多图拆轴组合搜索示意图：混搭姿势、场景与衣着找出交集结果](docs/media/ui-similarity-compose-zh-TW.webp)

[详细用法：相似度搜索、姿势、衣着与多图组合（EN）](docs/SIMILARITY-AND-COMPOSITION.md) · [繁中](docs/zh-TW/SIMILARITY-AND-COMPOSITION.md)

---

### 3. 多种筛选条件、可选裸露搜索与自动学习标签

在同一个面板自由叠加**人物**、**画面人数**（`1` / `2` / `3+`）、**日期**、**目录**、**相册**、**媒体类型**（含只搜时刻收藏），并随时存成常用组合。

打开可选的**裸露搜索**后，旁边有人时一键切到“只看安全”，也能直接筛选“无露点／有露点／全裸”。自定义标签只要标几张“是”和“不是”，就会自动替整座图库分类排序。

![整合筛选面板示意图：人物、人数、主动学习标签、安全模式与智能相册](docs/media/ui-powerful-filters-zh-TW.webp)

[详细用法：搜索、整合筛选与裸露过滤（EN）](docs/SEARCH-AND-FILTERS.md) · [繁中](docs/zh-TW/SEARCH-AND-FILTERS.md)

---

### 4. 智能相册自动收录，手动相册还会自动建议可加入媒体

把筛选条件存成**智能相册**，以后新放入的照片和视频只要符合就会自动收进来。普通**手动相册**攒够内容后，还会**自动建议图库里其他风格相近、还没加进来的照片和视频**，一键加入、跳过或标为不适合，越用越懂你。

![智能相册自动收录与手动相册自动建议加入两张媒体示意图](docs/media/ui-smart-albums-suggest-zh-TW.webp)

[详细用法：智能相册、相册推荐与自定义标签（EN）](docs/ALBUMS-AND-TAGS.md) · [繁中](docs/zh-TW/ALBUMS-AND-TAGS.md)

---

### 5. 安心离线、不碰原文件，手机也能在家连进来看

所有索引与缩略图都独立存放，原文件绝不被修改；内置重复文件检查、30 天可恢复回收站、系统托盘常驻与一键秒锁。同一 Wi-Fi 下扫码即可用手机浏览整座图库，界面支持简中、繁中、英文与日文。

[详细用法：隐私、桌面快捷与进阶设置（EN）](docs/PRIVACY-AND-SETUP.md) · [繁中](docs/zh-TW/PRIVACY-AND-SETUP.md)

---

## 使用文档

想查看快捷键、操作步骤或进阶设置，请访问 **[文档总览](docs/README.md)**（提供 English 与 [繁體中文](docs/zh-TW/README.md)）：

| 指南 | 内容 |
| --- | --- |
| [视频播放、时刻收藏与即时找相似](docs/VIDEO-AND-MOMENTS.md) · [繁中](docs/zh-TW/VIDEO-AND-MOMENTS.md) | 收藏单帧／片段、搜索大量时刻收藏、任意秒数找相似与快捷键 |
| [相似度搜索、姿势、衣着与多图组合](docs/SIMILARITY-AND-COMPOSITION.md) · [繁中](docs/zh-TW/SIMILARITY-AND-COMPOSITION.md) | 以图搜图、姿势／衣着／场景／人物、5 槽混搭与视觉地图 |
| [搜索、整合筛选与裸露过滤](docs/SEARCH-AND-FILTERS.md) · [繁中](docs/zh-TW/SEARCH-AND-FILTERS.md) | 语义与图中文字搜索、人物人数、日期条、裸露与安全模式 |
| [智能相册、相册推荐与自定义标签](docs/ALBUMS-AND-TAGS.md) · [繁中](docs/zh-TW/ALBUMS-AND-TAGS.md) | 智能相册、自动建议加入媒体、自定义标签、重复检查与回收站 |
| [隐私、桌面快捷与进阶设置](docs/PRIVACY-AND-SETUP.md) · [繁中](docs/zh-TW/PRIVACY-AND-SETUP.md) | 离线隐私、秒锁、手机 Wi-Fi 访问、可选功能与备份迁移 |
| [Troubleshooting](docs/TROUBLESHOOTING.md) · [Architecture](docs/ARCHITECTURE.md) · [Model Licenses](docs/MODEL-LICENSES.md) | 系统诊断、离线模型包、系统架构与模型许可 |

---

## 快速开始

预留约 3～5 GB 磁盘空间存放运行环境与缩略图。有 NVIDIA 显卡会自动加速，**纯 CPU 笔记本也能流畅使用。**

### 方式一：现成打包版（Windows 免配置）
1. 前往 [Releases](https://github.com/fine-drizzle/ownlens/releases) 下载 **`OwnLens-Setup-<version>.exe`** 或便携版 **`OwnLens-Portable-<version>.zip`**。
2. 运行安装（或解压）后打开 **OwnLens**。
3. 设置登录密码、勾选需要的功能与媒体文件夹即可开始使用。

### 方式二：从源码运行（macOS、Linux 或任何含 Python 3.12 的系统）
```bash
git clone https://github.com/fine-drizzle/ownlens.git
cd ownlens
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8010
```
然后用任意浏览器打开 `http://127.0.0.1:8010` 即可。*（建议安装 `ffmpeg` 以支持视频播放与抽帧；macOS／Linux 一键打包版已列入后续计划。）*

<details>
<summary>首次启动下载、SmartScreen 提示、手机连接、更新与备份</summary>

- **首次启动：** 现成安装版首次打开会自动下载独立运行环境（约 3～5 GB），此后启动只需几秒。
- **SmartScreen 提示：** Windows 打包文件尚未购买商业签名，首次运行若弹出提示点击“更多信息 › 仍要运行”即可；每次发布均附 `.sha256` 校验文件。
- **端口自动避让：** 若 `8010` 被占用，启动器会自动切换下一个可用端口。
- **离线电脑：** 进阶功能仅在你开启时按需下载所需文件，设置页支持切换镜像站与离线打包（见 [Troubleshooting](docs/TROUBLESHOOTING.md#model-downloads)）。
- **手机同 Wi-Fi 浏览：** 打开 **设置 › 常规 › 手机与局域网连接**（免重启），扫码访问 `http://ownlens.local:8010`。防火墙请只勾选**专用网络**。
- **更新与备份：** 关闭后覆盖新版即可；数据全部在 `data/` 内，复制该文件夹即可备份或迁移电脑。卸载时会特意保留 `data/` 和 `logs/`。

</details>

---

## 隐私原则与安全防护

- **默认仅限本地、零遥测：** 默认只绑定 `127.0.0.1`，不做自动更新请求或使用统计。
- **强制未成年人安全防护：** 仅供合法、经同意且由成年人拥有的个人收藏；索引时自动检查并拦截疑似未成年人影像。
- **敏感功能默认关闭：** 人脸聚类与裸露筛选默认均为关闭，须手动在设置中开启才会下载。
- **反馈问题提醒：** 提交 Issue 请勿附上私人或露骨图片，可从 **设置 › 高级 › 系统诊断** 复制纯文本报告。

---

## 后续开发计划（Roadmap）

- [ ] **macOS（Apple Silicon）与 Linux** 一键启动与安装包
- [ ] **Winget 与 Scoop** 一行命令安装
- [ ] **Windows 代码签名证书**
- [ ] **可选 Docker 镜像**（方便部署在 NAS 或家庭服务器）

欢迎前往 [Issues](https://github.com/fine-drizzle/ownlens/issues) 提建议或投票。

---

## 技术细节与模型许可

本代码仓库**不包含任何 AI 模型权重文件**。各模型权重仅在你启用对应功能时按需下载到本地，使用时须遵守上游模型的许可协议。完整下载地址与 SHA-256 指纹见 [`docs/MODEL-LICENSES.md`](docs/MODEL-LICENSES.md)。

| 底层模型 | 负责功能 | 许可协议 | 默认状态 |
|---|---|---|---|
| SigLIP2 / OpenCLIP / DINOv2 | 多语言自然语义搜索、视觉相似比对 | Apache-2.0 / MIT | 开启 |
| RTMPose + YOLOX (MMPose) | 人体姿势估计与姿势相似轴 | Apache-2.0（YOLOX 检测器训练自非商用 Human-Art） | 开启 |
| SigLIP2 年龄分类器、YuNet | 强制未成年人安全防护检查 | Apache-2.0 / MIT | 始终开启 |
| SAM 2.1 | 人物轮廓分割与排除人物的纯场景比对 | Apache-2.0 | 关闭 |
| PP-OCRv6 | 图片与截图内的中日英文字识别 | Apache-2.0 | 关闭 |
| InsightFace `buffalo_l` | 人脸聚类与跨媒体人物筛选 | **仅限非商业研究用途** | 关闭 |
| NudeNet 640m | 可选的场合安全／裸露程度过滤 | **AGPL-3.0** | 关闭 |

<details>
<summary>系统架构与启动环境变量（点击展开）</summary>

- **后端：** FastAPI（`app/`）、SQLite 存储元数据与标签、NumPy `float32` 向量检索、每标签独立训练的 scikit-learn 逻辑回归分类器与后台任务队列。
- **前端：** 原生 React + [htm](https://github.com/developit/htm)，无构建步骤，静态资源均内置于 `static/vendor/`。
- **推理引擎：** PyTorch 与 ONNX Runtime（自动适配 CPU 或 CUDA），非 Hugging Face Hub 来源均经过 SHA-256 校验。

更多细节请参阅 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、[姿势相似文档](docs/POSE-SIMILARITY.md)、[多语言说明](docs/I18N.md) 与[文档索引](docs/README.md)。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `LIS_DATA_DIR` | `./data` | 数据库、缩略图与模型缓存存放目录 |
| `LIS_CLIP_MODEL` | `ViT-B-16-SigLIP2` | 初始语义搜索模型架构 |
| `LIS_CLIP_PRETRAINED` | `webli` | 初始语义搜索权重标签 |
| `LIS_VISUAL_MODEL` | `dinov2-base` | 初始视觉相似模型 |

</details>

---

## 贡献与开源协议

- **诊断与排查：** **设置 › 高级 › 系统诊断** 或 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)。
- **参与贡献：** 请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与[行为准则](CODE_OF_CONDUCT.md)。
- **安全反馈：** 请按 [SECURITY.md](SECURITY.md) 私下报告。
- **开源许可：** Apache-2.0，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
