# 科研机器学习平台 V4.2.0（Windows + macOS 纯 ML 通用版）

> 由双核科研平台独立拆分而来的**纯血科研机器学习平台**（彻底移除 CAE 仿真依赖与个人历史数据），支持 **Windows 10/11（x64 / ARM64）** 与 **macOS 12+（Apple Silicon M1–M4 / Intel）**。对方电脑**无需预装 Python、无需配置环境变量、Mac 无需安装 Homebrew/Xcode**。

---

## 一、直接下载（推荐）

请前往右侧 **[Releases → v4.2.0](../../releases/tag/v4.2.0)** 直接下载打包好的通用压缩包：

| 版本 | 文件名 | 大小 | 适用场景 | SHA-256 |
| --- | --- | --- | --- | --- |
| **Windows 全离线 + Mac 通用版**（主力推荐） | `SciML-Platform-V4.2.0-WinOffline-MacUniversal.zip` | **414.3 MB** | Windows 完全无需联网、解压即用；Mac 首次运行自动配置独立环境 | `BA2F52897959AB4DB9EC1F875858273537A3C1111DD0B07752275AAF907598F4` |
| **Windows + Mac 轻量通用版** | `SciML-Platform-V4.2.0-Win-Mac-Lite.zip` | **71.4 MB** | 体积小下载快；Win 与 Mac 首次启动均自动通过内置 `uv` 引擎联网配好环境（约 1–2 分钟），之后离线秒开 | `5A8EB80CFD9A6D63E1DA75B7FD493A11194D60DDC81660556578F6B617ED0958` |

> **说明**：两个版本的功能 **100% 一致**，仅区别在于是否预置了 Windows x64 便携 Python 运行库。
> 本仓库为 **Private（私有仓库）**，如同事/同学无法打开下载链接，请仓库管理员在 **Settings → Collaborators → Add people** 中添加对方的 GitHub 账号。

---

## 二、解压与启动步骤（2 步即用）

务必先把 ZIP **完整解压**到普通文件夹（支持中文路径），不要在压缩软件预览窗口中直接双击运行。

### Windows 电脑
1. 双击 `01_Windows_启动平台.bat`（自动打开加载页并进入浏览器工作台，无黑框常驻）。
2. （可选）双击 `02_Windows_创建桌面图标.bat`，生成桌面快捷方式与开始菜单入口。
3. 停止服务：双击 `03_Windows_停止平台.bat`。

### Mac（苹果电脑）
1. 在访达（Finder）中双击 ZIP 解压（建议放在「文稿」或「应用程序」目录）。
2. 首次启动请**按住 Control 键点按（或鼠标右键点击）** `01_Mac_启动平台.command` → 选择 **「打开」**（仅首次需要绕过苹果 Gatekeeper 安全提示；脚本会自动清除隔离标记，并自动配置内置 `libomp.dylib` 无需 Homebrew）。
3. （推荐）运行一次 `02_Mac_创建桌面应用.command`，即可在桌面生成带高清图标的原生应用 **`科研机器学习平台.app`**，以后直接双击图标无终端窗口静默启动。
4. 停止服务：运行 `03_Mac_停止平台.command`。

### 可选：安装扩展表格大模型
默认核心包已包含 XGBoost / LightGBM / CatBoost / NGBoost / EBM / 高斯过程 / 随机森林 / PLS / SVR+ 等 **15 种核心模型**。如需额外使用 **TabPFN v2 / TabICLv2 / RealMLP / TabM / PINN**，联网后运行：
- Windows：`04_Windows_可选安装扩展大模型.bat`
- macOS：`04_Mac_可选安装扩展大模型.command`

---

## 三、核心功能

- **数据体检与智能建模**：支持 Excel / CSV 拖放导入与粘贴（Mac 额外支持 Apple Vision 参数表截图本地 OCR 识别），内置自动数据医生（单位/边界/异常值/缺失/重复/泄漏检查）与严格按独立批次/文献分组交叉验证。
- **八道可靠门与论文交付**：R1–R8 自动化门控检验（泄漏、基线、区间覆盖、残差一致性、稳定性、物理约束、可复现性），输出 A/B/C/D 可信度结论卡、置换重要性、SHAP 归因及 Nature 风格论文图表包。
- **适用域内逆向多目标 Pareto 优化**：严格限制在训练数据覆盖域内寻优并导出实验任务单。
- **热喷涂领域模板与三维颗粒演化**：内置通用科研（Generic）及热喷涂模板（DAPJet / APS / Cascade / 多文献），内置 19 种标准喷涂粉末与 10 种送丝丝材物性库，支持受热、潜热熔化、飞行加速与撞击铺展三维实时交互演化。
- **纯本地隐私与可追溯账本**：仅监听 `127.0.0.1`（端口 8501 被占用时自动顺延至 8506–8535），所有数据与模型保存在本地 `ledger/`、`data/datasets/` 与 `runs/` 中，绝不上传云端。

---

## 四、仓库结构

```text
├── src/                      # 机器学习内核、物理约束、模型库、Streamlit 前端与后台 Worker
├── config/                   # 策略阈值、5 套领域模板、物理规则与论文绘图预设
├── data/
│   ├── acceptance/           # 合成验收数据集
│   ├── demo/                 # 示例数据
│   └── template/             # 标准数据录入模板
├── docs/                     # 使用手册与架构规范（含 V3.1 使用说明书 PDF）
├── scripts/                  # 跨平台启动器、预检清单、备份与 macOS/Windows 引导脚本
├── assets/                   # 图标与启动加载页
├── 01–04_Windows_*.bat       # Windows 一键入口
├── 01–04_Mac_*.command       # macOS 一键入口
└── 使用说明_Win与Mac通用_请先看我.txt
```

更多详细教程见包内 [使用说明_Win与Mac通用_请先看我.txt](使用说明_Win与Mac通用_请先看我.txt) 与 `docs/科研机器学习平台_V3.1_使用说明书.pdf`。
