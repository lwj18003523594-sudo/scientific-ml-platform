# 扩展点（规范第 13.7 节）

| 扩展点 | 加什么 | 怎么加 | 配套测试 |
|---|---|---|---|
| 模型插件 | 新算法、新基础模型 | `plugins/models/<id>/plugin.py`（`python -m scripts.mlp new-plugin --type model --id <id>` 生成） | 脚手架自带 `test_<id>.py`；`mlp models sync` 跑准入自检与影子对比 |
| 数据导入器 | 仪器导出格式 | `plugins/importers/<id>/`：实现 `read(path) -> pandas.DataFrame`，列名映射到领域 schema | 用该仪器的样例文件写一个读取测试 |
| 领域模板 | 新课题、新材料体系 | `config/domains/<id>.yaml`（pydantic 校验，错误指到文件与行号） | `tests/core/test_backend.py::test_b7_*` 同款 |
| 图式 | 新论文图 | `plugins/figures/<id>/`：函数签名同 `src/paper_v3.py` 中的 `fig_*`，须过 S8 样式自检 | 检查 `s8.passed` |
| 出图预设 | 新期刊规范 | `config/figure_presets/<id>.yaml` | `test_c1_presets` 同款 |
| 界面语言包 | 新语言 | `src/ui/locales/<lang>.yaml` | 缺失的键自动回退中文 |
| 阈值与规划规则 | 样本分级、门阈值、候选规划 | `config/policy.yaml`（每次修改生成新政策版本号） | 全量测试 |

插件声明（第 9.5 节准入清单）：`weights_license`、`requires_login`、`network`（正式池必须 False）、`stores_training_data`、
`complexity_tier`、`min_groups`、`search_space`（≤ 20 组）、`cost_hint`。不在表中的改动视为内核改动，需要跑完整测试。
