# -*- coding: utf-8 -*-
"""V3 无头内核（规范第 2 节）。

约束（由 tests/core/test_no_streamlit.py 强制）：
- 不导入 streamlit，不读写界面状态；
- 不调用 joblib.load / pickle.load / pd.read_pickle（模型只经签名 .mlpkg 加载）；
- 不在运行期替换任何模块的函数或全局变量；学习器、单调约束、种子一律显式传参；
- 所有阈值来自 config/policy.yaml，所有随机性来自运行主种子（numpy SeedSequence 派生）。
"""
CORE_VERSION = "4.2.1"
