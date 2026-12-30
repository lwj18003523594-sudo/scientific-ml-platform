# -*- coding: utf-8 -*-
"""模型插件目录：每个 .py 文件登记一个或一组模型（见 tabpfn_model.py 示例）。

新增模型的步骤：
1. 复制 tabpfn_model.py 为新文件（文件名即插件名，不以下划线开头）；
2. 写模块级工厂函数 make_reg(seed) / make_clf(seed)，返回未拟合的 scikit-learn 风格估计器；
3. 调用 register(ModelSpec(...))，填写 requires（依赖包）、样本上限、说明与参考文献；
4. 重启平台：通用工作区训练页与喷涂模板的学习器预设即可选用；
5. 运行 scripts/model_zoo_test.py 检查新模型能训练、保存、在新进程中加载并预测。
"""
