# -*- coding: utf-8 -*-
"""V2.1 页面拆分与页面级错误隔离回归（SYNTHETIC：演示数据，仅验证软件行为）

覆盖：
  1. app.py 保持精简（< 1500 行），八个页面各在 src/spray_pages/ 一个文件；
  2. 静态检查：每个页面用到的 app 级名称都在 _NEEDS 中（以后改页面忘了登记会在这里报出），
     _NEEDS 中的名称在 app.py 确实存在（无拼写错误）；
  3. 错误隔离：人为让「④ 工艺预测」页抛出异常——平台不崩溃，该页显示错误说明，
     其后的页面（⑤–⑧）照常渲染；错误写入日志；
  4. Streamlit 流程控制（st.stop / st.rerun）不被错误隔离吞掉。
用法：python scripts/spray_pages_test.py
"""
import ast
import builtins
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


APP = (ROOT / "app.py").read_text(encoding="utf-8")
PAGES = ["home", "data", "train", "predict", "explain", "insight", "inverse", "output"]
n_lines = APP.count("\n") + 1
check("1. app.py 精简（< 1500 行）", n_lines < 1500, f"{n_lines} 行")
check("1b. 八个页面文件齐全", all((ROOT / "src" / "spray_pages" / f"{p}.py").exists() for p in PAGES))
check("1c. app.py 通过 run_page 调度八个页面", APP.count("spray_pages.run_page(") == 8)

B = set(dir(builtins))


def _stored(stmts):
    out = set()
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                out.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out.update((a.asname or a.name).split(".")[0] for a in n.names)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.arg):
                out.add(n.arg)
    return out


app_tree = ast.parse(APP)
app_names = _stored(app_tree.body)
# 页面之间通过 _STORES 写回共享的名称也算「存在」（拆分前它们本来就是 app.py 的模块级名称）
for p in PAGES:
    _t = ast.parse((ROOT / "src" / "spray_pages" / f"{p}.py").read_text(encoding="utf-8"))
    app_names |= set(ast.literal_eval(next(n.value for n in _t.body if isinstance(n, ast.Assign)
                                           and n.targets[0].id == "_STORES")))
for p in PAGES:
    mod_src = (ROOT / "src" / "spray_pages" / f"{p}.py").read_text(encoding="utf-8")
    tree = ast.parse(mod_src)
    needs = set(ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                      and n.targets[0].id == "_NEEDS")))
    render = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render")
    local = _stored(render.body) | {"ns"}
    module_level = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets} | {"render"}
    loads = {n.id for n in ast.walk(render) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    free = sorted(loads - local - B - module_level)
    check(f"2. {p}：用到的 app 级名称都已登记", not free, ", ".join(free[:8]))
    typo = sorted(needs - app_names)
    check(f"2b. {p}：_NEEDS 中的名称在 app.py 中存在", not typo, ", ".join(typo[:8]))

# ---- 3. 错误隔离 ----
from streamlit.testing.v1 import AppTest  # noqa: E402
from src.spray_pages import predict as page_predict  # noqa: E402
from src import spray_pages  # noqa: E402


def _boom(ns):
    raise RuntimeError("模拟故障：spray_pages_test")


logged = []
with patch.object(page_predict, "render", _boom), \
        patch("src.research_utils.log_event", lambda ev, d="": logged.append((ev, d))):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    errs = [e.value for e in at.error]
    check("3. 页面异常不导致平台崩溃", not at.exception, str(at.exception)[:200])
    check("3b. 出错页面显示错误说明", any("④ 工艺预测" in str(e) and "其他页面不受影响" in str(e) for e in errs),
          str(errs)[:200])
    keys = {b.key for b in at.button}
    check("3c. 出错页面之后的页面照常渲染（⑧ 结果输出的 K 模块按钮存在）", "btn_k" in keys)
    check("3d. 错误写入日志", any(ev == "page_error" and "工艺预测" in d for ev, d in logged))

# ---- 4. 流程控制放行 ----
class StopException(Exception):
    pass


class _FakeSt:
    def error(self, *a, **k):
        raise AssertionError("不应显示错误")


def _stop(ns):
    raise StopException()


try:
    spray_pages.run_page("测试", _stop, {"st": _FakeSt()})
    check("4. st.stop 不被错误隔离吞掉", False)
except StopException:
    check("4. st.stop 不被错误隔离吞掉", True)

print(f"\n== 结果：{'全部通过' if not failures else f'{len(failures)} 项失败'} ==")
sys.exit(1 if failures else 0)
