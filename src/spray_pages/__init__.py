# -*- coding: utf-8 -*-
"""喷涂模板的八个页面（V2.1 从 app.py 拆出）+ 页面级错误隔离。

为什么拆：app.py 原有 3800+ 行，八个页面全部写在一个文件里，改一处要在几千行里找，
也容易误伤其他页面。现在每个页面一个文件（home / data / train / predict / explain /
insight / inverse / output），app.py 只负责全局初始化、侧边栏与页面调度。

为什么要错误隔离：Streamlit 按顺序执行整个脚本。拆分前某个页面抛出异常，会中断整个脚本，
排在它后面的所有页面都变成空白。run_page 把每个页面包起来：一个页面出错只影响它自己，
显示易懂的错误说明并写入日志，其他页面照常可用。Streamlit 自身的流程控制
（st.stop / st.rerun）原样放行。
"""
import time
import traceback

_FLOW_CONTROL = {"StopException", "RerunException", "ScriptControlException"}


def _is_flow_control(e: BaseException) -> bool:
    return any(c.__name__ in _FLOW_CONTROL for c in type(e).__mro__)


def run_page(title: str, render, ns: dict) -> bool:
    """执行一个页面；返回是否成功。异常被记录到日志并在页面内显示，不中断其他页面。"""
    st = ns["st"]
    t0 = time.time()
    try:
        render(ns)
        return True
    except BaseException as e:  # noqa: BLE001
        if _is_flow_control(e) or isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        tb = traceback.format_exc()
        try:
            from ..research_utils import log_event, friendly_error
            log_event("page_error", f"{title}: {type(e).__name__}: {e}\n{tb[-2000:]}")
            msg = friendly_error(e)
        except Exception:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
        st.error(f"「{title}」页面出现错误，其他页面不受影响。{msg}", icon=":material/error:")
        with st.expander("技术细节（反馈问题时请附上）", expanded=False):
            st.code(tb[-3000:], language=None)
        return False
    finally:
        ns.setdefault("_PAGE_TIMINGS", {})[title] = round(time.time() - t0, 3)
