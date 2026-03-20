import inspect
import os
from datetime import datetime

def log(log_str: str):
    frame = inspect.currentframe()
    try:
        caller = frame.f_back
        filepath = caller.f_code.co_filename
        lineno = caller.f_lineno
        func_name = caller.f_code.co_name

        # 转成相对路径
        rel_path = os.path.relpath(filepath)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        print(f"[{timestamp}] {rel_path}:{lineno} ({func_name}) - {log_str}")
    finally:
        del frame