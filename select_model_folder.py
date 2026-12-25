"""Show a native folder chooser on the machine running the studio."""
import json
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
try:
    folder = filedialog.askdirectory(title="选择 Wan Diffusers 模型根目录", mustexist=True, parent=root)
    print(json.dumps({"path": folder}, ensure_ascii=True))
finally:
    root.destroy()
