"""Show a desktop completion notice without blocking the queue worker."""
import sys
import tkinter as tk
from tkinter import messagebox

done, failed, cancelled = map(int, sys.argv[1:4])
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
try:
    messagebox.showinfo("Cinetic Studio · 队列完成",
                        f"所有生成任务已处理完成。\n成功 {done} 个，失败 {failed} 个，取消 {cancelled} 个。",
                        parent=root)
finally:
    root.destroy()
