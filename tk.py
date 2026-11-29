import tkinter as tk
from tkinter import scrolledtext


def greet():
    print("Hi there!")


root = tk.Tk()
root.title("BS")
root.geometry("300x200")
btn = tk.Button(
    root, text="Hello", bg="Blue", fg="White", font=("Arial", 14), command=(greet)
)
btn.pack()


root.mainloop()
