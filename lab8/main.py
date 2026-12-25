import tkinter as tk
from tkinter import messagebox, filedialog
import math
import numpy as np
import matplotlib.pyplot as plt


def f2(x):
    return x**4 - 14*x**3 + 60*x**2 - 70*x


def df2(x):
    return 4*x**3 - 42*x**2 + 120*x - 70


def ddf2(x):
    return 12*x**2 - 84*x + 120


def f3(x):
    return math.exp(-x) - math.cos(x)


def df3(x):
    return -math.exp(-x) + math.sin(x)


def ddf3(x):
    return math.exp(-x) + math.cos(x)


def f6(x):
    return -math.exp(-x) * x**3


def df6(x):
    return math.exp(-x) * x**2 * (x - 3)


def ddf6(x):
    return math.exp(-x) * (-x**3 + 6*x**2 - 6*x)


functions = {
    "2": (f2, df2, ddf2, 5, 7, "x⁴ - 14x³ + 60x² - 70x"),
    "3": (f3, df3, ddf3, 0, 1, "e⁻ˣ - cos(x)"),
    "6": (f6, df6, ddf6, 2, 4, "-e⁻ˣ · x³")
}


def newton_method(f, df, ddf, x, eps):
    for i in range(1000):
        if ddf(x) == 0:
            raise ValueError("Вторая производная равна нулю.")

        x_new = x - df(x) / ddf(x)

        if abs(x_new - x) < eps:
            return x_new

        x = x_new

    raise ValueError("Метод Ньютона не сошёлся.")


def fibonacci_method(func, a, b, n, eps):
    fib = [1, 1]

    for i in range(2, n + 1):
        fib.append(fib[i - 1] + fib[i - 2])

    x1, x3 = a, b

    x2 = x1 + fib[n - 1] / fib[n] * (x3 - x1) + (-1)**n * eps / fib[n]
    f2 = func(x2)

    for i in range(n):
        x4 = x1 - x2 + x3
        f4 = func(x4)

        if f4 == f2:
            x1, x3 = min(x2, x4), max(x2, x4)
            break

        if x4 < x2:
            if f4 < f2:
                x3, x2 = x2, x4
                f2 = f4
            else:
                x1 = x4
        else:
            if f4 < f2:
                x1, x2 = x2, x4
                f2 = f4
            else:
                x3 = x4

    return (x1 + x3) / 2


root = tk.Tk()
root.title("Поиск минимума функции")
root.geometry("550x430")
root.resizable(False, False)

method_var = tk.StringVar(value="Ньютона")
function_var = tk.StringVar(value="2")

data = None
result = None


def default_data():
    _, _, _, a, b, _ = functions[function_var.get()]

    parameter = (a + b) / 2 if method_var.get() == "Ньютона" else 30

    return {
        "a": a,
        "b": b,
        "parameter": parameter,
        "eps": 0.0001
    }


def make_button(parent, text, command, width=15):
    tk.Button(parent, text=text, width=width, command=command).pack(
        side="left", padx=5, pady=5
    )


def update_info():
    if data is None:
        info_label.config(text="Данные не введены.")
    else:
        info_label.config(text=f"Отрезок: [{data['a']}; {data['b']}]")

    formula_label.config(
        text=f"Функция {function_var.get()}: {functions[function_var.get()][5]}"
    )


def clear_result():
    global result
    result = None
    result_label.config(text="Минимум: -\nf(x): -")


def select_function(number):
    global data

    function_var.set(number)
    data = default_data()

    clear_result()
    update_info()


def select_method(method):
    global data

    method_var.set(method)

    if data is None:
        data = default_data()
    else:
        data["parameter"] = (
            (data["a"] + data["b"]) / 2
            if method == "Ньютона"
            else 30
        )

    clear_result()
    update_info()


def open_input():
    global data

    window = tk.Toplevel(root)
    window.title("Ввод данных")
    window.geometry("330x280")
    window.resizable(False, False)

    if method_var.get() == "Ньютона":
        parameter_name = "Начальное приближение x0:"
    else:
        parameter_name = "Количество испытаний n:"

    fields = [
        ("Левый конец отрезка:", "a"),
        ("Правый конец отрезка:", "b"),
        (parameter_name, "parameter"),
        ("Точность:", "eps")
    ]

    entries = {}

    for i, (name, key) in enumerate(fields):
        tk.Label(window, text=name).grid(
            row=i, column=0, padx=8, pady=10, sticky="w"
        )

        entry = tk.Entry(window, width=17)
        entry.grid(row=i, column=1, padx=8, pady=10)

        if data is not None:
            entry.insert(0, str(data[key]))

        entries[key] = entry

    def save_data():
        global data

        try:
            a = float(entries["a"].get().replace(",", "."))
            b = float(entries["b"].get().replace(",", "."))
            eps = float(entries["eps"].get().replace(",", "."))

            if a >= b:
                raise ValueError("Левая граница должна быть меньше правой.")

            if eps <= 0 or eps >= b - a:
                raise ValueError("Неверное значение точности.")

            if method_var.get() == "Ньютона":
                parameter = float(
                    entries["parameter"].get().replace(",", ".")
                )

                if not a <= parameter <= b:
                    raise ValueError("Начальное приближение должно находиться внутри отрезка.")

            else:
                parameter = int(entries["parameter"].get())

                if not 3 <= parameter <= 100:
                    raise ValueError("Количество испытаний должно быть от 3 до 100.")

            data = {
                "a": a,
                "b": b,
                "parameter": parameter,
                "eps": eps
            }

            clear_result()
            update_info()

            messagebox.showinfo("Сохранение", "Данные сохранены.", parent=window)
            window.destroy()

        except ValueError as error:
            messagebox.showerror("Ошибка", str(error), parent=window)

    def clear_data():
        global data

        for entry in entries.values():
            entry.delete(0, tk.END)

        data = None
        clear_result()
        update_info()

    def load_file():
        path = filedialog.askopenfilename(
            parent=window,
            filetypes=[("Текстовые файлы", "*.txt")]
        )

        if path:
            try:
                with open(path, "r", encoding="utf-8") as file:
                    values = file.read().split()

                if len(values) != 4:
                    raise ValueError("В файле должно быть четыре значения.")

                for key, value in zip(
                    ("a", "b", "parameter", "eps"), values
                ):
                    entries[key].delete(0, tk.END)
                    entries[key].insert(0, value)

            except Exception as error:
                messagebox.showerror("Ошибка", str(error), parent=window)

    tk.Button(
        window, text="Считать из файла", command=load_file
    ).grid(row=4, column=0, columnspan=2, pady=5)

    tk.Button(
        window, text="Сохранить", width=12, command=save_data
    ).grid(row=5, column=0, pady=10)

    tk.Button(
        window, text="Очистить", width=12, command=clear_data
    ).grid(row=5, column=1, pady=10)


def calculate():
    global result

    if data is None:
        messagebox.showerror("Ошибка", "Сначала введите данные.")
        return

    f, df, ddf, _, _, _ = functions[function_var.get()]

    a = data["a"]
    b = data["b"]
    parameter = data["parameter"]
    eps = data["eps"]

    if method_var.get() == "Ньютона":
        x = newton_method(f, df, ddf, parameter, eps)
    else:
        x = fibonacci_method(f, a, b, parameter, eps)

    y = f(x)
    result = (x, y)

    result_label.config(text=f"Минимум: x = {x:.8f}\nf(x) = {y:.8f}")



def show_graph():
    if data is None:
        messagebox.showerror("Ошибка", "Сначала введите данные.")
        return

    f = functions[function_var.get()][0]

    x_values = np.linspace(data["a"], data["b"], 300)

    plt.figure(figsize=(8, 5))
    plt.plot(x_values, [f(x) for x in x_values], label="f(x)")

    if result is not None:
        plt.scatter(result[0], result[1], color="red", label="Минимум")

    plt.title("График функции")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True)
    plt.legend()
    plt.show()


def save_result():
    if result is None:
        messagebox.showerror("Ошибка", "Сначала выполните вычисление.")
        return

    path = filedialog.asksaveasfilename(
        defaultextension=".txt",
        filetypes=[("Текстовые файлы", "*.txt")]
    )

    if path:
        with open(path, "w", encoding="utf-8") as file:
            file.write(
                f"Метод: {method_var.get()}\n"
                f"Функция: {function_var.get()}\n"
                f"Минимум: x = {result[0]}\n"
                f"f(x) = {result[1]}\n"
            )

        messagebox.showinfo("Сохранение", "Результат сохранён.")


def show_help():
    if method_var.get() == "Ньютона":
        text = (
            "Метод Ньютона использует первую и вторую производные "
            "для последовательного поиска минимума функции."
        )
    else:
        text = (
            "Метод Фибоначчи использует числа Фибоначчи "
            "для определения точек испытаний и сокращения отрезка поиска."
        )

    messagebox.showinfo("Справка", text)


def show_about():
    messagebox.showinfo(
        "О программе",
        "Программа для поиска минимума функции.\n\n"
        "Разработчик: Антон Сигов\n"
        "Группа: БИЦ-241"
    )




data = default_data()

menubar = tk.Menu(root)

function_menu = tk.Menu(menubar, tearoff=0)
for number in ("2", "3", "6"):
    function_menu.add_radiobutton(
        label=f"Функция {number}",
        variable=function_var,
        value=number,
        command=lambda n=number: select_function(n)
    )
menubar.add_cascade(label="Функция", menu=function_menu)

method_menu = tk.Menu(menubar, tearoff=0)
for method in ("Ньютона", "Фибоначчи"):
    method_menu.add_radiobutton(
        label=method,
        variable=method_var,
        value=method,
        command=lambda m=method: select_method(m)
    )
menubar.add_cascade(label="Метод", menu=method_menu)

root.config(menu=menubar)

formula_label = tk.Label(root)
formula_label.pack(pady=5)

info_label = tk.Label(root)
info_label.pack(pady=8)

frame = tk.Frame(root)
frame.pack(pady=5)

buttons = [
    ("Ввод данных", open_input),
    ("Вычислить", calculate),
    ("График", show_graph),
    ("Сохранить в файл", save_result)
]

for i, (name, command) in enumerate(buttons):
    tk.Button(frame, text=name, width=18, command=command).grid(
        row=i // 2, column=i % 2, padx=5, pady=5
    )

result_label = tk.Label(root, text="Минимум: -\nf(x): -")
result_label.pack(pady=10)

frame = tk.Frame(root)
frame.pack(side="bottom", pady=12)

make_button(frame, "Справка", show_help)
make_button(frame, "О программе", show_about)

update_info()

root.mainloop()
