# Окно лабораторной работы 5.

import itertools
import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from processing import (adaptive_threshold, edge_segmentation, global_threshold,
                        histogram, histogram_peaks, iterative_threshold,
                        k_means_segmentation, p_tile_threshold, smooth_histogram)


OPERATIONS = (
    "1. Сегментация по краям",
    "2.1 P-tile",
    "2.2 Последовательные приближения",
    "2.3 k-средних",
    "3. Адаптивный порог",
)
FIELDS = {
    OPERATIONS[0]: (("Порог границ", "80", float),),
    OPERATIONS[1]: (("Площадь светлой части, %", "30", float),),
    OPERATIONS[2]: (("Число сглаживаний", "0,2,5", int),),
    OPERATIONS[3]: (("Число классов k", "2,3,4", int),
                    ("Число сглаживаний", "0,2", int)),
    OPERATIONS[4]: (("Радиус окна k", "1,2", int),
                    ("Смещение T", "0,10", float)),
}
METHODS = ("Среднее", "Медиана", "(min+max)/2")


class LabApp(tk.Tk):
    # Окно с исходным изображением, результатом и гистограммой.
    def __init__(self):
        super().__init__()
        self.title("Лабораторная 5 — сегментация")
        self.geometry("1060x700")
        self.minsize(800, 550)
        self.source = None
        self.results = []
        self.photos = []
        self.operation = tk.StringVar(value=OPERATIONS[0])
        self.status = tk.StringVar(value="Откройте изображение.")

        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        ttk.Button(bar, text="Открыть", command=self.open_image).pack(side="left")
        box = ttk.Combobox(bar, textvariable=self.operation, values=OPERATIONS,
                           state="readonly", width=36)
        box.pack(side="left", padx=8)
        box.bind("<<ComboboxSelected>>", lambda event: self.change_operation())
        ttk.Button(bar, text="Применить", command=self.apply).pack(side="left", padx=5)
        ttk.Button(bar, text="Сохранить выбранное", command=self.save).pack(side="left")

        self.controls = ttk.Frame(self, padding=(10, 5))
        self.controls.pack(fill="x")
        self.entries = []
        self.methods = []
        self.help_label = ttk.Label(self, padding=(10, 3), wraplength=1000)
        self.help_label.pack(fill="x")

        body = ttk.Frame(self, padding=10)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(left, text="Результаты").pack(anchor="w")
        self.result_list = tk.Listbox(left, width=37, exportselection=False)
        self.result_list.pack(side="left", fill="y")
        self.result_list.bind("<<ListboxSelect>>", lambda event: self.show_selected())
        scrollbar = ttk.Scrollbar(left, command=self.result_list.yview)
        scrollbar.pack(side="left", fill="y")
        self.result_list.configure(yscrollcommand=scrollbar.set)

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        previews = ttk.Frame(right)
        previews.pack(fill="both", expand=True)
        self.preview_labels = []
        for title in ("Исходное", "Результат"):
            panel = ttk.LabelFrame(previews, text=title, padding=5)
            panel.pack(side="left", fill="both", expand=True, padx=3)
            label = ttk.Label(panel, text="—")
            label.pack(expand=True)
            self.preview_labels.append(label)
        self.histogram_box = ttk.LabelFrame(right, text="Гистограмма и пики", padding=5)
        self.histogram_box.pack(fill="x", pady=(8, 0))
        self.chart = tk.Canvas(self.histogram_box, height=165, background="white")
        self.chart.pack(fill="x")
        self.chart.bind("<Configure>", lambda event: self.draw_histogram())
        ttk.Label(self, textvariable=self.status, padding=10).pack(fill="x")
        self.change_operation()

    # Пункт 1–3. Поля для выбранного способа сегментации.
    def change_operation(self):
        for child in self.controls.winfo_children():
            child.destroy()
        self.entries.clear()
        self.methods.clear()
        for title, default, number_type in FIELDS[self.operation.get()]:
            ttk.Label(self.controls, text=title).pack(side="left", padx=(0, 4))
            entry = ttk.Entry(self.controls, width=12)
            entry.insert(0, default)
            entry.pack(side="left", padx=(0, 12))
            self.entries.append((entry, number_type))
        if self.operation.get() == OPERATIONS[4]:
            ttk.Label(self.controls, text="C из окрестности:").pack(side="left")
            for method in METHODS:
                variable = tk.BooleanVar(value=True)
                ttk.Checkbutton(self.controls, text=method, variable=variable).pack(side="left")
                self.methods.append((method, variable))
            self.help_label.configure(text="Окно (2k+1)×(2k+1). Белый пиксель, если I − C > T. Значения через запятую дают сравнение.")
        elif self.operation.get() in (OPERATIONS[2], OPERATIONS[3]):
            self.help_label.configure(text="Гистограмма сглаживается 0–30 раз; пики отмечены красным. Значения через запятую дают сравнение.")
        elif self.operation.get() == OPERATIONS[0]:
            self.help_label.configure(text="Собель находит края. Белым показаны области внутри замкнутых контуров.")
        else:
            self.help_label.configure(text="Значения через запятую дают несколько результатов для сравнения.")

    # Пункт 1–3. Загрузка изображения для всех операций.
    def open_image(self):
        path = filedialog.askopenfilename(title="Выберите изображение")
        if not path:
            return
        try:
            with Image.open(path) as image:
                self.source = image.copy()
        except (OSError, ValueError) as error:
            messagebox.showerror("Ошибка открытия", str(error))
            return
        self.results.clear()
        self.result_list.delete(0, "end")
        self.status.set(f"Открыто: {Path(path).name}, {self.source.width}×{self.source.height}.")
        self.show_images(self.source, None)
        self.draw_histogram()

    # Пункт 1–3. Прочитать несколько значений из каждого поля.
    def read_parameters(self):
        parameters = []
        for entry, number_type in self.entries:
            parts = [part.strip() for part in entry.get().split(",")]
            if len(parts) > 10 or any(not part for part in parts):
                raise ValueError("В каждом поле укажите от 1 до 10 значений через запятую.")
            values = [number_type(part) for part in parts]
            if any(not math.isfinite(value) for value in values):
                raise ValueError("Параметры должны быть конечными числами.")
            parameters.append(values)
        return parameters

    # Пункт 1–3. Запустить выбранный алгоритм для всех наборов параметров.
    def apply(self):
        if self.source is None:
            messagebox.showinfo("Изображение", "Сначала откройте изображение.")
            return
        try:
            parameters = self.read_parameters()
            operation = self.operation.get()
            variants = []
            skipped = []
            if operation == OPERATIONS[3]:
                if any(not 2 <= k <= 10 for k in parameters[0]):
                    raise ValueError("k должно быть от 2 до 10.")
                distinct = sum(count > 0 for count in histogram(self.source))
                skipped = [k for k in parameters[0] if k > distinct]
                parameters[0] = [k for k in parameters[0] if k <= distinct]
                if not parameters[0]:
                    raise ValueError(f"В изображении разных яркостей: {distinct}. Уменьшите k.")
            if operation == OPERATIONS[4]:
                methods = [name for name, checked in self.methods if checked.get()]
                if not methods:
                    raise ValueError("Выберите хотя бы один способ вычисления C.")
                parameters.append(methods)
            if math.prod(len(values) for values in parameters) > 60:
                raise ValueError("Получилось больше 60 результатов. Уменьшите число вариантов.")

            self.status.set("Сегментация…")
            self.update_idletasks()
            if operation == OPERATIONS[0]:
                for threshold in parameters[0]:
                    variants.append((f"1. Собель, T={threshold:g}",
                                     edge_segmentation(self.source, threshold), None))
            elif operation == OPERATIONS[1]:
                for percent in parameters[0]:
                    threshold = p_tile_threshold(self.source, percent)
                    variants.append((f"2.1 P={percent:g}%, T={threshold}",
                                     global_threshold(self.source, threshold), None))
            elif operation == OPERATIONS[2]:
                for repeats in parameters[0]:
                    threshold = iterative_threshold(self.source, repeats)
                    variants.append((f"2.2 n={repeats}, T={threshold}",
                                     global_threshold(self.source, threshold), repeats))
            elif operation == OPERATIONS[3]:
                for k, repeats in itertools.product(*parameters):
                    result, _, boundaries = k_means_segmentation(self.source, k, repeats)
                    values = ", ".join(f"{value:.2f}".rstrip("0").rstrip(".") for value in boundaries)
                    variants.append((f"2.3 k={k}, n={repeats}, T={values}", result, repeats))
            else:
                for k, threshold, method in itertools.product(*parameters):
                    result = adaptive_threshold(self.source, k, method, threshold)
                    variants.append((f"3. k={k}, C={method}, T={threshold:g}", result, None))
            for title, result, repeats in variants:
                self.results.append((title, result, repeats))
                self.result_list.insert("end", title)
            index = len(self.results) - 1
            self.result_list.selection_clear(0, "end")
            self.result_list.selection_set(index)
            self.result_list.see(index)
            self.show_selected()
            status = f"Добавлено результатов: {len(variants)}. Всего: {len(self.results)}."
            if skipped:
                values = ", ".join(str(k) for k in skipped)
                status += f" Пропущено k={values}: в изображении меньше разных яркостей."
            self.status.set(status)
        except (ValueError, OverflowError) as error:
            self.status.set("Проверьте параметры.")
            messagebox.showerror("Параметры", str(error))

    # Пункт 1–3. Показать выбранный результат.
    def show_selected(self):
        selected = self.result_list.curselection()
        if selected and self.source is not None:
            self.show_images(self.source, self.results[selected[0]][1])
            self.draw_histogram()

    # Пункт 1–3. Миниатюры для окна; исходный размер остаётся для сохранения.
    def show_images(self, source, result):
        self.photos.clear()
        for label, image in zip(self.preview_labels, (source.convert("L"), result)):
            if image is None:
                label.configure(image="", text="—")
                continue
            preview = image.copy()
            preview.thumbnail((310, 330), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview)
            self.photos.append(photo)
            label.configure(image=photo, text="")

    # Пункт 2.2–2.3. Гистограмма с отмеченными локальными максимумами.
    def draw_histogram(self):
        self.chart.delete("all")
        if self.source is None:
            return
        selected = self.result_list.curselection()
        repeats = self.results[selected[0]][2] if selected else None
        counts = smooth_histogram(histogram(self.source), repeats or 0)
        peaks = histogram_peaks(counts)
        width = max(self.chart.winfo_width(), 256)
        height = max(self.chart.winfo_height(), 165)
        maximum = max(counts) or 1
        for level, count in enumerate(counts):
            x = 25 + level * (width - 35) / 255
            y = height - 22 - count / maximum * (height - 42)
            self.chart.create_line(x, height - 22, x, y, fill="#5075a4")
        for level in peaks:
            x = 25 + level * (width - 35) / 255
            y = height - 22 - counts[level] / maximum * (height - 42)
            self.chart.create_oval(x - 2, y - 2, x + 2, y + 2, fill="red", outline="red")
        self.chart.create_text(5, height - 7, text="0", anchor="w")
        self.chart.create_text(width - 5, height - 7, text="255", anchor="e")
        self.histogram_box.configure(text=f"Гистограмма: сглаживаний {repeats or 0}, пиков {len(peaks)}")

    # Пункт 1–3. Сохранить выбранное изображение в полном размере.
    def save(self):
        selected = self.result_list.curselection()
        if not selected:
            messagebox.showinfo("Результат", "Сначала выберите результат.")
            return
        path = filedialog.asksaveasfilename(title="Сохранить результат", defaultextension=".png",
                                             filetypes=[("PNG", "*.png")])
        if path:
            try:
                self.results[selected[0]][1].save(path)
                self.status.set(f"Сохранено: {path}")
            except OSError as error:
                messagebox.showerror("Ошибка сохранения", str(error))
