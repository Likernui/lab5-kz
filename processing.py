# Алгоритмы сегментации изображений.

import math
from collections import deque

from PIL import Image


# Пункт 1. Перевод RGB в таблицу яркостей
def gray_table(image):
    # Яркость: I = (R + G + B) / 3.
    source = image.convert('RGB')
    pixels = source.load()
    gray = []
    for y in range(source.height):
        row = []
        for x in range(source.width):
            red, green, blue = pixels[x, y]
            row.append((red + green + blue) / 3)
        gray.append(row)
    return gray


# Пункт 1. Выделение границ методом Собеля
def sobel_edges(image, threshold=80):
    # G = sqrt(Gx² + Gy²); если G >= порога, рисуем белый пиксель.
    gray = gray_table(image)
    width, height = image.size
    result = Image.new('L', image.size)
    output = result.load()
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            gx = (-gray[y-1][x-1] + gray[y-1][x+1]
                  -2*gray[y][x-1] + 2*gray[y][x+1]
                  -gray[y+1][x-1] + gray[y+1][x+1])
            gy = (-gray[y-1][x-1] - 2*gray[y-1][x] - gray[y-1][x+1]
                  +gray[y+1][x-1] + 2*gray[y+1][x] + gray[y+1][x+1])
            if math.hypot(gx, gy) >= threshold:
                output[x, y] = 255
    return result


# Пункт 1. Находим края и выделяем замкнутые области.
def edge_segmentation(image, threshold):
    if not 0 <= threshold <= 1443:
        raise ValueError("Порог границ должен быть от 0 до 1443.")
    edges = sobel_edges(image, threshold)
    return enclosed_regions(edges.tobytes(), image.size)


# Пункт 1. Выделение областей внутри замкнутых краёв.
def enclosed_regions(edges, size):
    width, height = size
    outside = bytearray(width * height)
    queue = deque()
    for y in range(height):
        for x in range(width):
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                index = y * width + x
                if not edges[index]:
                    outside[index] = 1
                    queue.append((x, y))

    # Обходим фон от рамки по четырём соседям, не пересекая края.
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < width and 0 <= ny < height:
                index = ny * width + nx
                if not edges[index] and not outside[index]:
                    outside[index] = 1
                    queue.append((nx, ny))

    # Белым остаётся только то, куда нельзя попасть с рамки.
    result = bytes(255 if not edge and not background else 0
                   for edge, background in zip(edges, outside))
    return Image.frombytes("L", size, result)


# Пункты 2 и 3. Яркость каждого пикселя.
def gray_values(image):
    # L — 8-битная яркость: один байт на пиксель, от 0 до 255.
    return image.convert("L").tobytes()


# Пункт 2. Частоты яркостей 0..255.
def histogram(image):
    # Индекс списка — яркость; значение — число таких пикселей.
    counts = [0] * 256
    for value in gray_values(image):
        counts[value] += 1
    return counts


# Пункт 2. Глобальный порог: J = 255 при I >= T, иначе 0.
def global_threshold(image, threshold):
    if not 0 <= threshold <= 255:
        raise ValueError("Порог T должен быть от 0 до 255.")
    result = bytes(255 if value >= threshold else 0 for value in gray_values(image))
    return Image.frombytes("L", image.size, result)


# Пункт 2.1. P-tile: ищем порог для заданной доли светлых пикселей.
def p_tile_threshold(image, percent):
    if not 0 < percent <= 100:
        raise ValueError("Доля площади должна быть больше 0 и не больше 100%.")
    counts = histogram(image)
    # Сколько пикселей должно попасть в светлую часть изображения.
    target = math.ceil(sum(counts) * percent / 100)
    area = 0
    # Идём от белого к чёрному. Пиксели с одной яркостью входят целиком.
    for value in range(255, -1, -1):
        area += counts[value]
        if area >= target:
            return value
    return 0


# Пункты 2.2 и 2.3. Сглаживание гистограммы по трём столбцам.
def smooth_histogram(counts, repetitions):
    if not 0 <= repetitions <= 30:
        raise ValueError("Число сглаживаний должно быть от 0 до 30.")
    values = [float(count) for count in counts]
    for _ in range(repetitions):
        # Новый проход считаем по старым значениям, затем заменяем весь список.
        next_values = [0.0] * 256
        for i in range(256):
            # На краях гистограммы повторяем крайний столбец.
            left = values[i - 1] if i > 0 else values[i]
            right = values[i + 1] if i < 255 else values[i]
            # h'(i) = (h(i-1) + h(i) + h(i+1)) / 3.
            next_values[i] = (left + values[i] + right) / 3
        values = next_values
    return values


# Пункты 2.2 и 2.3. Пики гистограммы.
def histogram_peaks(counts):
    peaks = []
    start = 0
    last = len(counts) - 1
    while start <= last:
        # У плоской вершины проверяем края и отмечаем её середину.
        end = start
        while end < last and counts[end + 1] == counts[start]:
            end += 1
        higher_than_left = start == 0 or counts[start] > counts[start - 1]
        higher_than_right = end == last or counts[end] > counts[end + 1]
        if higher_than_left and higher_than_right and (start > 0 or end < last):
            peaks.append((start + end) // 2)
        start = end + 1
    return peaks


# Пункт 2.2. Последовательные приближения: T' = (μниз + μверх)/2.
def iterative_threshold(image, repetitions=0):
    counts = smooth_histogram(histogram(image), repetitions)
    first = 0
    last = 255
    while counts[first] == 0:
        first += 1
    while counts[last] == 0:
        last -= 1
    # Начальное T — середина между крайними занятыми яркостями.
    threshold = (first + last) / 2
    for _ in range(256):
        border = math.ceil(threshold)
        dark_count = dark_sum = light_count = light_sum = 0
        # Разделяем гистограмму порогом на тёмную и светлую группы.
        for brightness in range(256):
            count = counts[brightness]
            if brightness < border:
                dark_count += count
                dark_sum += brightness * count
            else:
                light_count += count
                light_sum += brightness * count
        if dark_count == 0 or light_count == 0:
            break
        dark_mean = dark_sum / dark_count
        light_mean = light_sum / light_count
        # Новое T — середина между средними яркостями групп.
        next_threshold = (dark_mean + light_mean) / 2
        # Если целочисленная граница та же, состав групп уже не изменится.
        if math.ceil(next_threshold) == border:
            return border
        threshold = next_threshold
    return math.ceil(threshold)


# Пункт 2.3. Номер ближайшего центра для одной яркости.
def nearest_center(brightness, centers):
    nearest = 0
    # Выбираем центр с наименьшей разницей яркостей.
    for group in range(1, len(centers)):
        if abs(brightness - centers[group]) < abs(brightness - centers[nearest]):
            nearest = group
    return nearest


# Пункт 2.3. k-средних по яркости; вес каждого значения равен частоте.
def k_means_segmentation(image, k, repetitions=0):
    if not 2 <= k <= 10:
        raise ValueError("k должно быть от 2 до 10.")
    raw_counts = histogram(image)
    # При сглаживании меняются веса яркостей, но не сами пиксели.
    counts = smooth_histogram(raw_counts, repetitions)
    present = []
    for brightness in range(256):
        if raw_counts[brightness] > 0:
            present.append(brightness)
    if len(present) < k:
        raise ValueError("Число k больше числа разных яркостей изображения.")
    centers = []
    # Первые центры равномерно выбираем среди яркостей изображения.
    for group in range(k):
        position = round(group * (len(present) - 1) / (k - 1))
        centers.append(present[position])
    for _ in range(100):
        group_counts = [0] * k
        group_sums = [0] * k
        # Каждую яркость относим к ближайшему центру.
        for brightness in range(256):
            group = nearest_center(brightness, centers)
            group_counts[group] += counts[brightness]
            group_sums[group] += brightness * counts[brightness]
        new_centers = centers.copy()
        for group in range(k):
            if group_counts[group] > 0:
                # Центр = сумма (яркость × вес) / сумма весов.
                new_centers[group] = group_sums[group] / group_counts[group]
        # При тех же центрах распределение яркостей уже не изменится.
        if new_centers == centers:
            break
        centers = new_centers
    levels = []
    # Для каждой яркости заранее считаем серый уровень её группы.
    for brightness in range(256):
        group = nearest_center(brightness, centers)
        levels.append(round(group * 255 / (k - 1)))
    result = bytes(levels[brightness] for brightness in gray_values(image))
    boundaries = []
    # Границы классов — середины между соседними центрами.
    for group in range(k - 1):
        boundaries.append((centers[group] + centers[group + 1]) / 2)
    return Image.frombytes("L", image.size, result), centers, boundaries


# Пункт 3. Адаптивный порог: J = 255 при I - C(x,y) > T, иначе 0.
def adaptive_threshold(image, k, method, threshold):
    if k < 1:
        raise ValueError("Радиус k должен быть не меньше 1.")
    if method not in ("Среднее", "Медиана", "(min+max)/2"):
        raise ValueError("Неизвестный способ вычисления C.")
    if not -255 <= threshold <= 255:
        raise ValueError("Смещение T должно быть от -255 до 255.")

    width, height = image.size
    values = gray_values(image)
    result = bytearray(width * height)

    for y in range(height):
        top = max(0, y - k)
        bottom = min(height, y + k + 1)
        for x in range(width):
            # Окно (2k+1)×(2k+1); за краями берём только существующие пиксели.
            left = max(0, x - k)
            right = min(width, x + k + 1)
            neighbors = []
            for ny in range(top, bottom):
                row = ny * width
                neighbors.extend(values[row + left:row + right])
            #C — локальная характеристика яркостей в окне.
            if method == "Среднее":
                local = sum(neighbors) / len(neighbors)
            elif method == "Медиана":
                neighbors.sort()
                # У чётного окна на краю усредняем два средних значения.
                middle = len(neighbors) // 2
                local = (neighbors[(len(neighbors) - 1) // 2] + neighbors[middle]) / 2
            else:
                local = (min(neighbors) + max(neighbors)) / 2
            # Вычитаем оценку фона C и сравниваем разность с T.
            if values[y * width + x] - local > threshold:
                result[y * width + x] = 255

    return Image.frombytes("L", image.size, bytes(result))
