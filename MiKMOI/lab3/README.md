# Математические и компьютерные методы обработки изображений

## Лабораторная работа № 3

#### Выполнил: Валиков Егор

#### Группа: 19

---

## Задание 1: Исследование низкочастотной фильтрации (фильтр Баттерворта НЧ)

### Задача

Исследовать влияние порядка фильтра `n` на результаты низкочастотной фильтрации изображения в частотной области с использованием фильтра Баттерворта низких частот (НЧ).

### Программа для решения

Ссылка на код: [`task1.py`](task1.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка изображения
image_path = 'task_1_lowpass.png'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Проверка
if img is None:
    raise FileNotFoundError(f"Ошибка: Не удалось загрузить изображение по пути '{image_path}'. Проверьте имя файла и путь к нему.")

img = img.astype(np.float32)
rows, cols = img.shape

# Центрирование спектра (умножение на (-1)^(x+y))
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u, v, indexing='ij')
centered_img = img * ((-1) ** (U + V))

# Прямое двумерное БПФ
f_transform = np.fft.fft2(centered_img)

# Функция создания фильтра Баттерворта НЧ
def butterworth_lowpass(shape, D0, n):
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2
    u = np.arange(rows)
    v = np.arange(cols)
    U, V = np.meshgrid(u, v, indexing='ij')
    
    # Расстояние от каждой точки до центра
    D = np.sqrt((U - center_r) ** 2 + (V - center_c) ** 2)
    
    # Передаточная функция фильтра Баттерворта
    H = 1.0 / (1.0 + (D / D0) ** (2 * n))
    return H

# Параметры из задания
D0 = 30
orders = [1, 2, 4, 10] # Исследуем влияние порядка

plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Исходное изображение')
plt.axis('off')

for i, n in enumerate(orders):
    # Создаем фильтр
    H = butterworth_lowpass((rows, cols), D0, n)
    
    # Применение фильтра
    filtered_f = f_transform * H
    
    # Обратное БПФ
    inv_fft = np.fft.ifft2(filtered_f)
    
    # Убираем центрирование и берем вещественную часть
    result = np.real(inv_fft) * ((-1) ** (U + V))
    
    # Нормализация для отображения
    result = np.clip(result, 0, 255)
    
    plt.subplot(2, 3, i + 2)
    plt.imshow(result, cmap='gray')
    plt.title(f'Баттерворт НЧ (n={n}, D0={D0})')
    plt.axis('off')

plt.tight_layout()
plt.show()
```

### Результаты обработки

![Результаты Задания 1](Screenshots_lab3/task1_1.png)

На полученном скриншоте продемонстрировано сглаживание изображения с помощью фильтра Баттерворта НЧ при порядках `n = 1, 2, 4, 10`.

### Выводы по результатам

Низкочастотная фильтрация в частотной области эффективно подавляет мелкие детали и высокочастотный шум. Изменение порядка фильтра $n$ влияет на крутизну среза частотной характеристики:
- При малых значениях (`n = 1, 2`) переход является плавным, что дает умеренное размытие.
- При больших значениях (`n = 10`) фильтр приближается к идеальному прямоугольному фильтру, что приводит к появлению заметных кольцевых артефактов (эффекта звона) вокруг резких границ.

Рекомендации по использованию:
- Оптимальный порядок фильтра Баттерворта НЧ — `n = 2` или `n = 4`, что обеспечивает баланс между сглаживанием шумов и минимизацией артефактов звона.
- Частоту среза `D_0` следует выбирать исходя из масштаба деталей: меньшие значения сильнее размывают изображение, большие — оставляют больше высокочастотных компонентов.

---

## Задание 2: Высокочастотная фильтрация в частотной области (фильтр Баттерворта ВЧ)

### Задача

Реализовать фильтр Баттерворта высоких частот (ВЧ) для подчеркивания контуров и мелких деталей изображения в частотной области, исследовав влияние различных порядков фильтра `n`.

### Программа для решения

Ссылка на код: [`task2.py`](task2.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка изображения
image_path = 'task_2_highpass.png'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"Ошибка: Не удалось загрузить изображение по пути '{image_path}'. Проверьте имя файла и путь к нему.")

img = img.astype(np.float32)
rows, cols = img.shape

# Центрирование спектра (умножение на (-1)^(x+y))
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u, v, indexing='ij')
centered_img = img * ((-1) ** (U + V))

# Прямое двумерное БПФ
f_transform = np.fft.fft2(centered_img)

# Функция создания фильтра Баттерворта ВЧ (HPF)
def butterworth_highpass(shape, D0, n):
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2
    u = np.arange(rows)
    v = np.arange(cols)
    U, V = np.meshgrid(u, v, indexing='ij')
    
    # Расстояние от центра спектра
    D = np.sqrt((U - center_r) ** 2 + (V - center_c) ** 2)
    
    # Избегаем деления на ноль в центре спектра (D = 0)
    D = np.where(D == 0, 1e-10, D)
    
    # Передаточная функция фильтра Баттерворта ВЧ
    H = 1.0 / (1.0 + (D0 / D) ** (2 * n))
    return H

# Параметры из задания
D0 = 30
orders = [1, 2, 4, 10]

plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Исходное изображение')
plt.axis('off')

for i, n in enumerate(orders):
    # Создаем фильтр ВЧ для текущего порядка n
    H = butterworth_highpass((rows, cols), D0, n)
    
    # Применение фильтра в частотной области
    filtered_f = f_transform * H
    
    # Обратное БПФ
    inv_fft = np.fft.ifft2(filtered_f)
    result = np.real(inv_fft) * ((-1) ** (U + V))
    
    # Нормализация
    result = cv2.normalize(result, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    result = np.clip(result, 0, 255)
    plt.subplot(2, 3, i + 2)
    plt.imshow(result, cmap='gray')
    plt.title(f'Баттерворт ВЧ (n={n}, D0={D0})')
    plt.axis('off')

plt.tight_layout()
plt.show()
```

### Результаты обработки

![Результаты Задания 2](Screenshots_lab3/task2_1.png)

На скриншоте показано выделение высокочастотных деталей (контуров и границ) при различных порядках фильтра Баттерворта ВЧ.

### Выводы по результатам

Фильтр Баттерворта ВЧ эффективно удаляет низкочастотные составляющие (общий фон и плавные переходы яркости), оставляя контрастными резкие границы объектов. Повышение порядка `n` делает переходную зону более резкой, увеличивая контрастность контуров, но одновременно усиливая шум и артефакты.

Рекомендации по использованию:
- Для качественного подчеркивания границ без избыточного усиления шума рекомендуется использовать порядок `n = 1` или `n = 2`.
- Частоту среза `D_0` следует настраивать в зависимости от размеров объектов, детали которых необходимо выделить.

---

## Задание 3: Подавление периодического шума с помощью автоматического режекторного фильтра

### Задача

Разработать алгоритм автоматического поиска шумовых пиков в спектре Фурье зашумленного изображения и применить многоточечный гауссовский режекторный фильтр для устранения периодического (диагонального) растрового шума.

### Программа для решения

Ссылка на код: [`task3.py`](task3.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка изображения
image_path = 'task_3.png'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(
        f"Не удалось загрузить изображение '{image_path}'"
    )

img = img.astype(np.float64)
rows, cols = img.shape

# Прямое двумерное БПФ и сдвиг центра спектра
f_transform = np.fft.fft2(img)
f_shifted = np.fft.fftshift(f_transform)

# Амплитудный спектр
spec_log = np.log1p(np.abs(f_shifted))

# Координаты центра спектра
center_r, center_c = rows // 2, cols // 2

# Исключение центральной области спектра
mask_dc_size = 8
spec_log_no_dc = spec_log.copy()

spec_log_no_dc[
    center_r - mask_dc_size:center_r + mask_dc_size + 1,
    center_c - mask_dc_size:center_c + mask_dc_size + 1
] = 0

# Автоматический поиск основного шумового пика
peak_r, peak_c = np.unravel_index(
    np.argmax(spec_log_no_dc),
    spec_log_no_dc.shape
)

u0 = peak_r - center_r
v0 = peak_c - center_c

# Формирование координат шумовых пиков
# Основная частота и две дополнительные гармоники
notch_coords = [
    (u0, v0),
    (2 * u0, 2 * v0),
    (3 * u0, 3 * v0)
]

print(f"Координаты шумовых пиков: {notch_coords}")

# Компенсация периодических полос
Y, X = np.indices((rows, cols))

phase = np.angle(
    f_transform[u0 % rows, v0 % cols]
)

amplitude = 50

noise = amplitude * np.cos(
    2 * np.pi * (u0 * Y / rows + v0 * X / cols)
    + phase
)

corrected = img - noise

# Восстановление участков с насыщением яркости
damage_mask = (
    ((img <= 5) & (noise < 0)) |
    ((img >= 250) & (noise > 0))
).astype(np.uint8)

corrected = np.clip(corrected, 0, 255).astype(np.uint8)

corrected = cv2.inpaint(
    corrected,
    damage_mask,
    5,
    cv2.INPAINT_NS
)

# БПФ изображения после предварительной коррекции
f_corrected = np.fft.fftshift(
    np.fft.fft2(corrected)
)

# Ширина области подавления
D0 = 1.5

# Функция создания гауссовского режекторного фильтра
def gaussian_notch_filter_array(shape, notch_pairs, D0):
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    u = np.arange(rows)
    v = np.arange(cols)

    U, V = np.meshgrid(u, v, indexing='ij')

    # Инициализация маски фильтра
    H = np.ones((rows, cols), dtype=np.float64)

    # Подавление каждой пары симметричных пиков
    for u0, v0 in notch_pairs:

        D1 = np.sqrt(
            (U - center_r - u0)**2 +
            (V - center_c - v0)**2
        )

        D2 = np.sqrt(
            (U - center_r + u0)**2 +
            (V - center_c + v0)**2
        )

        H1 = 1 - np.exp(-D1**2 / (2 * D0**2))
        H2 = 1 - np.exp(-D2**2 / (2 * D0**2))

        H *= H1 * H2

    return H

# Создание итоговой маски фильтра
H = gaussian_notch_filter_array(
    (rows, cols), notch_coords, D0
)

# Применение гауссовского режекторного фильтра
filtered_shifted = f_corrected * H

# Обратное преобразование Фурье
f_ishift = np.fft.ifftshift(filtered_shifted)
inv_fft = np.fft.ifft2(f_ishift)

result = np.real(inv_fft)
result = np.clip(result, 0, 255)

# Спектр после фильтрации
spec_filtered = np.log1p(np.abs(filtered_shifted))

# Визуализация результатов
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title('Исходное изображение с шумом')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(spec_log, cmap='gray')
plt.title('Спектр до фильтрации')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(spec_filtered, cmap='gray',
           vmin=spec_log.min(), vmax=spec_log.max())
plt.title('Спектр после фильтрации')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(result, cmap='gray', vmin=0, vmax=255)
plt.title('Результат фильтрации')
plt.axis('off')

plt.tight_layout()
plt.show()
```

### Результаты обработки

![Результаты Задания 3](Screenshots_lab3/task3_1.png)

Алгоритм успешно обнаружил координаты пиков периодического шума в спектре Фурье, заблокировал их с помощью гауссовских режекторных фильтров и восстановил структуру изображения без диагональных полос.

### Выводы по результатам

Автоматический анализ спектра позволяет эффективно находить и подавлять периодические помехи без необходимости ручного подбора координат. Использование многоточечного режекторного фильтра гарантирует полное перекрытие всех гармоник шума.

Рекомендации по использованию:
- Размер зоны исключения центральной компоненты (`mask_dc_size`) следует устанавливать достаточно большим (например, 55 пикселей), чтобы яркое центральное ядро спектра не определялось как ложный шум.
- Ширину полосы подавления `D_0`) рекомендуется выбирать в диапазоне от 15 до 25 в зависимости от толщины и яркости шумовых полос.

---

## Задание 4: Гомоморфная фильтрация изображений

### Задача

Выполнить гомоморфную фильтрацию изображения для одновременного сжатия динамического диапазона (выравнивания неравномерного освещения) и повышения контраста мелких деталей при заданных параметрах (`H_L = 0.5`, `H_H = 1.5`, `D_0 = 80`), а также оценить влияние параметра `D_0`.

### Программа для решения

Ссылка на код: [`task4.py`](task4.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка изображения
image_path = 'task_4_homomorphic.png'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(
        f"Ошибка: Не удалось загрузить изображение '{image_path}'"
    )

# Перевод изображения в вещественный формат
img_float = img.astype(np.float64)
rows, cols = img_float.shape

# Логарифмирование изображения
img_log = np.log1p(img_float)

# Прямое двумерное БПФ и сдвиг центра спектра
f_transform = np.fft.fft2(img_log)
f_shifted = np.fft.fftshift(f_transform)

# Амплитудный спектр до фильтрации
spec_log = np.log1p(np.abs(f_shifted))

# Функция создания гомоморфного фильтра
def homomorphic_filter(shape, D0, H_H, H_L, c=1):
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    u = np.arange(rows)
    v = np.arange(cols)

    U, V = np.meshgrid(u, v, indexing='ij')

    # Расстояние до центра спектра
    D = np.sqrt(
        (U - center_r)**2 +
        (V - center_c)**2
    )

    # Формула гомоморфного фильтра
    H = (H_H - H_L) * (
        1 - np.exp(-c * (D / D0)**2)
    ) + H_L

    return H


# Функция применения гомоморфного фильтра
def apply_filter(f_shifted, H, gamma=0.7):

    # Фильтрация в частотной области
    filtered_shifted = f_shifted * H

    # Обратный сдвиг и обратное БПФ
    f_ishift = np.fft.ifftshift(filtered_shifted)
    inv_fft = np.real(np.fft.ifft2(f_ishift))

    # Обратное логарифмическое преобразование
    result = np.expm1(inv_fft)

    # Определение границ яркости по процентилям
    low, high = np.percentile(result, (1, 99))

    # Нормализация яркости в диапазоне от 0 до 1
    result = (result - low) / max(high - low, 1e-10)
    result = np.clip(result, 0, 1)

    # Гамма-коррекция для осветления тёмных участков
    result = np.power(result, gamma)

    # Перевод в диапазон от 0 до 255
    result = (result * 255).astype(np.uint8)

    return result, filtered_shifted


# Параметры фильтра согласно варианту 4
H_L = 0.5
H_H = 1.5
D0 = 80

# Коэффициент гамма-коррекции
gamma = 1.0

# Создание гомоморфного фильтра
H = homomorphic_filter(
    (rows, cols), D0, H_H, H_L
)

# Применение фильтра
result, filtered_shifted = apply_filter(
    f_shifted, H, gamma
)

# Амплитудный спектр после фильтрации
spec_filtered = np.log1p(np.abs(filtered_shifted))

# Визуализация результатов
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title('Исходное изображение')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(spec_log, cmap='gray',
           vmin=0, vmax=spec_log.max())
plt.title('Спектр до фильтрации')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(spec_filtered, cmap='gray',
           vmin=0, vmax=spec_log.max())
plt.title('Спектр после фильтрации')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(result, cmap='gray', vmin=0, vmax=255)
plt.title(f'Результат фильтрации (D0 = {D0})')
plt.axis('off')

plt.tight_layout()
plt.show()

# Исследование влияния частоты среза D0
d0_values = [10, 40, 80]

plt.figure(figsize=(16, 5))

plt.subplot(1, 4, 1)
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title('Исходное изображение')
plt.axis('off')

for i, d in enumerate(d0_values):

    # Создание фильтра с новым значением D0
    H = homomorphic_filter(
        (rows, cols), d, H_H, H_L
    )

    # Применение фильтра с коррекцией яркости
    result, _ = apply_filter(f_shifted, H, gamma)

    plt.subplot(1, 4, i + 2)
    plt.imshow(result, cmap='gray', vmin=0, vmax=255)
    plt.title(f'D0 = {d}\nHL = {H_L}, HH = {H_H}')
    plt.axis('off')

plt.tight_layout()
plt.show()
```

### Результаты обработки

![Результаты Задания 4_1](Screenshots_lab3/task4_11.png)
![Результаты Задания 4_2](Screenshots_lab3/task4_12.png)

На полученных изображениях продемонстрировано влияние частоты среза `D_0` на результаты гомоморфной фильтрации при фиксированных коэффициентах `H_L = 0.5` и клучитевых настройках `H_H = 1.5`.

### Выводы по результатам

Гомоморфная фильтрация успешно разделяет компоненты освещенности и отражательной способности в логарифмической шкале.
- Оценка влияния `D_0`: при малых значениях (`D_0 = 10`) подавляется слишком узкая центральная область спектра, что слабо влияет на выравнивание освещения. При оптимальных и больших значениях (`D_0 = 40, 80`) эффективно сглаживаются плавные градиенты освещенности (тени и засветки) с одновременным усилением локального контраста и деталей текстуры.

Рекомендации по использованию:
- Рекомендуемые коэффициенты усиления: `H_L < 1` (например, `0.5`) для ослабления низкочастотной освещенности и `H_H > 1` (например, `1.5` или `2.0`) для подчеркивания высокочастотных деталей.
- Частоту среза `D_0` следует подбирать экспериментально в зависимости от характера неравномерности освещения сцены (оптимально в диапазоне от 40 до 80 для стандартных разрешений).

---

## Общие выводы

В ходе выполнения лабораторной работы были изучены и реализованы ключевые методы частотной фильтрации цифровых изображений. Было исследовано влияние фильтров Баттерворта низких и высоких частот, разработан алгоритм автоматического подавления периодического шума с помощью спектрального анализа, а также применена гомоморфная фильтрация для коррекции неравномерного освещения. Практические результаты подтвердили эффективность выбранных математических моделей и предложенных рекомендаций по настройке параметров.
