# Математические и компьютерные методы обработки изображений

## Лабораторная работа № 4

#### Выполнил: Валиков Егор

#### Группа: 19

#### Вариант: 4

---

## Задание 1: Моделирование и фильтрация пространственного шума

### Задача

Добавить к полутоновому изображению экспоненциальный шум с параметром `a = 8`, применить заданный фильтр минимума размером `3 × 3` и предложить собственный метод восстановления. Сравнить результаты по метрикам PSNR, SSIM и RMSE.

### Программа для решения

Ссылка на код: [`task1.py`](task1.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity


# Расчет метрик качества относительно чистого эталона
def calculate_metrics(original, restored):
    rmse = np.sqrt(np.mean((original.astype(float) - restored.astype(float)) ** 2))
    psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float('inf')
    ssim = structural_similarity(original, restored, data_range=255)
    return rmse, psnr, ssim


def print_metrics(name, original, restored):
    rmse, psnr, ssim = calculate_metrics(original, restored)
    print(f'{name}: RMSE={rmse:.2f}, PSNR={psnr:.2f} дБ, SSIM={ssim:.4f}')

# Загрузка исходного изображения
image_path = 'task2.webp'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")

# Добавление экспоненциального шума, a = 8
rng = np.random.default_rng(42)
a = 8
noise = rng.exponential(scale=1 / a, size=img.shape)
noisy = np.clip(img.astype(float) / 255 + noise, 0, 1)
noisy = np.rint(noisy * 255).astype(np.uint8)

# Фильтр минимума 3x3 из таблицы
minimum = cv2.erode(noisy, np.ones((3, 3), np.uint8))

# Собственный фильтр: минимум + нелокальное усреднение
# Выбираем h по PSNR на данном эталоне
candidates = [(h, cv2.fastNlMeansDenoising(minimum, None, h, 7, 21))
              for h in (6, 8, 10, 12, 16)]
h, restored = min(candidates, key=lambda pair: calculate_metrics(img, pair[1])[0])
print(f'Выбранное h = {h}')
print_metrics('Зашумленное', img, noisy)
print_metrics('Минимум 3x3', img, minimum)
print_metrics('Минимум + NLM', img, restored)

plt.figure(figsize=(12, 9))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Оригинал')
plt.subplot(2, 2, 2)
plt.imshow(noisy, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Экспоненциальный шум')
plt.subplot(2, 2, 3)
plt.imshow(minimum, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Минимум 3x3')
plt.subplot(2, 2, 4)
plt.imshow(restored, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Минимум + NLM')
plt.tight_layout()
plt.savefig("result1.png", dpi=130)
plt.show()
```

### Результаты обработки

![Результаты Задания 1](Screenshots_lab4/result1.png)

На полученном изображении представлены исходная фотография автомобиля, результат добавления экспоненциального шума, результат фильтра минимума и результат комбинированного фильтра минимума с нелокальным усреднением (NLM).

Экспоненциальный шум моделируется в нормированном диапазоне яркости. Его математическое ожидание равно `1/a = 0.125`, а дисперсия — `1/a² = 0.015625`. Для воспроизводимости используется генератор случайных чисел с начальным значением `42`. Параметр `h` фильтра NLM выбирается по минимальному RMSE из значений `6, 8, 10, 12, 16`. В результате выбран `h = 16`.

| Изображение | PSNR, дБ | SSIM | RMSE |
|---|---:|---:|---:|
| Зашумленное | 16.38 | 0.4939 | 38.67 |
| Фильтр минимума 3×3 | 18.92 | 0.5748 | 28.87 |
| Минимум + NLM | 19.04 | 0.5440 | 28.48 |

В качестве условного исходного изображения использован файл `task2.webp`, который уже содержит собственный шум. Поэтому метрики характеризуют восстановление относительно этой фотографии после добавления новой помехи, а не относительно чистого эталона.

### Выводы по результатам

Фильтр минимума эффективно подавляет положительные выбросы яркости, характерные для экспоненциального шума, однако может затемнять изображение и искажать контуры. Дополнительное нелокальное усреднение уменьшило RMSE и повысило PSNR, но снизило SSIM относительно фильтра минимума. Следовательно, комбинированный метод лучше по критерию RMSE, но не по всем метрикам одновременно.

Рекомендации по использованию:
- Размер окна фильтра минимума следует выбирать с учетом масштаба деталей изображения.
- Параметр `h` следует подбирать по нескольким метрикам, учитывая сохранение структуры изображения.
- Для полноценного эксперимента желательно использовать чистое исходное изображение.

---

## Задание 2: Слепой анализ и устранение пространственного шума

### Задача

Провести визуальный анализ зашумленного изображения, построить гистограмму однородной области, оценить тип и параметры шума, выбрать фильтр и оценить качество восстановления.

### Программа для решения

Ссылка на код: [`task2.py`](task2.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity


# Расчет метрик качества относительно чистого эталона
def calculate_metrics(original, restored):
    rmse = np.sqrt(np.mean((original.astype(float) - restored.astype(float)) ** 2))
    psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float('inf')
    ssim = structural_similarity(original, restored, data_range=255)
    return rmse, psnr, ssim


def print_metrics(name, original, restored):
    rmse, psnr, ssim = calculate_metrics(original, restored)
    print(f'{name}: RMSE={rmse:.2f}, PSNR={psnr:.2f} дБ, SSIM={ssim:.4f}')

# Загрузка уже зашумленного изображения
image_path = 'task2.webp'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")

# Однородный участок неба: координаты для приложенного изображения
roi = img[0:35, 390:500]
values = roi.astype(float)
sigma = values.std(ddof=1)
centered = values - values.mean()
skewness = np.mean(centered ** 3) / max(np.mean(centered ** 2) ** 1.5, 1e-10)
print(f'Средняя яркость ROI: {values.mean():.2f}')
print(f'Оценка sigma: {sigma:.2f}; асимметрия: {skewness:.2f}')

# Приблизительно симметричный шум: NLM сохраняет контуры
h = max(1.0, float(sigma))
restored = cv2.fastNlMeansDenoising(img, None, h, 7, 21)
marked = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
cv2.rectangle(marked, (390, 0), (499, 34), (255, 0, 0), 2)

# Метрики только при наличии чистого эталона
from os.path import isfile
reference_path = 'original2.png'
if isfile(reference_path):
    reference = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if reference is None or reference.shape != img.shape:
        raise ValueError('Эталон должен иметь тот же размер и соответствовать исходной сцене.')
    print_metrics('До фильтрации', reference, img)
    print_metrics('После фильтрации', reference, restored)
else:
    print('PSNR, SSIM, RMSE: нет чистого эталона (original2.png).')

plt.figure(figsize=(12, 9))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Зашумленное изображение')
plt.subplot(2, 2, 2)
plt.hist(roi.ravel(), bins=40, edgecolor="black")
plt.xlabel("Яркость")
plt.ylabel("Частота")
plt.title('Гистограмма участка неба')
plt.subplot(2, 2, 3)
plt.imshow(marked, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Выбранный участок')
plt.subplot(2, 2, 4)
plt.imshow(restored, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.title('Результат NLM')
plt.tight_layout()
plt.savefig("result2.png", dpi=130)
plt.show()
```

### Результаты обработки

![Результаты Задания 2](Screenshots_lab4/result2.png)

На полученном скриншоте показаны зашумленная фотография автомобиля, гистограмма выбранного участка неба, положение этого участка и результат нелокального усреднения. Дополнительный шум не моделируется.

Для анализа выбрана область `img[0:35, 390:500]`.

| Характеристика | Значение |
|---|---:|
| Средняя яркость | 227.33 |
| Стандартное отклонение | 6.69 |
| Дисперсия (приблизительно) | 44.75 |
| Коэффициент асимметрии | -0.11 |

Близкая к симметричной форма распределения позволяет предположить гауссовский характер шума. Это приближенная оценка, поскольку яркость участка может быть неоднородной. Использован фильтр NLM с `h = 6.69`, размером шаблона `7` и размером окна поиска `21`.

Чистый эталон `original2.png` не предоставлен, поэтому PSNR, SSIM и RMSE не рассчитаны. Программа предусматривает их расчет до и после фильтрации при наличии эталона.

### Выводы по результатам

Нелокальное усреднение позволяет ослабить случайные колебания яркости с сохранением контуров. Анализ гистограммы однородной области дает предварительную оценку характеристик шума, но сам по себе не доказывает его распределение.

Рекомендации по использованию:
- Для оценки шума выбирать участки без выраженных границ и текстур.
- Параметр `h` выбирать в зависимости от оцененного стандартного отклонения.
- Для количественной оценки восстановления использовать чистый эталон той же сцены и размера.

---

## Задание 3: Моделирование и частотная фильтрация периодического шума

### Задача

Добавить две синусоидальные помехи с основной частотой `(u, v) = (10, 10)` и амплитудой `A = 40`, построить логарифмированный спектр Фурье, применить режекторный фильтр и вычислить метрики восстановления.

### Программа для решения

Ссылка на код: [`task3.py`](task3.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

# Режекторный фильтр Баттерворта (u — столбец, v — строка)
def create_notch_filter(shape, centers, D0=0.5, n=3):
    rows, cols = shape
    U, V = np.meshgrid(np.arange(cols) - cols // 2,
                       np.arange(rows) - rows // 2)
    H = np.ones(shape, dtype=np.float64)
    for u, v in centers:
        for sign in (-1, 1):
            D2 = (U - sign * u)**2 + (V - sign * v)**2
            H *= D2**n / (D2**n + D0**(2*n))
    return H

# Расчет метрик качества
def print_metrics(name, original, restored):
    rmse = np.sqrt(np.mean((original.astype(float) - restored.astype(float))**2))
    psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float('inf')
    ssim = structural_similarity(original, restored, data_range=255)
    print(f'{name}: PSNR={psnr:.2f} дБ, SSIM={ssim:.4f}, RMSE={rmse:.2f}')

# Загрузка исходного изображения
image_path = 'task2.webp'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")

# Моделирование двух синусоид (вариант 4)
rows, cols = img.shape
X, Y = np.meshgrid(np.arange(cols), np.arange(rows))
centers = [(10, 10), (-10, 10)]
noise = np.zeros(img.shape, dtype=np.float64)
for u, v in centers:
    noise += 40 * np.sin(2 * np.pi * (u * X / cols + v * Y / rows))
# Сохраняем вещественные значения до фильтрации.
# Ограничение яркости применяется только для отображения.
noisy = img.astype(np.float64) + noise

# Режекторная фильтрация
f_shifted = np.fft.fftshift(np.fft.fft2(noisy))
H = create_notch_filter(img.shape, centers)
filtered_shifted = f_shifted * H
result = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shifted)))
result = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
print_metrics('До фильтрации (без насыщения)', img, noisy)
print_metrics('После фильтрации', img, result)
cv2.imwrite('restored3.png', result)

# Визуализация результатов
spectrum = np.log1p(np.abs(f_shifted))
spectrum_filtered = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(result))))
rows, cols = img.shape
plt.figure(figsize=(12, 9))
plt.subplot(2, 2, 1)
plt.imshow(noisy, cmap='gray', vmin=0, vmax=255)
plt.title('Зашумленное изображение')
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(spectrum, cmap='gray', vmin=0, vmax=spectrum.max(), interpolation='nearest')
plt.xlim(cols//2-35, cols//2+35)
plt.ylim(rows//2+35, rows//2-35)
for u, v in centers:
    plt.scatter([cols//2+u, cols//2-u], [rows//2+v, rows//2-v],
                facecolors='none', edgecolors='red', s=60)
plt.title('Спектр до фильтрации (центр)')
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(spectrum_filtered, cmap='gray', vmin=0, vmax=spectrum.max(), interpolation='nearest')
plt.xlim(cols//2-35, cols//2+35)
plt.ylim(rows//2+35, rows//2-35)
plt.title('Спектр восстановленного изображения')
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(result, cmap='gray', vmin=0, vmax=255)
plt.title('Восстановленное изображение')
plt.axis('off')
plt.tight_layout()
plt.savefig('result3.png', dpi=130)
plt.show()
```

### Результаты обработки

![Результаты Задания 3](Screenshots_lab4/result3.png)

На полученном скриншоте представлены зашумленное изображение автомобиля, центральная область спектра с отмеченными пиками, спектр восстановленного изображения и результат фильтрации.

| Синусоида | u | v | A |
|---|---:|---:|---:|
| Первая | 10 | 10 | 40 |
| Вторая | -10 | 10 | 40 |

Координата `u` соответствует столбцам, `v` — строкам. Для двух синусоид образуются четыре симметричных пика. Используется режекторный фильтр Баттерворта с `D0 = 0.5` и порядком `n = 3`. В каждой точке подавления его передаточная функция равна нулю.

Зашумленный массив сохраняется в формате `float64` без ограничения яркости до фильтрации. Это предотвращает потерю информации и возникновение дополнительных гармоник вследствие насыщения. Ограничение диапазона применяется для отображения и при формировании конечного изображения.

| Изображение | PSNR, дБ | SSIM | RMSE |
|---|---:|---:|---:|
| До фильтрации (без насыщения) | 16.09 | 0.5626 | 40.00 |
| После фильтрации | 45.47 | 0.9970 | 1.36 |

Метрики рассчитаны относительно `task2.webp` как условного эталона с диапазоном яркости 255. Значения до фильтрации получены для вещественного массива, а не для обрезанного изображения на скриншоте.

### Выводы по результатам

Режекторный фильтр Баттерворта позволил подавить четыре шумовых пика и практически восстановить изображение до состояния перед добавлением периодической помехи. Высокое значение SSIM и уменьшение RMSE подтверждают сохранение структуры фотографии. Исходный пространственный шум автомобиля при этом не является целью данной фильтрации.

Рекомендации по использованию:
- Учитывать обе симметричные частоты каждой синусоиды.
- Использовать узкую область подавления для сохранения полезных частот.
- Не ограничивать яркость искусственно зашумленного массива до выполнения частотной фильтрации, если моделируется линейное сложение сигнала и шума.

---

## Задание 4: Выделение и устранение периодического шума

### Задача

Проанализировать спектр уже зашумленного изображения, определить координаты шумовых пиков, спроектировать режекторный фильтр и восстановить изображение с минимальными остаточными дефектами.

### Программа для решения

Ссылка на код: [`task4.py`](task4.py)

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

# Режекторный фильтр Баттерворта (u — столбец, v — строка)
def create_notch_filter(shape, centers, D0=0.5, n=3):
    rows, cols = shape
    U, V = np.meshgrid(np.arange(cols) - cols // 2,
                       np.arange(rows) - rows // 2)
    H = np.ones(shape, dtype=np.float64)
    for u, v in centers:
        for sign in (-1, 1):
            D2 = (U - sign * u)**2 + (V - sign * v)**2
            H *= D2**n / (D2**n + D0**(2*n))
    return H

# Расчет метрик качества
def print_metrics(name, original, restored):
    rmse = np.sqrt(np.mean((original.astype(float) - restored.astype(float))**2))
    psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float('inf')
    ssim = structural_similarity(original, restored, data_range=255)
    print(f'{name}: PSNR={psnr:.2f} дБ, SSIM={ssim:.4f}, RMSE={rmse:.2f}')

# Загрузка уже зашумленного изображения
image_path = 'task4.webp'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")
noisy = img.copy()
rows, cols = img.shape
centers = [(10, 10), (12, 12)]
# Оценка амплитуд и фаз синусоид по ненасыщенным пикселям
Y, X = np.indices(img.shape)
basis = []
for u, v in centers:
    phase = 2 * np.pi * (u * X / cols + v * Y / rows)
    basis.extend([np.sin(phase), np.cos(phase)])
B = np.stack(basis, axis=-1)
values = img.astype(float)
As, zs = [], []
for axis in (0, 1):
    for lag in (1, 2, 3):
        a = np.take(values, range(lag, img.shape[axis]), axis=axis)
        b = np.take(values, range(img.shape[axis] - lag), axis=axis)
        valid = (a > 7) & (a < 248) & (b > 7) & (b < 248)
        diff = (np.take(B, range(lag, img.shape[axis]), axis=axis)
                - np.take(B, range(img.shape[axis] - lag), axis=axis))
        As.append(diff[valid])
        zs.append((a - b)[valid])
A = np.concatenate(As)
z = np.concatenate(zs)
coef = np.linalg.lstsq(A, z, rcond=None)[0]
for i in range(6):
    w = np.sqrt(1 / np.maximum(1, np.abs(z - A @ coef) / 3))
    coef = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
noise = B @ coef
for i, (u, v) in enumerate(centers):
    print(f'Пик ({u}, {v}), A = {np.hypot(*coef[2*i:2*i+2]):.2f}')

# Восстановление насыщенных участков
corrected = values - noise
low = (values < 8) & (noise < 0)
high = (values > 247) & (noise > 0)
mask = low | high
x = cv2.inpaint(np.clip(corrected, 0, 255).astype(np.float32),
                mask.astype(np.uint8), 3, cv2.INPAINT_NS).astype(float)

# Итерационное восстановление только поврежденных пикселей
from skimage.restoration import denoise_tv_chambolle
for i in range(100):
    y = denoise_tv_chambolle(x, weight=4, max_num_iter=12, eps=1e-4)
    x[mask] = y[mask]
    x[low] = np.minimum(x[low], corrected[low] + 3)
    x[high] = np.maximum(x[high], corrected[high] - 3)
    x = np.clip(x, 0, 255)

# Режекторный фильтр на восстановленной линейной модели
f_shifted = np.fft.fftshift(np.fft.fft2(noisy))
H = create_notch_filter(img.shape, centers)
linearized = x + noise
filtered_shifted = np.fft.fftshift(np.fft.fft2(linearized)) * H
result = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shifted)))
result = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
cv2.imwrite('restored4.png', result)

# Метрики только при наличии чистого эталона
from os.path import isfile
reference_path = 'original4.png'
if isfile(reference_path):
    reference = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if reference is None or reference.shape != img.shape:
        raise ValueError('Некорректный эталон')
    print_metrics('До фильтрации', reference, noisy)
    print_metrics('После фильтрации', reference, result)
else:
    print('Нет чистого эталона: PSNR, SSIM и RMSE не вычисляются.')

# Визуализация результатов
spectrum = np.log1p(np.abs(f_shifted))
spectrum_filtered = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(result))))
rows, cols = img.shape
plt.figure(figsize=(12, 9))
plt.subplot(2, 2, 1)
plt.imshow(noisy, cmap='gray', vmin=0, vmax=255)
plt.title('Зашумленное изображение')
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(spectrum, cmap='gray', vmin=0, vmax=spectrum.max(), interpolation='nearest')
plt.xlim(cols//2-35, cols//2+35)
plt.ylim(rows//2+35, rows//2-35)
for u, v in centers:
    plt.scatter([cols//2+u, cols//2-u], [rows//2+v, rows//2-v],
                facecolors='none', edgecolors='red', s=60)
plt.title('Спектр до фильтрации (центр)')
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(spectrum_filtered, cmap='gray', vmin=0, vmax=spectrum.max(), interpolation='nearest')
plt.xlim(cols//2-35, cols//2+35)
plt.ylim(rows//2+35, rows//2-35)
plt.title('Спектр восстановленного изображения')
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(result, cmap='gray', vmin=0, vmax=255)
plt.title('Восстановленное изображение')
plt.axis('off')
plt.tight_layout()
plt.savefig('result4.png', dpi=130)
plt.show()
```

### Результаты обработки

![Результаты Задания 4](Screenshots_lab4/result4.png)

На полученном скриншоте показаны исходная фотография лося с диагональными полосами, спектр с отмеченными шумовыми пиками, спектр восстановленного изображения и результат обработки.

На центрированном спектре выделены две пары пиков: `(10, 10)`, `(-10, -10)`, `(12, 12)`, `(-12, -12)`. Оцененные по ненасыщенным пикселям амплитуды обеих синусоид составили `39.58`. Амплитуды и фазы оцениваются методом наименьших квадратов с итерационным взвешиванием разностей соседних пикселей.

Применены следующие параметры и методы:
- Режекторный фильтр Баттерворта: `D0 = 0.5`, `n = 3`.
- Первичное восстановление насыщенных участков методом `cv2.inpaint()` с радиусом `3`.
- Итерационное восстановление поврежденных пикселей методом полной вариации (TV): `100` внешних итераций, `weight = 4`.
- Режекторная фильтрация реконструированной линейной модели и обратное БПФ.

Чистый эталон `original4.png` отсутствует. Метрики PSNR, SSIM и RMSE не рассчитаны; код содержит их расчет при наличии соответствующего эталона.

### Выводы по результатам

Подавление основных шумовых частот уменьшает диагональные полосы. Дополнительное восстановление насыщенных участков позволяет уменьшить остаточные следы помех, возникающие при ограничении яркости. Полностью восстановить утраченную информацию без чистого эталона невозможно, поэтому выбранные параметры нельзя считать доказанно оптимальными по количественным метрикам.

Рекомендации по использованию:
- Определять координаты пиков по спектру конкретного изображения, а не переносить параметры моделирования из предыдущего задания.
- Использовать узкий режекторный фильтр, чтобы не размывать полезные детали.
- При наличии насыщения применять дополнительное восстановление поврежденных областей.

---

## Общие выводы

В ходе выполнения лабораторной работы были изучены методы моделирования, анализа и устранения пространственного и периодического шумов. Для пространственного шума реализованы фильтр минимума и нелокальное усреднение, а для периодических помех — режекторный фильтр Баттерворта. Исследовано влияние ограничения диапазона яркости на восстановление изображения и применена дополнительная реконструкция поврежденных областей.

Количественная оценка проводилась с помощью PSNR, SSIM и RMSE в заданиях с известным изображением до моделирования помехи. В задании 1 комбинированный фильтр улучшил PSNR и RMSE, но уступил фильтру минимума по SSIM. В задании 3 удалось получить практически полное восстановление относительно условного исходного изображения. В заданиях 2 и 4 выполнен визуальный анализ; для завершения количественной оценки необходимы чистые эталоны. Полученные результаты показывают важность выбора фильтра с учетом природы шума и сохранения полезных деталей изображения.
