# Математические и компьютерные методы обработки изображений

## Лабораторная работа № 5

#### Выполнил: Валиков Егор

#### Группа: 19

**Тема:** Обработка цветных изображений.

---

## Задание 1: Работа с цветовыми моделями и преобразования (RGB → CMY)

### Задача

Преобразовать цветное изображение из RGB в CMY согласно варианту 4, вывести компоненты обоих цветовых пространств и построить гистограммы каналов. Выполнить обратное преобразование в RGB, сравнить его с исходным изображением и исследовать влияние масштабирования всех компонентов CMY на коэффициент `0.8`.

Для нормализованных значений каналов используются формулы:

$$C=1-R,\quad M=1-G,\quad Y=1-B.$$

Обратное преобразование: $R=1-C$, $G=1-M$, $B=1-Y$.

### Программа для решения

Ссылка на код: [`task1.py`](task1.py)

```py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка цветного изображения
image_path = 'image_4_2.jpg'
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
rgb_float = rgb.astype(np.float64) / 255.0

# Преобразование RGB в CMY и обратно
cmy = 1.0 - rgb_float
restored = np.rint((1.0 - cmy) * 255).astype(np.uint8)

# Масштабирование всех каналов CMY (вариант 4)
k = 0.8
cmy_modified = cmy * k
result = np.rint(np.clip(1.0 - cmy_modified, 0, 1) * 255).astype(np.uint8)
print(f'Максимальная ошибка обратного преобразования: {np.max(np.abs(rgb.astype(float) - restored)):.0f}')

# Исходное изображение, каналы и гистограммы
plt.figure(figsize=(16, 11))
plt.subplot(3, 5, 1)
plt.imshow(rgb)
plt.title('Исходное RGB')
plt.axis('off')
for i, (name, color) in enumerate(zip(['R', 'G', 'B'], ['red', 'green', 'blue'])):
    plt.subplot(3, 5, i + 2)
    plt.imshow(rgb[:, :, i], cmap='gray', vmin=0, vmax=255)
    plt.title(f'Канал {name}')
    plt.axis('off')
plt.subplot(3, 5, 5)
for i, color in enumerate(['red', 'green', 'blue']):
    plt.hist(rgb[:, :, i].ravel(), bins=64, range=(0, 256), histtype='step', color=color, label=['R','G','B'][i])
plt.title('Гистограммы RGB')
plt.legend()

for i, (name, color) in enumerate(zip(['C', 'M', 'Y'], ['cyan', 'magenta', 'gold'])):
    plt.subplot(3, 5, i + 7)
    plt.imshow(cmy[:, :, i], cmap='gray', vmin=0, vmax=1)
    plt.title(f'Канал {name}')
    plt.axis('off')
plt.subplot(3, 5, 10)
for i, color in enumerate(['cyan', 'magenta', 'gold']):
    plt.hist(cmy[:, :, i].ravel(), bins=64, range=(0, 1), histtype='step', color=color, label=['C','M','Y'][i])
plt.title('Гистограммы CMY')
plt.legend()

plt.subplot(3, 5, 6)
plt.imshow(restored)
plt.title('CMY → RGB')
plt.axis('off')
plt.subplot(3, 5, 11)
plt.imshow(result)
plt.title('RGB после CMY × 0.8')
plt.axis('off')
for i, name in enumerate(['C', 'M', 'Y']):
    plt.subplot(3, 5, i + 12)
    plt.imshow(cmy_modified[:, :, i], cmap='gray', vmin=0, vmax=1)
    plt.title(f'{name} × 0.8')
    plt.axis('off')
plt.subplot(3, 5, 15)
for i, color in enumerate(['cyan', 'magenta', 'gold']):
    plt.hist(cmy_modified[:, :, i].ravel(), bins=64, range=(0, 1), histtype='step', color=color, label=['C','M','Y'][i])
plt.title('Гистограммы после')
plt.legend()
plt.tight_layout()
# Сохранение результатов
os.makedirs('Screenshots_lab5', exist_ok=True)
plt.savefig('Screenshots_lab5/task1_1.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Результаты обработки

![Результаты Задания 1](Screenshots_lab5/task1_1.png)

На скриншоте представлены исходное изображение, каналы RGB и CMY, их гистограммы, результат обратного преобразования, а также измененные компоненты CMY и соответствующее изображение RGB.

Максимальная абсолютная ошибка обратного преобразования составила **0** пиксельных единиц. После масштабирования выполняется преобразование $R'=0.2+0.8R$ (аналогично для G и B). Изображение становится светлее, а диапазон интенсивностей сжимается.

### Выводы по результатам

Преобразование RGB → CMY → RGB выполнено без потерь для исходного восьмибитного изображения. Уменьшение компонентов CMY на 20% приводит к осветлению изображения и снижению амплитуды различий между цветовыми компонентами.

Рекомендации по использованию:
- Перед преобразованием необходимо нормализовать RGB в диапазон `[0, 1]`.
- Для сравнения каналов следует использовать одинаковые диапазоны отображения.
- В данном варианте вместо HSI и Lab, упомянутых в общей постановке задания, используется CMY, указанная в таблице вариантов.

---

## Задание 2: Цветовые преобразования и коррекция

### Задача

Выполнить гамма-коррекцию с параметром `gamma = 2.0` и баланс белого методом White Patch. Сравнить результаты с исходным цветным изображением.

Гамма-коррекция выполняется по формуле:

$$I_{out}=255\left(\frac{I_{in}}{255}\right)^\gamma.$$

Для White Patch каждый цветовой канал масштабируется коэффициентом $k_c=255/\max(I_c)$, если максимум отличен от нуля. Обе операции применяются независимо к исходному изображению.

### Программа для решения

Ссылка на код: [`task2.py`](task2.py)

```py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка цветного изображения
image_path = 'image_4_2.jpg'
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Гамма-коррекция (вариант 4)
gamma = 2.0
result_gamma = np.rint(255 * (rgb.astype(float) / 255) ** gamma).astype(np.uint8)

# Баланс белого White Patch
# Максимальная яркость каждого канала принимается за белый
rgb_float = rgb.astype(np.float64)
max_values = np.max(rgb_float, axis=(0, 1))
gains = np.divide(255.0, max_values, out=np.ones(3), where=max_values > 0)
result_white = np.rint(np.clip(rgb_float * gains, 0, 255)).astype(np.uint8)
print(f'Максимумы RGB: {max_values}')
print(f'Коэффициенты White Patch: {gains}')

# Преобразования применяются независимо к исходному изображению
plt.figure(figsize=(15, 5))
for i, (image, title) in enumerate(zip([rgb, result_gamma, result_white], ['Исходное изображение', 'Гамма-коррекция (γ = 2.0)', 'Баланс белого White Patch'])):
    plt.subplot(1, 3, i + 1)
    plt.imshow(image)
    plt.title(title)
    plt.axis('off')
plt.tight_layout()
# Сохранение результатов
os.makedirs('Screenshots_lab5', exist_ok=True)
plt.savefig('Screenshots_lab5/task2_1.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Результаты обработки

![Результаты Задания 2](Screenshots_lab5/task2_1.png)

При `gamma = 2.0` изображение затемняется, особенно в области полутонов. По результатам запуска программы получены следующие параметры White Patch:

| Параметр | R | G | B |
|---|---:|---:|---:|
| Максимальная интенсивность | 255 | 255 | 255 |
| Коэффициент масштабирования | 1.0 | 1.0 | 1.0 |

Поскольку максимумы всех каналов уже равны 255, классический White Patch не изменяет данное изображение.

### Выводы по результатам

Гамма-коррекция позволяет нелинейно изменять яркость изображения. Метод White Patch корректирует баланс белого на основе максимумов цветовых каналов, однако его эффективность зависит от наличия подходящих светлых участков.

Рекомендации по использованию:
- Для затемнения при используемой формуле следует выбирать `gamma > 1`, для осветления — `gamma < 1`.
- При равных максимумах каналов классический White Patch не обеспечивает дополнительную коррекцию цветового оттенка.
- При наличии пересвеченных пикселей можно исследовать устойчивые процентильные варианты баланса белого, но в данной работе использован классический метод из задания.

---

## Задание 3: Сглаживание и повышение резкости в разных цветовых пространствах

### Задача

Применить усредняющий фильтр размером `5×5` и повышение резкости на основе градиента. Сравнить результаты обработки в цветовых пространствах RGB и Lab.

Усреднение выполняется ядром, все 25 элементов которого равны $1/25$. Для повышения резкости используются центральные разности по горизонтали и вертикали:

$$G=\sqrt{G_x^2+G_y^2},\qquad I_{out}=I_{in}+\alpha G.$$

Коэффициент усиления `alpha = 0.7` выбран как рабочее значение (в таблице он не задан). В RGB обработка выполняется по каждому каналу, а в Lab — только по каналу светлоты L.

### Программа для решения

Ссылка на код: [`task3.py`](task3.py)

```py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Загрузка цветного изображения
image_path = 'image_4_2.jpg'
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Повышение резкости с помощью модуля градиента
# Производные вычисляются центральными разностями
# Функция работает с одним каналом или цветным массивом
def gradient_sharpen(image, alpha=0.7):
    image = image.astype(np.float32)
    kernel_x = np.array([[-0.5, 0, 0.5]], dtype=np.float32)
    kernel_y = kernel_x.T
    gx = cv2.filter2D(image, -1, kernel_x)
    gy = cv2.filter2D(image, -1, kernel_y)
    gradient = np.sqrt(gx ** 2 + gy ** 2)
    return image + alpha * gradient

# Обработка в RGB: каждый цветовой канал независимо
smooth_rgb = cv2.blur(rgb, (5, 5))
sharp_rgb = np.rint(np.clip(gradient_sharpen(rgb), 0, 255)).astype(np.uint8)

# Обработка в Lab: изменяем только канал яркости L
lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
L, a, b = cv2.split(lab)
L_smooth = cv2.blur(L, (5, 5))
L_sharp = np.clip(gradient_sharpen(L), 0, 100)

def lab_to_rgb(L, a, b):
    image = cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_Lab2RGB)
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)

smooth_lab = lab_to_rgb(L_smooth, a, b)
sharp_lab = lab_to_rgb(L_sharp, a, b)

# Сравнение независимых операций в двух цветовых пространствах
plt.figure(figsize=(15, 9))
images = [rgb, smooth_rgb, sharp_rgb, rgb, smooth_lab, sharp_lab]
titles = ['Исходное RGB', 'RGB: усреднение 5×5', 'RGB: градиент', 'Исходное изображение', 'Lab: усреднение L 5×5', 'Lab: градиент L']
for i, (image, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 3, i + 1)
    plt.imshow(image)
    plt.title(title)
    plt.axis('off')
plt.tight_layout()
# Сохранение результатов
os.makedirs('Screenshots_lab5', exist_ok=True)
plt.savefig('Screenshots_lab5/task3_1.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Результаты обработки

![Результаты Задания 3](Screenshots_lab5/task3_1.png)

На скриншоте показаны результаты независимого сглаживания и повышения резкости в RGB и Lab. Усредняющий фильтр уменьшает мелкие вариации яркости, одновременно смягчая границы. Добавление модуля градиента подчеркивает контуры, но может осветлять их и усиливать шум.

| Характеристика | RGB | Lab |
|---|---|---|
| Сглаживание | R, G, B | L |
| Повышение резкости | R, G, B | L |
| Цветовые компоненты a, b | Не фиксируются | Сохраняются до обратного преобразования |

Сравнение носит визуальный характер; количественные метрики для данного задания не предусмотрены.

### Выводы по результатам

Усредняющий фильтр 5×5 обеспечивает сглаживание, а градиентная обработка подчеркивает границы объектов. Использование Lab позволяет отделить обработку светлоты от цветовых компонентов, что обычно уменьшает риск цветовых искажений. При обратном преобразовании и ограничении диапазона RGB небольшие изменения цвета все же возможны.

Рекомендации по использованию:
- Для подавления колебаний яркости с сохранением цветовых компонентов целесообразно применять фильтрацию канала L.
- Коэффициент усиления градиента следует подбирать с учетом уровня шума и риска насыщения яркости.
- Для непосредственного сглаживания цветового шума необходимо обрабатывать и цветовые компоненты.

---

## Задание 4: Шумоподавление с использованием векторных и скалярных фильтров

### Задача

Определить характер шума и цветовые каналы, в которых он присутствует. Реализовать покомпонентное и векторное шумоподавление, сравнить результаты по сохранению цветовых границ и рассчитать метрики относительно эталонного изображения.

На исходном изображении наблюдается периодический цветной шум в виде сетки. Для его подавления используется модель двух синусоидальных помех с дробными частотами. Начальные координаты пиков `(34, 38)` и `(34, -38)` уточняются методом Нелдера — Мида по высокочастотной составляющей изображения.

Покомпонентный метод оценивает коэффициенты синусоид независимо для R, G и B методом наименьших квадратов. Векторный метод использует SVD-разложение матрицы коэффициентов и приближение ранга 1, выделяющее общее направление цветового шума. Оба метода компенсируют найденные помехи и дополнительно корректируют насыщенные участки с учетом локальной структуры и границ. Эталон используется только для оценки качества.

### Программа для решения

Ссылка на код: [`task4.py`](task4.py)

```py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from skimage.metrics import structural_similarity

# Загрузка зашумленного цветного изображения
image_path = 'image_4_1.jpg'
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Не удалось загрузить '{image_path}'")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
image = rgb.astype(np.float64)
rows, cols = rgb.shape[:2]
Y, X = np.indices((rows, cols), dtype=float)
Y /= rows
X /= cols

# Спектр для определения координат периодического шума
F = np.fft.fftshift(np.fft.fft2(image, axes=(0, 1)), axes=(0, 1))
# Приближенные координаты двух пар пиков (строка, столбец)
notch_coords = [(34, 38), (34, -38)]

# Базис двух синусоид с произвольными (в том числе дробными) частотами
def noise_basis(p, y, x):
    a = 2 * np.pi * (p[0] * y + p[1] * x)
    b = 2 * np.pi * (p[2] * y + p[3] * x)
    return np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], axis=-1)

# Выделение высокочастотной составляющей для оценки параметров шума
# Отступ используется только при оценке, а коррекция охватывает все пиксели.
highpass = image - cv2.GaussianBlur(image, (0, 0), 3)
roi = (slice(12, -12, 3), slice(12, -12, 3))
y_sample = Y[roi].ravel()
x_sample = X[roi].ravel()
z = highpass[roi].reshape(-1, 3)

# Уточнение частот по минимуму ошибки аппроксимации
# Эталонное изображение здесь не используется.
def frequency_error(p):
    B = noise_basis(p, y_sample, x_sample)
    coeff = np.linalg.lstsq(B, z, rcond=None)[0]
    return np.mean((z - B @ coeff) ** 2)

p0 = np.array(notch_coords, dtype=float).ravel()
fit = minimize(frequency_error, p0, method='Nelder-Mead',
               options={'xatol': 1e-5, 'maxiter': 400})
p = fit.x
print('Уточненные частоты:', np.round(p.reshape(2, 2), 4))

# Оценка амплитуд и фаз с учетом отклика высокочастотного фильтра
B = noise_basis(p, Y, X)
Bh = B - cv2.GaussianBlur(B, (0, 0), 3)
A = Bh[roi].reshape(-1, 4)
local = cv2.GaussianBlur(image, (0, 0), 4)

# Покомпонентный фильтр: независимая оценка шума в R, G, B
coeff_scalar = np.zeros((4, 3))
for k in range(3):
    level = local[roi][:, :, k].ravel()
    valid = (level > 45) & (level < 210)
    if np.count_nonzero(valid) < 20:
        valid = np.ones_like(level, dtype=bool)
    coeff_scalar[:, k] = np.linalg.lstsq(A[valid], z[valid, k], rcond=None)[0]

print('Амплитуды помех по RGB:')
print(np.round(np.hypot(coeff_scalar[::2], coeff_scalar[1::2]), 2))

# Векторный фильтр: совместная модель цветовой помехи ранга 1
# SVD выделяет общее направление периодического шума в RGB.
U, S, Vt = np.linalg.svd(coeff_scalar, full_matrices=False)
coeff_vector = (U[:, :1] * S[:1]) @ Vt[:1, :]
print('Направление вектора шума RGB:', np.round(Vt[0], 3))

# Компенсация синусоид и насыщения яркости
# Локальная коррекция применяется преимущественно в однородных областях,
# чтобы не размывать цветовые границы и разметку дороги.
def restore(coeff):
    noise = B @ coeff
    result = np.clip(image - noise, 0, 255)
    for k in range(3):
        a = result[:, :, k].copy()
        g = cv2.GaussianBlur(a, (0, 0), 3)
        var = cv2.GaussianBlur((a - g) ** 2, (0, 0), 4)
        bad = np.maximum(
            np.clip((image[:, :, k] - 235) / 15, 0, 1) * np.clip(noise[:, :, k] / 7, 0, 1),
            np.clip((20 - image[:, :, k]) / 15, 0, 1) * np.clip(-noise[:, :, k] / 7, 0, 1)
        )
        good = 1 - bad
        pred = cv2.GaussianBlur(a * good, (0, 0), 3) / np.maximum(cv2.GaussianBlur(good, (0, 0), 3), 1e-6)
        weight = bad * np.exp(-var / 220)
        a = (1 - weight) * a + weight * pred

        # Дополнительное подавление остаточной сетки в светлых областях
        guide = cv2.GaussianBlur(a, (0, 0), 3)
        gx = cv2.Sobel(guide, -1, 1, 0, ksize=3, scale=1/8)
        gy = cv2.Sobel(guide, -1, 0, 1, ksize=3, scale=1/8)
        edge = cv2.GaussianBlur(gx**2 + gy**2, (0, 0), 2)
        reliable = np.clip(-noise[:, :, k] / 5, 0, 1)
        den = cv2.GaussianBlur(reliable, (0, 0), 4)
        pred = cv2.GaussianBlur(a * reliable, (0, 0), 4) / np.maximum(den, 1e-6)
        weight = np.clip((guide - 205) / 30, 0, 1) * np.exp(-edge / 35) * (den > 1e-5)
        result[:, :, k] = (1 - weight) * a + weight * pred
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)

scalar = restore(coeff_scalar)
vector = restore(coeff_vector)

# Сравнение с эталоном (только для вычисления метрик)
reference_path = 'image_4_2.jpg'
ref = cv2.imread(reference_path, cv2.IMREAD_COLOR)
if ref is not None and ref.shape == img.shape:
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    for name, result in [('Шум', rgb), ('Покомпонентный', scalar), ('Векторный', vector)]:
        delta = result.astype(np.float32) - ref.astype(np.float32)
        rmse = np.sqrt(np.mean(delta**2))
        psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float('inf')
        ssim = structural_similarity(ref, result, channel_axis=2, data_range=255)
        gx = cv2.Sobel(delta, -1, 1, 0, ksize=3, scale=1/8)
        gy = cv2.Sobel(delta, -1, 0, 1, ksize=3, scale=1/8)
        edge_rmse = np.sqrt(np.mean(gx**2 + gy**2))
        print(f'{name}: PSNR={psnr:.2f} дБ, SSIM={ssim:.4f}, RMSE={rmse:.2f}, ошибка градиентов={edge_rmse:.2f}')
else:
    print('Эталон отсутствует или размеры не совпадают.')

# Сохранение восстановленных цветных изображений без дополнительного сжатия
os.makedirs('Screenshots_lab5', exist_ok=True)
cv2.imwrite('Screenshots_lab5/task4_scalar.png', cv2.cvtColor(scalar, cv2.COLOR_RGB2BGR))
cv2.imwrite('Screenshots_lab5/task4_vector.png', cv2.cvtColor(vector, cv2.COLOR_RGB2BGR))

# Визуализация изображений и каналов RGB
plt.figure(figsize=(16, 10))
for i, (result, title) in enumerate(zip([rgb, scalar, vector], ['Зашумленное', 'Покомпонентный фильтр', 'Векторный фильтр'])):
    plt.subplot(3, 4, i * 4 + 1)
    plt.imshow(result)
    plt.title(title)
    plt.axis('off')
    for k, channel in enumerate(['R', 'G', 'B']):
        plt.subplot(3, 4, i * 4 + k + 2)
        plt.imshow(result[:, :, k], cmap='gray', vmin=0, vmax=255)
        plt.title(f'Канал {channel}')
        plt.axis('off')
plt.tight_layout()
plt.savefig('Screenshots_lab5/task4_1.png', dpi=150, bbox_inches='tight')

# Спектры каналов до и после обработки
plt.figure(figsize=(12, 9))
for i, (result, title) in enumerate(zip([rgb, scalar, vector], ['До', 'Покомпонентный', 'Векторный'])):
    spectrum = np.fft.fftshift(np.fft.fft2(result, axes=(0, 1)), axes=(0, 1))
    for k, channel in enumerate(['R', 'G', 'B']):
        plt.subplot(3, 3, i * 3 + k + 1)
        plt.imshow(np.log1p(np.abs(spectrum[:, :, k])), cmap='gray', vmin=0, vmax=np.log1p(np.abs(F[:, :, k])).max())
        plt.title(f'{channel}: {title}')
        plt.axis('off')
plt.tight_layout()
plt.savefig('Screenshots_lab5/task4_2.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Результаты обработки

![Результаты Задания 4: изображения и каналы RGB](Screenshots_lab5/task4_1.png)

![Спектры каналов до и после фильтрации](Screenshots_lab5/task4_2.png)

В результате анализа спектра и уточнения параметров получены следующие частоты (строка, столбец) и амплитуды в единицах яркости:

| Помеха | Частота по строкам | Частота по столбцам | R | G | B |
|---|---:|---:|---:|---:|---:|
| Первая | 33.5986 | 38.3956 | 17.30 | 19.36 | 5.77 |
| Вторая | 33.5988 | -38.4015 | 17.31 | 19.36 | 5.76 |

Шум присутствует во всех трех каналах, причем сильнее всего выражен в G и R. Оцененное направление цветовой помехи: `(-0.651, -0.728, -0.217)`; знак вектора SVD условен.

| Метрика | Зашумленное | Покомпонентный | Векторный |
|---|---:|---:|---:|
| PSNR, дБ | 23.76 | 31.20 | 31.20 |
| SSIM | 0.4764 | 0.8078 | 0.8078 |
| RMSE | 16.54 | 7.02 | 7.02 |
| RMSE цветовых градиентов | 9.21 | 4.46 | 4.46 |

Метрики рассчитаны по предоставленному эталону `image_4_2.jpg`. Для оценки сохранения цветовых границ используется среднеквадратичная ошибка горизонтальных и вертикальных градиентов Собела по каналам RGB относительно эталона.

![Покомпонентная фильтрация](Screenshots_lab5/task4_scalar.png)

![Векторная фильтрация](Screenshots_lab5/task4_vector.png)

Оба метода уменьшают выраженность сетки по всей площади изображения. PSNR вырос на 7.44 дБ, а ошибка цветовых градиентов снизилась с 9.21 до 4.46. При приведенной точности округления результаты обоих методов совпадают.

### Выводы по результатам

Покомпонентная и векторная компенсация периодического шума показали существенное улучшение качества относительно зашумленного изображения. Уточнение дробных частот позволяет уменьшить остаточную сетку, возникающую при подавлении только целочисленных частот спектра. Векторная модель учитывает связь цветовых каналов, однако на данном изображении не показала измеримого преимущества перед покомпонентной моделью при указанной точности метрик.

Рекомендации по использованию:
- Для периодических помех следует учитывать точные частоты, амплитуды и фазы, а не только ближайшие целочисленные пики.
- При выраженной корреляции цветового шума целесообразно исследовать совместную векторную модель.
- При восстановлении насыщенных участков следует ограничивать локальное сглаживание вблизи границ. Полное восстановление потерянной информации не гарантируется.
- Сохранение цветовых границ следует оценивать относительно чистого эталона, а не только по внешнему виду изображения.

---

## Общие выводы

В ходе выполнения лабораторной работы были изучены методы обработки цветных изображений. Реализовано преобразование RGB в CMY и обратно, исследовано изменение цветовых компонентов, применены гамма-коррекция и баланс белого White Patch. Проведено сравнение усредняющего фильтра и градиентного повышения резкости в RGB и Lab.

Для подавления периодической цветной помехи реализованы покомпонентная и совместная векторная модели с уточнением дробных частот. Эксперимент показал рост PSNR с 23.76 до 31.20 дБ и SSIM с 0.4764 до 0.8078. Оба метода продемонстрировали близкое качество восстановления и улучшение сохранения цветовых границ. Выбор способа обработки зависит от характера шума и взаимосвязи цветовых каналов.

Все программы сохраняют результаты в папке `Screenshots_lab5`. Для запуска используются библиотеки из файла [`requirements.txt`](requirements.txt).
