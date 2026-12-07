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
