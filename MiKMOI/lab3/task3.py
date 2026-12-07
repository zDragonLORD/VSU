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
