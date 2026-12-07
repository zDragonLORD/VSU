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
