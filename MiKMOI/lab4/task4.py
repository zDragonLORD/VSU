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
image_path = 'task4.jpg'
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
