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
image_path = 'task2.jpg'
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
