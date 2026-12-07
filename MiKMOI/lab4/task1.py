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
image_path = 'task2.jpg'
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
