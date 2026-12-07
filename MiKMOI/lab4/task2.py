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
image_path = 'task2.jpg'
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
