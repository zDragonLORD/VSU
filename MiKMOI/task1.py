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
