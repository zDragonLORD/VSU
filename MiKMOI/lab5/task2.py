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
