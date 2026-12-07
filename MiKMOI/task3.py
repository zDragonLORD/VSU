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
