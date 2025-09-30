from configs.config import *
#from utils import plot_metrics
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2
import numpy as np

def evaluate(model, x_test, y_test):
    """
    Оценивает качество модели путём сравнения реальных и предсказанных изображений.
    Выводит метрику PSNR и SSIM, демонстрирует визуально улучшение изображения.
    """

    #прогон модели на одном случайном примере и сравнение изображений
    sample_idx = np.random.randint(len(X_val))  #случайный индекс изображения
    lr_sample = X_val[sample_idx]
    hr_true = Y_val[sample_idx]

    #предсказание моделью
    predicted_hr = model.predict(np.expand_dims(lr_sample, axis=0))[0]

    #ренормализация значений (так как модель выводит числа в диапазоне [-1, 1])
    predicted_hr = ((predicted_hr + 1) / 2.0) * 255.0
    predicted_hr = predicted_hr.astype(np.uint8)

    #расчёт метрик PSNR и SSIM
    psnr = peak_signal_noise_ratio(hr_true, predicted_hr / 255.0, data_range=1.0)
    ssim = structural_similarity(hr_true, predicted_hr / 255.0, channel_axis=-1, data_range=1.0)

    print(f"PSNR: {psnr:.2f}, SSIM: {ssim:.4f}")

    #вывод реузльтата
    plt.figure(figsize=(12, 6))

    #низкое разрешение
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(lr_sample * 255, cv2.COLOR_BGR2RGB).astype(np.uint8))
    plt.title("Изображение низкого разрешения")
    plt.axis("off")

    #улучшенное высоким разрешением
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(predicted_hr, cv2.COLOR_BGR2RGB))
    plt.title("Улучшенное изображение")
    plt.axis("off")

    #истинное изображение высокого разрешения
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(hr_true * 255, cv2.COLOR_BGR2RGB).astype(np.uint8))
    plt.title("Истинное изображение высокого разрешения")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    #постобработка: коррекция яркости и контрастности
    #alpha = 0.8  # Контрастность (уменьшена)
    #beta = -30    # Яркость (немного уменьшена)
    #corrected_image = cv2.convertScaleAbs(predicted_hr, alpha=alpha, beta=beta)

    #вывод реузльтата после постобработки
    #plt.figure(figsize=(12, 6))

    #низкое разрешение
    #plt.subplot(1, 3, 1)
    #plt.imshow(cv2.cvtColor(lr_sample * 255, cv2.COLOR_BGR2RGB).astype(np.uint8))
    #plt.title("Изображение низкого разрешения")
    #plt.axis("off")

    #улучшенное высоким разрешением и постобработкой
    #plt.subplot(1, 3, 2)
    #plt.imshow(cv2.cvtColor(corrected_image, cv2.COLOR_BGR2RGB))
    #plt.title("Улучшенное изображение (с постобработкой)")
    #plt.axis("off")

    #истинное изображение высокого разрешения
    #plt.subplot(1, 3, 3)
    #plt.imshow(cv2.cvtColor(hr_true * 255, cv2.COLOR_BGR2RGB).astype(np.uint8))
    #plt.title("Истинное изображение высокого разрешения")
    #plt.axis("off")

    #plt.tight_layout()
    #plt.show()
    pass