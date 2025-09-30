from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from keras.preprocessing.image import load_img, img_to_array
import glob

#автоматическая загрузка данных
def load_dataset():
    """
    Функция загружает и обрабатывает набор данных DIV2K для задачи увеличения изображений.
    Данные предварительно сохраняются в память и разделяются на тренировочные и тестовые подмножества.
    :return: кортеж (X_train, Y_train, X_val, Y_val) содержащий наборы изображений с низким и высоким качеством.
    """
    hr_images = sorted(glob.glob(DATA_DIR + "HR_train/*.png"))
    lr_images = sorted(glob.glob(DATA_DIR + "LR_train/*x8.png"))

    #прочитаем изображения и приведём их к нужным размерам
    X_train = []
    Y_train = []

    for hr_path, lr_path in zip(hr_images, lr_images):
        hr_img = load_img(hr_path, target_size=HR_SIZE)
        lr_img = load_img(lr_path, target_size=LR_SIZE)

        #конвертируем в массивы и нормализацию
        hr_array = img_to_array(hr_img) / 255.0
        lr_array = img_to_array(lr_img) / 255.0

        X_train.append(lr_array)
        Y_train.append(hr_array)

    #преобразуем в Numpy-массивы
    X_train = np.array(X_train)
    Y_train = np.array(Y_train)

    #разделение на тренировочную и валидирующую выборки
    X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

    return X_train, Y_train, X_val, Y_val

#загрузка и предварительная обработка данных
X_train, Y_train, X_val, Y_val = load_dataset()