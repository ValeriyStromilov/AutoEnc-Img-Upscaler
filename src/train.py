from configs.config import *
from dataset import load_dataset
from model import create_model, create_callbacks
from keras.optimizers import Adamax
import tensorflow as tf
import argparse

if __name__ == "__main__":
    """
    Главная точка входа программы для обучения модели SRGAN.
    Выполняются следующие этапы:
     - Загрузка и подготовка набора данных.
     - Компоновка и компиляция модели.
     - Обучение модели с сохранением лучших чекпойнтов.
    """

    #парсинг аргументов командной строки
    parser = argparse.ArgumentParser(description="Script to train the image upscaling model.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Количество эпох обучения.")
    parser.add_argument("--use-gpu", action="store_true", help="Использование GPU для обучения.")
    args = parser.parse_args()

    #устанавливаем параметры обучения согласно заданным аргументам
    EPOCHS = args.epochs
    USE_GPU = args.use_gpu

    #проверка доступности GPU
    if USE_GPU and tf.test.is_gpu_available():
        print("GPU доступен. Запуск обучения...")
    elif USE_GPU:
        print("GPU не доступен. Переход на CPU.")
    else:
        print("Запуск обучения на CPU...")

    #загрузка данных
    X_train, Y_train, X_val, Y_val = load_dataset()

    #создание и компиляция модели
    model = create_model()
    model.compile(optimizer=Adamax(learning_rate=0.001), loss="mse", metrics=["accuracy"])

    #создание коллбэков
    callbacks = create_callbacks()

    #цикл обучения
    history = model.fit(
        X_train,
        Y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, Y_val),
        callbacks=callbacks,
    ).history
    pass