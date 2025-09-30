from configs.config import *
from keras.layers import Conv2D, LeakyReLU, UpSampling2D, Add, BatchNormalization, Input, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

#сборка модели глубокого автокодировщика
def create_model():
    inputs = layers.Input(shape=(*LR_SIZE, 3))

    #начальные свёртки
    x = layers.Conv2D(64, (3, 3), padding="same")(inputs)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.05)(x)

    #несколько блоков остаточных связей
    for _ in range(4):
        y = layers.Conv2D(64, (3, 3), padding="same")(x)
        y = layers.BatchNormalization()(y)
        y = layers.LeakyReLU(alpha=0.2)(y)
        y = Dropout(0.05)(y)
        y = layers.Conv2D(64, (3, 3), padding="same")(y)
        y = layers.Add()([x, y])
        x = y

    #подъем разрешения
    x = layers.UpSampling2D(size=(SCALE_FACTOR, SCALE_FACTOR))(x)
    x = Dropout(0.05)(x)
    outputs = layers.Conv2D(3, (3, 3), padding="same", activation="tanh")(x)

    model = models.Model(inputs, outputs)
    return model

#добавление коллбэков
def create_callbacks():
    early_stopping = EarlyStopping(patience=15, monitor='val_loss', mode='min', verbose=1, restore_best_weights=True)   #ранняя остановка модели
    reduce_lr = ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)                                                  #уменьшение скорости обучения
    checkpoint = ModelCheckpoint("best_model.keras", save_best_only=True)                                               #сохранение лучшей модели
    return [early_stopping, reduce_lr, checkpoint]                                                                      #список коллбэков