import matplotlib.pyplot as plt

def plot_metrics(history):
    """
    Строит графики точности и потерь для мониторинга эффективности обучения.
    :param history: объект history, возвращённый функцией fit().
    """
    
    #график соответствий потерь и точности

    #извлечение нужных метрик из истории обучения
    acc = history['accuracy']
    val_acc = history['val_accuracy']
    loss = history['loss']
    val_loss = history['val_loss']

    #номера эпох
    epochs = range(1, len(loss) + 1)

    #настройка графика
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    #Первый график: точность
    axs[1].plot(epochs, acc, 'r-', label='Обучающая выборка')
    axs[1].plot(epochs, val_acc, 'b-', label='Проверочная выборка')
    axs[1].set_title('Зависимость точности от эпохи')
    axs[1].set_xlabel('Эпоха')
    axs[1].set_ylabel('Точность')
    axs[1].legend(loc='lower right')

    #Второй график: потери
    axs[0].plot(epochs, loss, 'r-', label='Обучающая выборка')
    axs[0].plot(epochs, val_loss, 'b-', label='Проверочная выборка')
    axs[0].set_title('Зависимость потерь от эпохи')
    axs[0].set_xlabel('Эпоха')
    axs[0].set_ylabel('Потери')
    axs[0].legend(loc='upper right')

    plt.tight_layout()              #улучшаем расположение элементов на графике
    plt.show()                      #демонстрация обеих графиков одновременно
    pass