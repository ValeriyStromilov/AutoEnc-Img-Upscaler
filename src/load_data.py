from configs.config import *
import os
import shutil
import requests
from tqdm import tqdm  #прогресс-бар для лучшего отслеживания загрузки

#URL со всеми необходимыми архивами с парами изображений
DIV2K_URL_BASE = "http://data.vision.ee.ethz.ch/cvl/DIV2K/"

#список всех архивов
datasets = [
    {"url": f"{DIV2K_URL_BASE}DIV2K_train_LR_x8.zip", "folder_name": "LR_train"},
    {"url": f"{DIV2K_URL_BASE}DIV2K_valid_LR_x8.zip", "folder_name": "LR_valid"},
    {"url": f"{DIV2K_URL_BASE}DIV2K_valid_HR.zip", "folder_name": "HR_valid"},
    {"url": f"{DIV2K_URL_BASE}DIV2K_train_HR.zip", "folder_name": "HR_train"}
]

#создание каталога для хранения данных, если его нет
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

#загрузка и распаковка архивов с изображениями
def download_and_extract(url, folder_name):
    """
    Скачивает и извлекает архив с набором данных DIV2K.
    :param url: URL архива с изображением.
    :param folder_name: Название директории, куда будут извлечены изображения.
    """

    #получение названия архива
    archive_filename = url.split("/")[-1]
    local_archive_path = os.path.join(DATA_DIR, archive_filename)

    #скачивание архива
    response = requests.get(url, stream=True)
    total_length = int(response.headers.get("Content-Length", 0))
    with open(local_archive_path, "wb") as file, \
         tqdm(desc=f"Downloading {archive_filename}", total=total_length, unit="B", unit_scale=True) as progress_bar:
        for chunk in response.iter_content(chunk_size=1024*1024):
            if chunk:
                file.write(chunk)
                progress_bar.update(len(chunk))
    
    #извлечение архива
    shutil.unpack_archive(local_archive_path, DATA_DIR)

    #для удобства переименоваем папки и удаляем архивы для освобождения памяти
    folder_extract = os.path.join(DATA_DIR, folder_name)
    folder_rename = os.path.join(DATA_DIR, folder_name)
    os.rename(os.path.join(DATA_DIR, archive_filename[:-4]), folder_rename)
    os.remove(local_archive_path)

#проходим по всем датасетам и выполняем их загрузку и извлечение
for ds in datasets:
    download_and_extract(ds["url"], ds["folder_name"])