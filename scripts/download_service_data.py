import os
import time

from pathlib import Path
from getpass import getpass

import boto3

from botocore.config import Config
from tqdm import tqdm


# Определила корневую директорию проекта
BASE_DIR = Path(__file__).resolve().parents[1]

# Определила директорию для исходных рекомендаций
RECOMMENDATIONS_DIR = BASE_DIR / "recommendations"

# Определила параметры объектного хранилища
S3_ENDPOINT = "https://storage.yandexcloud.net"
S3_REGION = "ru-central1"
S3_PREFIX = "recsys/recommendations/"

# Определила необходимые для микросервиса файлы
REQUIRED_FILES = [
    "top_popular.parquet",
    "recommendations.parquet",
    "similar.parquet"
]


def create_s3_client():
    """Создание подключения к объектному хранилищу"""

    # Получила параметры доступа из переменных окружения
    bucket = os.environ.get(
        "S3_BUCKET",
        ""
    ).strip()

    access_key = os.environ.get(
        "AWS_ACCESS_KEY_ID",
        ""
    ).strip()

    secret_key = os.environ.get(
        "AWS_SECRET_ACCESS_KEY",
        ""
    ).strip()

    # Запросила недостающие параметры доступа
    if not bucket:
        bucket = input(
            "Название S3-бакета: "
        ).strip()

    if not access_key:
        access_key = getpass(
            "S3 Access Key: "
        ).strip()

    if not secret_key:
        secret_key = getpass(
            "S3 Secret Key: "
        ).strip()

    # Проверила наличие обязательных параметров
    if not all([
        bucket,
        access_key,
        secret_key
    ]):
        raise ValueError(
            "Не указаны параметры доступа к S3"
        )

    # Создала клиент объектного хранилища
    client = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        region_name=S3_REGION,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            signature_version="s3v4",
            retries={
                "max_attempts": 5,
                "mode": "standard"
            }
        )
    )

    return client, bucket


def download_file(client, bucket, filename):
    """Загрузка и проверка отдельного файла рекомендаций"""

    # Определила пути к объекту S3 и локальному файлу
    object_key = S3_PREFIX + filename

    local_path = (
        RECOMMENDATIONS_DIR / filename
    )

    temp_path = local_path.with_suffix(
        ".parquet.tmp"
    )

    # Получила размер исходного объекта
    object_info = client.head_object(
        Bucket=bucket,
        Key=object_key
    )

    expected_size = object_info["ContentLength"]

    # Проверила наличие ранее загруженного файла
    if (
        local_path.exists()
        and local_path.stat().st_size == expected_size
    ):
        print(
            f"{filename}: файл уже существует, "
            "размер совпадает"
        )

        return expected_size

    # Зафиксировала время начала загрузки
    start_time = time.perf_counter()

    # Загрузила файл с отображением прогресса
    with tqdm(
        total=expected_size,
        unit="B",
        unit_scale=True,
        desc=filename
    ) as progress:

        client.download_file(
            bucket,
            object_key,
            str(temp_path),
            Callback=progress.update
        )

    # Проверила соответствие размера загруженного файла
    if temp_path.stat().st_size != expected_size:

        raise ValueError(
            f"Размер файла {filename} не совпадает"
        )

    # Сохранила проверенный файл под итоговым именем
    temp_path.replace(local_path)

    print(
        f"{filename}: успешно загружен, "
        f"{expected_size / 1024**2:.2f} МБ"
    )

    print(
        f"Время загрузки: "
        f"{time.perf_counter() - start_time:.2f} сек"
    )

    return expected_size


def main():

    start_time = time.perf_counter()

    # Создала директорию для рекомендаций
    RECOMMENDATIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== DOWNLOAD SERVICE DATA =====")

    # Проверила наличие необходимых локальных файлов
    local_files_ready = all(
        (
            RECOMMENDATIONS_DIR / filename
        ).is_file()
        and (
            RECOMMENDATIONS_DIR / filename
        ).stat().st_size > 0
        for filename in REQUIRED_FILES
    )

    if local_files_ready:

        print(
            "\nВсе необходимые файлы уже находятся "
            "в локальной директории"
        )

        for filename in REQUIRED_FILES:

            path = RECOMMENDATIONS_DIR / filename

            print(
                f"{filename}: "
                f"{path.stat().st_size / 1024**2:.2f} МБ"
            )

        print(
            "\nПовторная загрузка из S3 не требуется"
        )

        return

    # Подключилась к объектному хранилищу
    client, bucket = create_s3_client()

    total_size = 0

    try:

        # Загрузила необходимые рекомендации
        for filename in REQUIRED_FILES:

            total_size += download_file(
                client,
                bucket,
                filename
            )

    finally:
        client.close()

    print("\n===== DOWNLOAD COMPLETED =====")

    print(f"Файлов подготовлено: {len(REQUIRED_FILES)}")

    print(
        f"Общий размер: "
        f"{total_size / 1024**2:.2f} МБ"
    )

    print(
        f"Время выполнения: "
        f"{time.perf_counter() - start_time:.2f} сек"
    )

    print("\nДанные готовы к подготовке хранилища")


if __name__ == "__main__":
    main()
