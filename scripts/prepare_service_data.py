import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap
from tqdm import tqdm


# Определила корневую директорию проекта
BASE_DIR = Path(__file__).resolve().parents[1]

# Определила пути к исходным и подготовленным данным
RECOMMENDATIONS_DIR = BASE_DIR / "recommendations"
SERVICE_DATA_DIR = BASE_DIR / "service_data"

# Зафиксировала параметры рекомендательной системы
PERSONAL_K = 100
SIMILAR_K = 20
BATCH_SIZE = 500_000


def prepare_matrix(
    source_path,
    entity_column,
    track_column,
    top_k,
    ids_filename,
    tracks_filename
):
    """Преобразование рекомендаций в индексированную матрицу"""

    # Открыла исходный файл без полной загрузки в память
    parquet_file = pq.ParquetFile(source_path)
    total_rows = parquet_file.metadata.num_rows

    # Проверила полноту групп рекомендаций
    if total_rows == 0 or total_rows % top_k != 0:
        raise ValueError(
            f"Некорректное количество строк: {source_path.name}"
        )

    n_entities = total_rows // top_k

    # Подготовила временные файлы для безопасной записи
    ids_temp_path = SERVICE_DATA_DIR / (
        ids_filename + ".tmp"
    )

    tracks_temp_path = SERVICE_DATA_DIR / (
        tracks_filename + ".tmp"
    )

    # Создала индекс идентификаторов
    entity_ids = open_memmap(
        ids_temp_path,
        mode="w+",
        dtype=np.int32,
        shape=(n_entities,)
    )

    # Создала матрицу рекомендованных треков
    tracks_matrix = open_memmap(
        tracks_temp_path,
        mode="w+",
        dtype=np.int32,
        shape=(n_entities, top_k)
    )

    offset = 0
    previous_id = -1

    expected_ranks = np.arange(
        1, top_k + 1
    )

    # Подготовила буферы для неполных групп
    pending_ids = np.empty(0, dtype=np.int32)
    pending_tracks = np.empty(0, dtype=np.int32)
    pending_ranks = np.empty(0, dtype=np.int16)

    # Обработала рекомендации последовательными блоками
    with tqdm(
        total=total_rows,
        desc=source_path.name,
        unit="rows"
    ) as progress:

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[
                entity_column,
                track_column,
                "rank"
            ]
        ):

            # Проверила отсутствие пропущенных значений
            if any(
                column.null_count
                for column in batch.columns
            ):
                raise ValueError(
                    "Обнаружены пропущенные значения"
                )

            # Объединила текущий блок с остатком предыдущего
            ids = np.concatenate([
                pending_ids,
                batch.column(0).to_numpy()
            ])

            tracks = np.concatenate([
                pending_tracks,
                batch.column(1).to_numpy()
            ])

            ranks = np.concatenate([
                pending_ranks,
                batch.column(2).to_numpy()
            ])

            complete_rows = (
                len(ids) // top_k * top_k
            )

            # Сохранила остаток для следующего блока
            pending_ids = ids[complete_rows:]
            pending_tracks = tracks[complete_rows:]
            pending_ranks = ranks[complete_rows:]

            if complete_rows == 0:
                progress.update(batch.num_rows)
                continue

            # Восстановила группы рекомендаций
            ids_block = ids[:complete_rows].reshape(
                -1, top_k
            )

            tracks_block = tracks[:complete_rows].reshape(
                -1, top_k
            )

            ranks_block = ranks[:complete_rows].reshape(
                -1, top_k
            )

            block_ids = ids_block[:, 0]
            block_size = len(block_ids)

            # Проверила принадлежность рекомендаций одному объекту
            if not np.all(
                ids_block == block_ids[:, None]
            ):
                raise ValueError(
                    "Нарушена целостность групп рекомендаций"
                )

            # Проверила последовательность рангов
            if not np.all(
                ranks_block == expected_ranks
            ):
                raise ValueError(
                    "Обнаружена некорректная последовательность рангов"
                )

            # Проверила сортировку идентификаторов
            if (
                block_ids[0] <= previous_id
                or np.any(
                    block_ids[1:] <= block_ids[:-1]
                )
            ):
                raise ValueError(
                    "Идентификаторы не отсортированы"
                )

            # Проверила корректность идентификаторов треков
            if np.any(tracks_block < 0):
                raise ValueError(
                    "Обнаружены отрицательные идентификаторы"
                )

            # Проверила уникальность рекомендаций внутри групп
            sorted_tracks = np.sort(
                tracks_block,
                axis=1
            )

            if np.any(
                sorted_tracks[:, 1:]
                == sorted_tracks[:, :-1]
            ):
                raise ValueError(
                    "Обнаружены дубликаты рекомендаций"
                )

            # Исключила возможность рекомендации трека самому себе
            if entity_column == "track_id":
                if np.any(
                    tracks_block == block_ids[:, None]
                ):
                    raise ValueError(
                        "Обнаружена рекомендация исходного трека"
                    )

            # Записала подготовленный блок в файлы
            end = offset + block_size

            entity_ids[offset:end] = block_ids
            tracks_matrix[offset:end] = tracks_block

            offset = end
            previous_id = int(block_ids[-1])

            progress.update(batch.num_rows)

    # Проверила полноту сформированного хранилища
    if offset != n_entities or len(pending_ids) != 0:
        raise ValueError(
            "Неполное преобразование рекомендаций"
        )

    # Сохранила изменения на диск
    entity_ids.flush()
    tracks_matrix.flush()

    del entity_ids
    del tracks_matrix

    # Переименовала проверенные временные файлы
    ids_temp_path.replace(
        SERVICE_DATA_DIR / ids_filename
    )

    tracks_temp_path.replace(
        SERVICE_DATA_DIR / tracks_filename
    )

    print(f"\nОбработано объектов: {n_entities:,}")
    print(f"Рекомендаций: {total_rows:,}")
    print(f"Размерность матрицы: ({n_entities}, {top_k})")

    return {
        "entities": n_entities,
        "recommendations": total_rows,
        "top_k": top_k
    }


def prepare_popular():
    """Подготовка популярных музыкальных композиций"""

    # Загрузила рекомендации популярных треков
    popular = pq.read_table(
        RECOMMENDATIONS_DIR / "top_popular.parquet",
        columns=["track_id", "rank"]
    ).to_pandas()

    # Отсортировала композиции по рангу
    popular = popular.sort_values("rank")

    tracks = popular["track_id"].to_numpy(
        dtype=np.int32
    )

    # Проверила корректность популярных рекомендаций
    if (
        len(tracks) != PERSONAL_K
        or len(np.unique(tracks)) != len(tracks)
        or np.any(tracks < 0)
        or not np.array_equal(
            popular["rank"].to_numpy(),
            np.arange(1, PERSONAL_K + 1)
        )
    ):
        raise ValueError(
            "Некорректные популярные рекомендации"
        )

    # Сохранила популярные треки
    np.save(
        SERVICE_DATA_DIR / "popular_tracks.npy",
        tracks
    )

    print(f"Популярных треков: {len(tracks)}")

    return len(tracks)


def main():

    start_time = time.perf_counter()

    # Создала директорию хранилища микросервиса
    SERVICE_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Удалила прежний маркер готовности хранилища
    metadata_path = SERVICE_DATA_DIR / "metadata.json"
    metadata_path.unlink(missing_ok=True)

    print("===== PREPARATION OF SERVICE DATA =====")

    # Подготовила персональные рекомендации
    print("\nПодготовка персональных рекомендаций")

    personal_metadata = prepare_matrix(
        source_path=(
            RECOMMENDATIONS_DIR
            / "recommendations.parquet"
        ),
        entity_column="user_id",
        track_column="track_id",
        top_k=PERSONAL_K,
        ids_filename="user_ids.npy",
        tracks_filename="personal_tracks.npy"
    )

    # Подготовила рекомендации похожих треков
    print("\nПодготовка похожих треков")

    similar_metadata = prepare_matrix(
        source_path=(
            RECOMMENDATIONS_DIR
            / "similar.parquet"
        ),
        entity_column="track_id",
        track_column="similar_track_id",
        top_k=SIMILAR_K,
        ids_filename="similar_track_ids.npy",
        tracks_filename="similar_tracks.npy"
    )

    # Подготовила популярные рекомендации
    print("\nПодготовка популярных треков")

    popular_count = prepare_popular()

    # Сохранила метаданные подготовленного хранилища
    metadata = {
        "personal": personal_metadata,
        "similar": similar_metadata,
        "popular_count": popular_count,
        "dtype": "int32"
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    # Оценила размер сформированного хранилища
    storage_size = sum(
        path.stat().st_size
        for path in SERVICE_DATA_DIR.glob("*.npy")
    )

    print("\n===== PREPARATION COMPLETED =====")

    print(
        f"Размер хранилища: "
        f"{storage_size / 1024**2:.2f} МБ"
    )

    print(
        f"Время подготовки: "
        f"{time.perf_counter() - start_time:.2f} сек"
    )

    print("\nХранилище успешно подготовлено")


if __name__ == "__main__":
    main()