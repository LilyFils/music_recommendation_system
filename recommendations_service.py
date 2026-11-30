import json
import logging
import os
import sqlite3
import time

from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from collections import defaultdict

import numpy as np

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field


# Определила корневую директорию проекта
BASE_DIR = Path(__file__).resolve().parent

# Определила пути к данным микросервиса
SERVICE_DATA_DIR = BASE_DIR / "service_data"

EVENTS_DB_PATH = Path(
    os.environ.get(
        "EVENTS_DB_PATH",
        str(SERVICE_DATA_DIR / "events.sqlite3")
    )
)

# Зафиксировала параметры рекомендательной системы
DEFAULT_K = 10
MAX_K = 100
HISTORY_LIMIT = 10
SIMILAR_K = 20
ONLINE_SHARE = 0.5
MAX_ID = 2**31 - 1

# Настроила логирование работы микросервиса
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("recommendations_service")


class RecommendationStore:
    """Хранилище предварительно рассчитанных рекомендаций"""

    def __init__(self, data_dir: Path):

        self.data_dir = data_dir

        # Проверила наличие подготовленного хранилища
        metadata_path = data_dir / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                "Хранилище не подготовлено. "
                "Запустите scripts/prepare_service_data.py"
            )

        # Загрузила метаданные хранилища
        self.metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        # Открыла индекс пользователей
        self.user_ids = np.load(
            data_dir / "user_ids.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        # Открыла матрицу персональных рекомендаций
        self.personal_tracks = np.load(
            data_dir / "personal_tracks.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        # Открыла индекс исходных музыкальных треков
        self.similar_track_ids = np.load(
            data_dir / "similar_track_ids.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        # Открыла матрицу похожих треков
        self.similar_tracks = np.load(
            data_dir / "similar_tracks.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        # Загрузила популярные музыкальные композиции
        self.popular_tracks = np.load(
            data_dir / "popular_tracks.npy",
            allow_pickle=False
        )

        # Проверила целостность хранилища
        self.validate_storage()

        logger.info(
            "Хранилище загружено: пользователей=%s, "
            "исходных треков=%s, популярных треков=%s",
            len(self.user_ids),
            len(self.similar_track_ids),
            len(self.popular_tracks)
        )

    def validate_storage(self):
        """Проверка корректности подготовленных массивов"""

        # Проверила размерности матриц рекомендаций
        personal_shape = (
            self.metadata["personal"]["entities"],
            self.metadata["personal"]["top_k"]
        )

        similar_shape = (
            self.metadata["similar"]["entities"],
            self.metadata["similar"]["top_k"]
        )

        if self.personal_tracks.shape != personal_shape:
            raise ValueError(
                "Некорректная матрица персональных рекомендаций"
            )

        if self.similar_tracks.shape != similar_shape:
            raise ValueError(
                "Некорректная матрица похожих треков"
            )

        # Проверила соответствие индексов матрицам
        if len(self.user_ids) != len(self.personal_tracks):
            raise ValueError(
                "Некорректный индекс пользователей"
            )

        if len(self.similar_track_ids) != len(self.similar_tracks):
            raise ValueError(
                "Некорректный индекс музыкальных треков"
            )

        # Проверила сортировку идентификаторов
        for ids in [self.user_ids, self.similar_track_ids]:

            if ids.ndim != 1 or len(ids) == 0:
                raise ValueError("Некорректный индекс")

            if np.any(ids[1:] <= ids[:-1]):
                raise ValueError(
                    "Идентификаторы должны быть отсортированы"
                )

        # Проверила типы данных подготовленного хранилища
        for array in [
            self.user_ids,
            self.personal_tracks,
            self.similar_track_ids,
            self.similar_tracks,
            self.popular_tracks
        ]:

            if array.dtype != np.int32:
                raise ValueError(
                    "Некорректный тип данных хранилища"
                )

        # Проверила количество популярных рекомендаций
        if len(self.popular_tracks) != self.metadata["popular_count"]:
            raise ValueError(
                "Некорректное количество популярных треков"
            )

    @staticmethod
    def find_position(ids, entity_id: int):
        """Поиск позиции объекта в отсортированном индексе"""

        # Выполнила бинарный поиск идентификатора
        position = int(
            np.searchsorted(ids, entity_id)
        )

        # Проверила наличие объекта в хранилище
        if position >= len(ids):
            return None

        if int(ids[position]) != entity_id:
            return None

        return position

    def get_personal(self, user_id: int, k: int = MAX_K):
        """Получение персональных рекомендаций пользователя"""

        position = self.find_position(
            self.user_ids,
            user_id
        )

        # Вернула пустой список для пользователя холодного старта
        if position is None:
            return []

        return self.personal_tracks[
            position, :k
        ].tolist()

    def get_similar(self, track_id: int, k: int = SIMILAR_K):
        """Получение рекомендаций похожих треков"""

        position = self.find_position(
            self.similar_track_ids,
            track_id
        )

        # Вернула пустой список для неизвестного трека
        if position is None:
            return []

        return self.similar_tracks[
            position, :k
        ].tolist()

    def get_popular(self, k: int = MAX_K):
        """Получение наиболее популярных композиций"""

        return self.popular_tracks[:k].tolist()


class EventStore:
    """Хранилище онлайн-взаимодействий пользователей"""

    def __init__(self, db_path: Path):

        self.db_path = db_path

        # Создала директорию для хранения онлайн-событий
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Инициализировала базу данных
        self.initialize_database()

    @contextmanager
    def connect(self):
        """Создание подключения к базе онлайн-событий"""

        # Создала отдельное подключение для каждой операции
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=10.0
        )

        try:
            yield connection

        finally:
            connection.close()

    def initialize_database(self):
        """Создание таблицы и индексов онлайн-событий"""

        with self.connect() as connection:

            # Включила режим журналирования WAL
            connection.execute(
                "PRAGMA journal_mode=WAL"
            )

            # Создала таблицу пользовательских взаимодействий
            connection.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)

            # Создала индекс для получения последних событий
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_user
                ON events (user_id, event_id DESC)
            """)

            # Создала индекс для получения прослушанных треков
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_user_track
                ON events (user_id, track_id)
            """)

            connection.commit()

        logger.info(
            "Хранилище онлайн-событий инициализировано"
        )

    def add_event(self, user_id: int, track_id: int):
        """Сохранение нового прослушивания пользователя"""

        # Зафиксировала время взаимодействия
        event_timestamp = time.time()

        # Сохранила новое взаимодействие в базе данных
        with self.connect() as connection:

            connection.execute(
                """
                INSERT INTO events (
                    user_id,
                    track_id,
                    timestamp
                )
                VALUES (?, ?, ?)
                """,
                (
                    user_id,
                    track_id,
                    event_timestamp
                )
            )

            connection.commit()

        logger.info(
            "Сохранено онлайн-событие: user_id=%s, track_id=%s",
            user_id,
            track_id
        )

        return event_timestamp

    def get_history(
        self,
        user_id: int,
        limit: int = HISTORY_LIMIT
    ):
        """Получение последних взаимодействий пользователя"""

        # Получила последние прослушивания пользователя
        with self.connect() as connection:

            rows = connection.execute(
                """
                SELECT track_id
                FROM events
                WHERE user_id = ?
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (user_id, limit)
            ).fetchall()

        return [
            int(row[0])
            for row in rows
        ]

    def get_seen_tracks(self, user_id: int):
        """Получение всех треков из онлайн-истории"""

        # Получила уникальные идентификаторы прослушанных треков
        with self.connect() as connection:

            rows = connection.execute(
                """
                SELECT DISTINCT track_id
                FROM events
                WHERE user_id = ?
                """,
                (user_id,)
            ).fetchall()

        return {
            int(row[0])
            for row in rows
        }

    def get_history_snapshot(self, user_id: int):
        """Получение согласованного снимка онлайн-истории"""

        # Получила историю и прослушанные треки в одной транзакции
        with self.connect() as connection:

            connection.execute("BEGIN")

            history_rows = connection.execute(
                """
                SELECT track_id
                FROM events
                WHERE user_id = ?
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (user_id, HISTORY_LIMIT)
            ).fetchall()

            seen_rows = connection.execute(
                """
                SELECT DISTINCT track_id
                FROM events
                WHERE user_id = ?
                """,
                (user_id,)
            ).fetchall()

            connection.commit()

        history = [
            int(row[0])
            for row in history_rows
        ]

        seen_tracks = {
            int(row[0])
            for row in seen_rows
        }

        return history, seen_tracks

    def clear_history(self, user_id: int):
        """Очистка истории пользователя для локального тестирования"""

        # Удалила события указанного пользователя
        with self.connect() as connection:

            cursor = connection.execute(
                """
                DELETE FROM events
                WHERE user_id = ?
                """,
                (user_id,)
            )

            deleted_count = cursor.rowcount

            connection.commit()

        return deleted_count


class RecommendationEngine:
    """Формирование и смешивание рекомендаций"""

    def __init__(
        self,
        recommendation_store: RecommendationStore,
        event_store: EventStore
    ):

        self.store = recommendation_store
        self.events = event_store

    def get_online_recommendations(
        self,
        history,
        seen_tracks
    ):
        """Формирование онлайн-рекомендаций Item-to-Item"""

        candidate_scores = defaultdict(float)

        # Обработала историю от новых событий к старым
        for history_rank, track_id in enumerate(
            history,
            start=1
        ):

            # Получила похожие композиции
            similar_tracks = self.store.get_similar(
                track_id,
                SIMILAR_K
            )

            # Назначила больший вес недавним событиям
            history_weight = 1.0 / history_rank

            for similar_rank, candidate_id in enumerate(
                similar_tracks,
                start=1
            ):

                # Исключила прослушанные композиции
                if candidate_id in seen_tracks:
                    continue

                # Учла позицию похожего трека
                similarity_weight = 1.0 / similar_rank

                # Накопила оценки для повторяющихся кандидатов
                candidate_scores[candidate_id] += (
                    history_weight
                    * similarity_weight
                )

        # Отсортировала кандидатов по накопленным оценкам
        ranked_candidates = sorted(
            candidate_scores,
            key=lambda track_id: (
                -candidate_scores[track_id],
                track_id
            )
        )

        return ranked_candidates

    @staticmethod
    def filter_candidates(candidates, excluded_tracks):
        """Удаление дубликатов и исключенных композиций"""

        result = []
        used_tracks = set(excluded_tracks)

        # Сохранила исходный порядок уникальных кандидатов
        for track_id in candidates:

            track_id = int(track_id)

            if track_id not in used_tracks:

                result.append(track_id)
                used_tracks.add(track_id)

        return result

    def recommend(self, user_id: int, k: int = DEFAULT_K):
        """Формирование итоговых рекомендаций пользователя"""

        start_time = time.perf_counter()

        # Получила персональные офлайн-рекомендации
        personal = self.store.get_personal(
            user_id,
            MAX_K
        )

        has_personal = bool(personal)

        # Получила согласованный снимок онлайн-истории
        history, seen_tracks = self.events.get_history_snapshot(
            user_id
        )

        # Получила популярные композиции
        popular = self.store.get_popular(MAX_K)

        # Сформировала онлайн-рекомендации по истории
        online = self.get_online_recommendations(
            history,
            seen_tracks
        )

        # Исключила прослушанные треки из источников
        personal = self.filter_candidates(
            personal,
            seen_tracks
        )

        popular = self.filter_candidates(
            popular,
            seen_tracks
        )

        # Подготовила основной источник офлайн-рекомендаций
        if personal:

            offline = personal
            offline_source = "personal"

        else:

            offline = popular
            offline_source = "popular"

        # Подготовила итоговые рекомендации
        result = []
        sources = []
        used_tracks = set(seen_tracks)

        def append_candidates(candidates, source, limit):

            added = 0

            # Добавила уникальные рекомендации из источника
            for track_id in candidates:

                if len(result) >= k or added >= limit:
                    break

                if track_id in used_tracks:
                    continue

                result.append(int(track_id))
                sources.append(source)
                used_tracks.add(track_id)

                added += 1

            return added

        if online:

            # Определила целевое количество онлайн-рекомендаций
            online_target = max(
                1,
                int(k * ONLINE_SHARE)
            )

            online_target = min(
                online_target,
                k
            )

            offline_target = k - online_target

            online_position = 0
            offline_position = 0

            online_added = 0
            offline_added = 0

            # Чередовала онлайн- и офлайн-рекомендации
            while (
                len(result) < k
                and (
                    online_added < online_target
                    or offline_added < offline_target
                )
            ):

                previous_length = len(result)

                # Добавила онлайн-рекомендацию
                while (
                    online_added < online_target
                    and online_position < len(online)
                ):

                    track_id = online[online_position]
                    online_position += 1

                    added = append_candidates(
                        [track_id],
                        "online",
                        1
                    )

                    if added:
                        online_added += 1
                        break

                # Добавила офлайн-рекомендацию
                while (
                    len(result) < k
                    and offline_added < offline_target
                    and offline_position < len(offline)
                ):

                    track_id = offline[offline_position]
                    offline_position += 1

                    added = append_candidates(
                        [track_id],
                        offline_source,
                        1
                    )

                    if added:
                        offline_added += 1
                        break

                # Остановила чередование при отсутствии кандидатов
                if len(result) == previous_length:
                    break

            # Заполнила недостающие позиции офлайн-кандидатами
            append_candidates(
                offline,
                offline_source,
                k
            )

            # Использовала оставшиеся онлайн-кандидаты
            append_candidates(
                online,
                "online",
                k
            )

        else:

            # Использовала офлайн-рекомендации при отсутствии истории
            append_candidates(
                offline,
                offline_source,
                k
            )

        # Заполнила оставшиеся позиции популярными треками
        append_candidates(
            popular,
            "popular",
            k
        )

        # Подсчитала количество рекомендаций каждого типа
        source_counts = {
            "personal": sources.count("personal"),
            "online": sources.count("online"),
            "popular": sources.count("popular")
        }

        # Определила фактически использованную стратегию
        if source_counts["online"] > 0:

            if (
                source_counts["personal"] > 0
                or source_counts["popular"] > 0
            ):
                strategy = "hybrid"

            else:
                strategy = "online"

        elif source_counts["personal"] > 0:

            strategy = "personal"

        else:

            strategy = "popular"

        # Рассчитала продолжительность формирования рекомендаций
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Рекомендации: user_id=%s, strategy=%s, "
            "count=%s, sources=%s, latency_ms=%.3f",
            user_id,
            strategy,
            len(result),
            source_counts,
            latency_ms
        )

        return {
            "user_id": user_id,
            "recommendations": result,
            "sources": sources,
            "source_counts": source_counts,
            "strategy": strategy,
            "has_personal": has_personal,
            "history_size": len(history),
            "requested_k": k,
            "returned_k": len(result),
            "latency_ms": round(latency_ms, 4)
        }


class EventRequest(BaseModel):
    """Модель запроса на регистрацию прослушивания"""

    user_id: int = Field(
        ...,
        ge=0,
        le=MAX_ID
    )

    track_id: int = Field(
        ...,
        ge=0,
        le=MAX_ID
    )


class EventResponse(BaseModel):
    """Модель ответа после регистрации прослушивания"""

    status: str
    user_id: int
    track_id: int
    timestamp: float


class RecommendationResponse(BaseModel):
    """Модель ответа рекомендательного сервиса"""

    user_id: int
    recommendations: list[int]
    sources: list[str]
    source_counts: dict[str, int]
    strategy: str
    has_personal: bool
    history_size: int
    requested_k: int
    returned_k: int
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация ресурсов при запуске микросервиса"""

    start_time = time.perf_counter()

    # Инициализировала хранилище офлайн-рекомендаций
    app.state.recommendation_store = RecommendationStore(
        SERVICE_DATA_DIR
    )

    # Инициализировала хранилище онлайн-событий
    app.state.event_store = EventStore(
        EVENTS_DB_PATH
    )

    # Создала рекомендательный движок
    app.state.engine = RecommendationEngine(
        app.state.recommendation_store,
        app.state.event_store
    )

    logger.info(
        "Микросервис успешно инициализирован за %.4f сек",
        time.perf_counter() - start_time
    )

    yield

    # Освободила ссылки на ресурсы при остановке сервиса
    app.state.engine = None
    app.state.event_store = None
    app.state.recommendation_store = None

    logger.info(
        "Рекомендательный микросервис остановлен"
    )


# Создала приложение FastAPI
app = FastAPI(
    title="Music Recommendation Service",
    description=(
        "Двухуровневая рекомендательная система "
        "с поддержкой онлайн-истории пользователей"
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    """Информация о рекомендательном микросервисе"""

    return {
        "service": "Music Recommendation Service",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health")
def health(request: Request):
    """Проверка доступности ресурсов микросервиса"""

    store = request.app.state.recommendation_store

    try:

        # Проверила доступность базы онлайн-событий
        with request.app.state.event_store.connect() as connection:

            connection.execute(
                "SELECT 1 FROM events LIMIT 1"
            ).fetchone()

    except sqlite3.Error as error:

        logger.exception(
            "Ошибка проверки базы онлайн-событий"
        )

        raise HTTPException(
            status_code=503,
            detail="Хранилище онлайн-событий недоступно"
        ) from error

    return {
        "status": "ok",
        "personal_users": len(store.user_ids),
        "similar_items": len(store.similar_track_ids),
        "popular_items": len(store.popular_tracks),
        "event_storage": "ok"
    }


@app.get(
    "/recommendations",
    response_model=RecommendationResponse
)
def get_recommendations(
    request: Request,
    user_id: int = Query(
        ...,
        ge=0,
        le=MAX_ID
    ),
    k: int = Query(
        DEFAULT_K,
        ge=1,
        le=MAX_K
    )
):
    """Получение итоговых рекомендаций пользователя"""

    # Сформировала рекомендации с учетом онлайн-истории
    return request.app.state.engine.recommend(
        user_id=user_id,
        k=k
    )


@app.post(
    "/events",
    response_model=EventResponse,
    status_code=201
)
def add_event(
    event: EventRequest,
    request: Request
):
    """Регистрация нового прослушивания"""

    # Сохранила новое взаимодействие пользователя
    timestamp = request.app.state.event_store.add_event(
        user_id=event.user_id,
        track_id=event.track_id
    )

    return {
        "status": "created",
        "user_id": event.user_id,
        "track_id": event.track_id,
        "timestamp": timestamp
    }


@app.get("/history")
def get_history(
    request: Request,
    user_id: int = Query(
        ...,
        ge=0,
        le=MAX_ID
    ),
    limit: int = Query(
        HISTORY_LIMIT,
        ge=1,
        le=MAX_K
    )
):
    """Получение последних прослушиваний пользователя"""

    # Получила онлайн-историю указанного пользователя
    history = request.app.state.event_store.get_history(
        user_id,
        limit
    )

    return {
        "user_id": user_id,
        "history": history,
        "count": len(history)
    }


@app.get("/similar")
def get_similar_tracks(
    request: Request,
    track_id: int = Query(
        ...,
        ge=0,
        le=MAX_ID
    ),
    k: int = Query(
        SIMILAR_K,
        ge=1,
        le=SIMILAR_K
    )
):
    """Получение похожих музыкальных композиций"""

    # Получила похожие треки из подготовленного хранилища
    tracks = request.app.state.recommendation_store.get_similar(
        track_id,
        k
    )

    return {
        "track_id": track_id,
        "recommendations": tracks,
        "count": len(tracks)
    }


@app.get("/popular")
def get_popular_tracks(
    request: Request,
    k: int = Query(
        DEFAULT_K,
        ge=1,
        le=MAX_K
    )
):
    """Получение популярных музыкальных композиций"""

    # Получила рекомендации популярных треков
    tracks = request.app.state.recommendation_store.get_popular(
        k
    )

    return {
        "recommendations": tracks,
        "count": len(tracks)
    }


if __name__ == "__main__":

    import uvicorn

    # Запустила рекомендательный микросервис
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001
    )
