import json
import logging
import os
import time

from pathlib import Path
from statistics import mean, median

import numpy as np
import requests


# Определила корневую директорию проекта
BASE_DIR = Path(__file__).resolve().parent

# Определила путь к подготовленному хранилищу
SERVICE_DATA_DIR = BASE_DIR / "service_data"

# Определила адрес рекомендательного микросервиса
BASE_URL = os.environ.get(
    "RECSYS_BASE_URL",
    "http://127.0.0.1:8001"
).rstrip("/")

# Зафиксировала параметры тестирования
TEST_K = 10
REQUEST_TIMEOUT = 30
BENCHMARK_REQUESTS = 100

# Настроила логирование результатов тестирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("test_service")


class ServiceTester:
    """Автоматизированное тестирование рекомендательного сервиса"""

    def __init__(self):

        # Создала сессию для выполнения HTTP-запросов
        self.session = requests.Session()

        # Загрузила индексы для выбора тестовых пользователей
        self.user_ids = np.load(
            SERVICE_DATA_DIR / "user_ids.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.similar_track_ids = np.load(
            SERVICE_DATA_DIR / "similar_track_ids.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.personal_tracks = np.load(
            SERVICE_DATA_DIR / "personal_tracks.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.popular_tracks = np.load(
            SERVICE_DATA_DIR / "popular_tracks.npy",
            allow_pickle=False
        )

        self.results = []
        self.request_times = []

    def request(
        self,
        method,
        endpoint,
        expected_status=200,
        **kwargs
    ):
        """Выполнение HTTP-запроса с проверкой статуса"""

        # Зафиксировала время начала запроса
        start = time.perf_counter()

        response = self.session.request(
            method=method,
            url=f"{BASE_URL}{endpoint}",
            timeout=REQUEST_TIMEOUT,
            **kwargs
        )

        # Рассчитала полное время HTTP-запроса
        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        self.request_times.append(elapsed_ms)

        # Проверила соответствие HTTP-статуса
        assert response.status_code == expected_status, (
            f"Ожидался статус {expected_status}, "
            f"получен {response.status_code}: "
            f"{response.text}"
        )

        logger.info(
            "%s %s | status=%s | latency=%.3f ms",
            method,
            endpoint,
            response.status_code,
            elapsed_ms
        )

        return response.json()

    @staticmethod
    def print_json(data):
        """Вывод ответа сервиса в читаемом формате"""

        print(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            ),
            flush=True
        )

    def get_recommendations(self, user_id, k=TEST_K):
        """Получение рекомендаций через HTTP"""

        return self.request(
            "GET",
            "/recommendations",
            params={
                "user_id": int(user_id),
                "k": k
            }
        )

    def get_history(self, user_id):
        """Получение онлайн-истории через HTTP"""

        return self.request(
            "GET",
            "/history",
            params={
                "user_id": int(user_id)
            }
        )

    def add_event(self, user_id, track_id):
        """Регистрация нового прослушивания через HTTP"""

        return self.request(
            "POST",
            "/events",
            expected_status=201,
            json={
                "user_id": int(user_id),
                "track_id": int(track_id)
            }
        )

    def find_cold_user(self):
        """Поиск пользователя без персональных рекомендаций"""

        # Выбрала идентификатор за пределами обучающей выборки
        user_id = int(self.user_ids[-1]) + 1

        # Проверила отсутствие онлайн-истории
        while user_id <= 2**31 - 1:

            history = self.get_history(user_id)

            if history["count"] == 0:
                return user_id

            user_id += 1

        raise RuntimeError(
            "Не удалось подобрать пользователя холодного старта"
        )

    def find_warm_user(self):
        """Поиск известного пользователя без онлайн-истории"""

        # Выбрала пользователя с сохраненными рекомендациями
        for position in range(min(len(self.user_ids), 1000)):

            user_id = int(self.user_ids[position])

            history = self.get_history(user_id)

            if history["count"] == 0:
                return user_id, position

        raise RuntimeError(
            "Не удалось подобрать пользователя без онлайн-истории"
        )

    @staticmethod
    def validate_recommendations(data, user_id, k):
        """Проверка структуры и целостности рекомендаций"""

        assert data["user_id"] == user_id

        assert data["requested_k"] == k
        assert data["returned_k"] == k

        recommendations = data["recommendations"]
        sources = data["sources"]
        source_counts = data["source_counts"]

        # Проверила полноту рекомендованного списка
        assert len(recommendations) == k

        # Проверила отсутствие дубликатов
        assert len(set(recommendations)) == k

        # Проверила корректность идентификаторов
        assert all(
            isinstance(track_id, int)
            and track_id >= 0
            for track_id in recommendations
        )

        # Проверила соответствие рекомендаций источникам
        assert len(sources) == k

        assert sum(source_counts.values()) == k

        assert set(sources).issubset({
            "personal",
            "online",
            "popular"
        })

        for source in source_counts:

            assert source_counts[source] == sources.count(source)

        assert data["latency_ms"] >= 0

    def test_health(self):
        """Проверка доступности микросервиса"""

        data = self.request(
            "GET",
            "/health"
        )

        assert data["status"] == "ok"

        assert data["personal_users"] == len(self.user_ids)

        assert data["similar_items"] == len(
            self.similar_track_ids
        )

        assert data["popular_items"] == len(
            self.popular_tracks
        )

        assert data["event_storage"] == "ok"

        self.print_json(data)

    def test_cold_start(self):
        """Сценарий 1 - пользователь без персональных рекомендаций"""

        user_id = self.find_cold_user()

        logger.info(
            "Тестовый пользователь холодного старта: %s",
            user_id
        )

        # Получила рекомендации нового пользователя
        data = self.get_recommendations(
            user_id,
            TEST_K
        )

        self.validate_recommendations(
            data,
            user_id,
            TEST_K
        )

        # Проверила использование популярных рекомендаций
        assert data["has_personal"] is False
        assert data["history_size"] == 0
        assert data["strategy"] == "popular"

        assert data["source_counts"] == {
            "personal": 0,
            "online": 0,
            "popular": TEST_K
        }

        # Сопоставила ответ API с исходными рекомендациями
        expected_tracks = self.popular_tracks[
            :TEST_K
        ].tolist()

        assert data["recommendations"] == expected_tracks

        self.print_json(data)

    def test_personal(self):
        """Сценарий 2 - персональные рекомендации без онлайн-истории"""

        user_id, position = self.find_warm_user()

        # Сохранила пользователя для проверки гибридного сценария
        self.warm_user_id = user_id
        self.warm_user_position = position

        logger.info(
            "Тестовый пользователь с историей обучения: %s",
            user_id
        )

        # Получила персональные рекомендации
        data = self.get_recommendations(
            user_id,
            TEST_K
        )

        self.validate_recommendations(
            data,
            user_id,
            TEST_K
        )

        # Проверила использование персональной стратегии
        assert data["has_personal"] is True
        assert data["history_size"] == 0
        assert data["strategy"] == "personal"

        assert data["source_counts"] == {
            "personal": TEST_K,
            "online": 0,
            "popular": 0
        }

        # Сопоставила ответ API с результатами CatBoost
        expected_tracks = self.personal_tracks[
            position, :TEST_K
        ].tolist()

        assert data["recommendations"] == expected_tracks

        self.personal_before_events = data[
            "recommendations"
        ]

        self.print_json(data)

    def test_hybrid(self):
        """Сценарий 3 - персональные рекомендации с онлайн-историей"""

        user_id = self.warm_user_id

        # Выбрала три трека с доступными похожими композициями
        history_tracks = [
            int(self.similar_track_ids[position])
            for position in [0, 100, 1000]
        ]

        # Зарегистрировала новые прослушивания
        for track_id in history_tracks:

            data = self.add_event(
                user_id,
                track_id
            )

            assert data["status"] == "created"
            assert data["user_id"] == user_id
            assert data["track_id"] == track_id

        # Проверила сохранение и порядок онлайн-истории
        history = self.get_history(user_id)

        assert history["count"] == len(history_tracks)

        assert history["history"] == history_tracks[::-1]

        print("\nЗарегистрированная онлайн-история:")

        self.print_json(history)

        # Получила рекомендации после новых прослушиваний
        data = self.get_recommendations(
            user_id,
            TEST_K
        )

        self.validate_recommendations(
            data,
            user_id,
            TEST_K
        )

        # Проверила фактическое смешивание рекомендаций
        assert data["has_personal"] is True
        assert data["history_size"] == len(history_tracks)
        assert data["strategy"] == "hybrid"

        assert data["source_counts"]["online"] == 5
        assert data["source_counts"]["personal"] == 5
        assert data["source_counts"]["popular"] == 0

        # Проверила изменение рекомендованного списка
        assert (
            data["recommendations"]
            != self.personal_before_events
        )

        # Проверила исключение прослушанных треков
        assert not (
            set(history_tracks)
            & set(data["recommendations"])
        )

        # Подготовила множество допустимых онлайн-кандидатов
        online_candidates = set()

        for track_id in history_tracks:

            similar = self.request(
                "GET",
                "/similar",
                params={
                    "track_id": track_id,
                    "k": 20
                }
            )

            online_candidates.update(
                similar["recommendations"]
            )

        # Подготовила множество персональных кандидатов
        personal_candidates = set(
            self.personal_tracks[
                self.warm_user_position
            ].tolist()
        )

        # Проверила фактическое происхождение рекомендаций
        for track_id, source in zip(
            data["recommendations"],
            data["sources"]
        ):

            if source == "online":
                assert track_id in online_candidates

            elif source == "personal":
                assert track_id in personal_candidates

        print("\nПерсональные рекомендации до событий:")

        print(self.personal_before_events)

        print("\nГибридные рекомендации после событий:")

        self.print_json(data)

    def test_validation(self):
        """Проверка валидации некорректных запросов"""

        # Проверила отрицательный идентификатор пользователя
        self.request(
            "GET",
            "/recommendations",
            expected_status=422,
            params={
                "user_id": -1,
                "k": 10
            }
        )

        # Проверила нулевое количество рекомендаций
        self.request(
            "GET",
            "/recommendations",
            expected_status=422,
            params={
                "user_id": 0,
                "k": 0
            }
        )

        # Проверила превышение максимального количества рекомендаций
        self.request(
            "GET",
            "/recommendations",
            expected_status=422,
            params={
                "user_id": 0,
                "k": 101
            }
        )

        # Проверила отсутствие обязательного параметра
        self.request(
            "GET",
            "/recommendations",
            expected_status=422
        )

        # Проверила некорректный запрос регистрации события
        self.request(
            "POST",
            "/events",
            expected_status=422,
            json={
                "user_id": 0,
                "track_id": -1
            }
        )

    def test_additional_endpoints(self):
        """Проверка дополнительных эндпоинтов"""

        # Проверила выдачу популярных композиций
        popular = self.request(
            "GET",
            "/popular",
            params={"k": TEST_K}
        )

        assert popular["count"] == TEST_K

        assert popular["recommendations"] == (
            self.popular_tracks[:TEST_K].tolist()
        )

        # Проверила выдачу похожих треков
        track_id = int(self.similar_track_ids[0])

        similar = self.request(
            "GET",
            "/similar",
            params={
                "track_id": track_id,
                "k": TEST_K
            }
        )

        assert similar["count"] == TEST_K

        assert len(
            set(similar["recommendations"])
        ) == TEST_K

        assert track_id not in similar["recommendations"]

        # Проверила обработку неизвестного трека
        unknown_track = int(
            self.similar_track_ids[-1]
        ) + 1

        unknown = self.request(
            "GET",
            "/similar",
            params={
                "track_id": unknown_track,
                "k": TEST_K
            }
        )

        assert unknown["count"] == 0
        assert unknown["recommendations"] == []

    def test_performance(self):
        """Измерение времени последовательных HTTP-запросов"""

        latencies = []
        internal_latencies = []

        # Зафиксировала генератор случайных чисел
        rng = np.random.default_rng(42)

        # Выбрала случайных известных пользователей
        positions = rng.choice(
            len(self.user_ids),
            size=BENCHMARK_REQUESTS,
            replace=False
        )

        # Выполнила последовательные запросы рекомендаций
        for position in positions:

            user_id = int(
                self.user_ids[position]
            )

            start = time.perf_counter()

            response = self.session.get(
                f"{BASE_URL}/recommendations",
                params={
                    "user_id": user_id,
                    "k": TEST_K
                },
                timeout=REQUEST_TIMEOUT
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            assert response.status_code == 200

            data = response.json()

            self.validate_recommendations(
                data,
                user_id,
                TEST_K
            )

            latencies.append(elapsed_ms)

            internal_latencies.append(
                data["latency_ms"]
            )

        # Рассчитала характеристики времени ответа
        report = {
            "requests_count": BENCHMARK_REQUESTS,
            "successful_requests": len(latencies),
            "http_mean_ms": round(mean(latencies), 4),
            "http_median_ms": round(median(latencies), 4),
            "http_p95_ms": round(
                float(np.percentile(latencies, 95)),
                4
            ),
            "http_p99_ms": round(
                float(np.percentile(latencies, 99)),
                4
            ),
            "http_min_ms": round(min(latencies), 4),
            "http_max_ms": round(max(latencies), 4),
            "engine_mean_ms": round(
                mean(internal_latencies),
                4
            )
        }

        self.print_json(report)

    def run_test(self, name, test_function):
        """Запуск отдельного теста с сохранением результата"""

        print("\n" + "=" * 70, flush=True)

        print(name, flush=True)

        print("=" * 70, flush=True)

        start = time.perf_counter()

        try:

            test_function()

            status = "PASSED"

            logger.info(
                "Тест успешно пройден: %s",
                name
            )

        except Exception:

            status = "FAILED"

            logger.exception(
                "Ошибка выполнения теста: %s",
                name
            )

        elapsed = time.perf_counter() - start

        self.results.append({
            "test": name,
            "status": status,
            "duration_sec": round(elapsed, 4)
        })

    def run_all(self):
        """Выполнение полного набора тестов"""

        start_time = time.perf_counter()

        print("\n===== MUSIC RECOMMENDATION SERVICE TEST =====")

        print(f"Адрес сервиса: {BASE_URL}")

        # Подготовила последовательность проверок
        tests = [
            (
                "Проверка доступности сервиса",
                self.test_health
            ),
            (
                "Сценарий 1 - холодный старт",
                self.test_cold_start
            ),
            (
                "Сценарий 2 - персональные рекомендации",
                self.test_personal
            ),
            (
                "Сценарий 3 - гибридные рекомендации",
                self.test_hybrid
            ),
            (
                "Проверка валидации запросов",
                self.test_validation
            ),
            (
                "Проверка дополнительных эндпоинтов",
                self.test_additional_endpoints
            ),
            (
                "Проверка производительности",
                self.test_performance
            )
        ]

        # Выполнила все подготовленные тесты
        for name, test_function in tests:

            self.run_test(
                name,
                test_function
            )

        # Подвела итоги тестирования
        passed = sum(
            result["status"] == "PASSED"
            for result in self.results
        )

        failed = len(self.results) - passed

        print("\n" + "=" * 70)

        print("===== TEST SUMMARY =====")

        print("=" * 70)

        self.print_json(self.results)

        print(f"\nВсего тестов: {len(self.results)}")
        print(f"Успешно: {passed}")
        print(f"Ошибок: {failed}")

        print(
            f"Общее время тестирования: "
            f"{time.perf_counter() - start_time:.2f} сек"
        )

        self.session.close()

        if failed:

            print("\nTEST RESULT: FAILED")

            return False

        print("\nTEST RESULT: ALL TESTS PASSED")

        return True


if __name__ == "__main__":

    tester = ServiceTester()

    success = tester.run_all()

    raise SystemExit(
        0 if success else 1
    )
