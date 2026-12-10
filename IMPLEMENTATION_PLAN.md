# План реализации прототипа: Единый индекс влияния внешней среды для ОсОО «Альянс Алтын»

## Goal Description

Построить автономную двухуровневую систему мониторинга и оценки влияния внешней среды (новостей Кыргызстана/мира и числовых внешних показателей) на деятельность золотодобывающей компании ОсОО «Альянс Алтын» (месторождение Джеруй, Таласская область) с веб-дашбордом руководителя в официальном фирменном стиле компании и воспроизводимым запуском одной командой для проверки жюри.

Ключевые доменные и технические ограничения:
- **Автономность ядра:** Контур 1 работает локально на CPU без внешних LLM-сервисов и без гарантированного интернета на машине жюри (предусмотрен локальный SQLite snapshot за 30–60 дней). Контур 2 (LLM-обогащение формулировок) включается опционально тумблером и бесшовно деградирует при отключении.
- **Подтверждённые факты Джеруя:** собственная малая ГЭС пока не генерирует (плановый ввод — **2028 год**), текущая зависимость от внешней энергосети КР составляет 100% с аварийным переходом на ДГУ; вахта `15/15`; критические транспортные узлы — перевалы **Отмок** и **Тёо-Ашуу**. Неподтверждённые названия лагерей («Пионерский» / «2700») полностью исключены.
- **Официальная дизайн-система «Альянс Алтын»:** используем файлы из [Дизайн-система Альянс Алтын](file:///Users/stk312/AltynAlians/Дизайн-система Альянс Алтын/README.md) (`colors_and_type.css`, локальный шрифт `Onest`, `Lato` для крупных цифр, официальные SVG-логотипы из `assets/`, готовые компоненты). В `frontend/src/main.tsx` задаём `window.React = React` до импорта компонентов дизайн-системы, чтобы их глобальный `React.createElement` работал в Vite. Запрещены новые цвета, эмодзи и восклицательные знаки в текстах интерфейса и объяснений.

```mermaid
flowchart LR
    subgraph S1["Этап 1: Сбор данных"]
        RSS["RSS СМИ КР и мира"]
        EXT["Внешние API: XAU/USD, НБКР, Brent, Open-Meteo Джеруй/Отмок, USGS"]
    end

    subgraph S2["Этап 2: Офлайн-разметка Train"]
        DEV["Ручной prompt_dev (25)"]
        BATCH["Gemini 3.8 Flash Batch API (thinkingBudget=0)"]
        VAL["Авто-валидатор инвариантов"]
        GOLD["Неприкосновенный golden_test (75)"]
    end

    subgraph S3["Этап 3: Контур 1 (CPU)"]
        DEDUP["pymorphy3 + кластер дублей 48ч"]
        FEAT["Вектор X (~427): e5-small + 23 косинуса + доменные фичи"]
        HEADS["4 ML-головы: Linear vs LightGBM (5-fold GroupCV)"]
        RULES["Guardrails полярности + деловое объяснение"]
    end

    subgraph S4["Этап 4: Уровень 2"]
        IDX["Индекс 65% новости + 35% макро"]
        GUARD["Tail-Risk Guard + точная декомпозиция"]
    end

    subgraph S5["Этап 5: Подача"]
        API["FastAPI + SQLite"]
        UI["React/Vite дашборд (статика в FastAPI)"]
    end

    RSS --> DEDUP
    RSS --> BATCH
    DEV --> BATCH --> VAL --> HEADS
    GOLD -.-> HEADS
    DEDUP --> FEAT --> HEADS --> RULES --> IDX
    EXT --> IDX
    IDX --> GUARD --> API --> UI
```

---

## Структура проекта

```text
/Users/stk312/AltynAlians/
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── run.sh                              # Единая локальная команда запуска (без Docker)
├── README.md                           # Инструкция запуска одной командой для жюри
├── IMPLEMENTATION_PLAN.md              # Данный план реализации
├── backend/
│   ├── __init__.py
│   ├── config.py                       # Настройки, пути, веса, пороги, флаги offline/LLM
│   ├── db.py                           # SQLite WAL, схема БД, репозитории
│   ├── schemas.py                      # Pydantic v2 контракты (события, индекс, API)
│   ├── ontology.py                     # 18 подразделений (Прил. 1), 5 категорий (Прил. 2), гео/факторы
│   ├── collectors/
│   │   ├── __init__.py
│   │   ├── news_rss.py                 # Сборщик RSS (СМИ КР + Google News RSS + мировые RSS золота)
│   │   ├── macro_yfinance.py           # XAU/USD (GC=F) и Brent (BZ=F)
│   │   ├── macro_nbkr.py               # Официальный XML API НБКР (USD/KGS, RUB/KGS, ставка)
│   │   ├── macro_weather.py            # Open-Meteo (Джеруй + перевал Отмок: история и прогноз)
│   │   ├── macro_seismic.py            # USGS Earthquake API (радиус 250 км от Джеруй)
│   │   └── sync.py                     # Оркестратор обновления + сохранение/восстановление snapshot
│   ├── labeling/
│   │   ├── __init__.py
│   │   ├── prompts.py                  # Системный промпт с Приложениями 1-2, фактом ГЭС-2028, JSON-схемой
│   │   ├── prepare_manual.py           # Подготовка шаблонов prompt_dev (25) и golden_test (75)
│   │   ├── synthetic_rare.py           # Генерация ~300 синтетических примеров по редким подразделениям/ЧП
│   │   ├── audit_prompt.py             # Аудит промпта учителя на prompt_dev (цель >=90% совпадения)
│   │   ├── batch_label.py              # Gemini 3.8 Flash Batch API (thinkingBudget=0, пачки по 10, --smoke/--full/--resume)
│   │   └── validator.py                # 100% детерминированный валидатор инвариантов разметки
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── preprocess.py               # Очистка, pymorphy3 лемматизация, кластеризация дублей 48ч (C_src)
│   │   ├── features.py                 # Вектор X (~427): e5-small (384) + 23 косинуса + ~20 доменных фич
│   │   ├── rules.py                    # Guardrails полярности (USD/золото/ДТ/ГЭС/Отмок), стоп-омонимы, шаблоны объяснений
│   │   ├── train.py                    # Обучение 4 ML-голов (L2-Linear vs LightGBM на 5-fold GroupCV) + TF-IDF baseline
│   │   ├── evaluate.py                 # Отчёт всех KPI на неприкосновенном golden_test (metrics_report.json)
│   │   ├── inference.py                # Единый движок Контура 1 (автономный CPU) + опциональный Контур 2 (LLM)
│   │   └── llm_enricher.py             # Контур 2: опциональная полировка формулировок с таймаутом 6с и fallback
│   ├── index/
│   │   ├── __init__.py
│   │   ├── macro_scoring.py            # Нормализация XAU/USD, ДТ/энергосети, погоды/сейсмики, USD/KGS в [-5, +5]
│   │   └── engine.py                   # Формула 65/35, α_i, λ=2.0, Tail-Risk Guard, точная декомпозиция, 5 сводок
│   └── api/
│       ├── __init__.py
│       ├── main.py                     # FastAPI приложение, роуты API, раздача собранной статики фронта
│       └── routes.py                   # Эндпоинты: /health, /index, /events, /evaluate, /evaluate/batch, /refresh, /meta
├── frontend/
│   ├── package.json
│   ├── vite.config.ts                  # Сборка прямо в ../backend/static
│   ├── index.html
│   ├── public/
│   │   ├── assets/                     # Копии официальных SVG логотипов и фавиконов из Дизайн-системы
│   │   └── fonts/                      # Копия официального Onest-VariableFont_wght.ttf
│   └── src/
│       ├── main.tsx                    # Инициализация window.React = React до импорта DS-компонентов
│       ├── styles/
│       │   ├── tokens.css              # Официальный colors_and_type.css (подправлены пути к локальному Onest)
│       │   └── app.css                 # Сетка дашборда строго на CSS-переменных (--corp-*, --bg-*, --fg-*)
│       ├── design-system/              # Официальные компоненты (SectionTitle, StatCard, Badge, Tag, Tabs, Button, Field, FileUploader)
│       ├── api/client.ts               # Типизированный клиент к FastAPI
│       ├── components/
│       │   ├── Header.tsx              # Шапка с официальным SVG-логотипом, периодом, статусом ядра, тумблером Offline
│       │   ├── IndexHeroCard.tsx       # Крупный индекс (Lato), статус Норма/Требует оценки/Авария, Tail-Risk Guard баннер
│       │   ├── FactorDecomposition.tsx # Горизонтальная раскладка точных вкладов (новости + макро + Guard = I(t))
│       │   ├── HistoryChart.tsx        # График динамики индекса за 7/14/30/60 дн (Recharts) с кликабельными пиками
│       │   ├── CategorySummaryBar.tsx  # 5 компактных показателей категорий Приложения 2
│       │   ├── MacroStrip.tsx          # Карточки XAU/USD, USD/KGS, Brent/Энергосеть, Погода Джеруй/Отмок, USGS
│       │   ├── EventFeed.tsx           # Лента по |impact|, фильтр по 18 подразделениям/категориям/тону, раскрытие карточки
│       │   └── JurySandbox.tsx         # Вставка текста или загрузка JSON/CSV + мгновенный скоринг, симуляция индекса, метрики
│       └── App.tsx                     # Навигация по 3 вкладкам: Сводка руководителя / Лента событий / Песочница жюри
├── data/
│   ├── snapshot/                       # Замороженный SQLite snapshot (30-60 дн) для offline-запуска жюри
│   ├── manual/                         # prompt_dev.jsonl (25) и golden_test.jsonl (75)
│   ├── processed/                      # train_labeled.jsonl, review_critical.jsonl, metrics_report.json
│   └── artifacts/                      # level1_models.joblib, prototype_embeddings.npz, tfidf_baseline.joblib
└── tests/
    ├── test_ontology_rules.py          # Тесты полярности (USD+, золото+, ДТ-, омонимы «золотая медаль» -> 0)
    ├── test_dedup.py                   # Стресс-тест: 5 репостов одной новости -> 1 событие в индексе, C_src в [1.0, 1.15]
    ├── test_index_math.py              # Стресс-тест хвостового риска (1x-5 > 10x+1), Tail-Risk Guard, точная сумма вкладов
    ├── test_autonomy.py                # Тест автономности: отключение LLM -> |ΔI| <= 0.5 и отсутствие падений
    └── test_api_contract.py            # Интеграционный тест FastAPI (GET /api/index, POST /api/evaluate, batch JSON/CSV)
```

---

## Схема базы данных SQLite (`backend/db.py`)

4 таблицы в режиме WAL с детерминированной дедупликацией по `url_hash`:

```sql
CREATE TABLE IF NOT EXISTS raw_news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash TEXT UNIQUE NOT NULL,
    url TEXT,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    lang TEXT DEFAULT 'ru',
    published_at TEXT NOT NULL,          -- ISO-8601 UTC
    collected_at TEXT NOT NULL,
    cluster_id TEXT,                     -- ID склеенного сюжета (окно 48 ч)
    is_canonical INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS event_scores (
    cluster_id TEXT PRIMARY KEY,
    canonical_news_id INTEGER NOT NULL REFERENCES raw_news(id),
    title TEXT NOT NULL,
    text_excerpt TEXT NOT NULL,
    source TEXT NOT NULL,
    sources_count INTEGER NOT NULL DEFAULT 1,
    c_src REAL NOT NULL DEFAULT 1.0,     -- [1.00, 1.15]
    published_at TEXT NOT NULL,
    is_relevant INTEGER NOT NULL,        -- 0 | 1
    relevance_prob REAL NOT NULL,
    tone TEXT NOT NULL,                  -- positive | neutral | negative
    cat_economic REAL NOT NULL,          -- 0..5
    cat_political REAL NOT NULL,
    cat_social REAL NOT NULL,
    cat_technological REAL NOT NULL,
    cat_natural REAL NOT NULL,
    impact REAL NOT NULL,                -- -5..+5
    departments_json TEXT NOT NULL,      -- JSON array of department IDs
    explanation_local TEXT NOT NULL,     -- Деловой текст Контура 1 (без эмодзи и '!')
    explanation_llm TEXT,                -- Опциональный Контур 2
    model_version TEXT NOT NULL,
    scored_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS macro_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator TEXT NOT NULL,             -- xau_usd | usd_kgs | rub_kgs | nbkr_rate | brent_usd | weather_jeruy | weather_otmok | seismic_usgs | grid_status
    date TEXT NOT NULL,                  -- YYYY-MM-DD
    raw_value REAL,
    meta_json TEXT,                      -- Температура, осадки, ветер, магнитуда/дистанция
    normalized_score REAL NOT NULL,      -- [-5, +5]
    explanation TEXT NOT NULL,
    UNIQUE(indicator, date)
);

CREATE TABLE IF NOT EXISTS index_snapshots (
    as_of_date TEXT PRIMARY KEY,         -- YYYY-MM-DD
    index_value REAL NOT NULL,           -- [-5, +5]
    news_component REAL NOT NULL,
    macro_component REAL NOT NULL,
    tail_risk_triggered INTEGER NOT NULL,
    tail_risk_delta REAL NOT NULL,
    decomposition_json TEXT NOT NULL,    -- Точный вклад каждого события и макро-показателя
    category_summary_json TEXT NOT NULL, -- Сводка по 5 категориям
    computed_at TEXT NOT NULL
);
```

---

## Контракты REST API (`backend/api/routes.py`)

Все ответы строго типизированы Pydantic v2:

| Метод и путь | Назначение | Ключевые поля ответа |
|---|---|---|
| `GET /api/health` | Проверка готовности и статуса автономного ядра | `status`, `offline_mode`, `llm_enabled`, `model_version`, `events_count`, `last_sync_at` |
| `GET /api/index?days=30&offline=true` | Текущий индекс, динамика, декомпозиция, 5 категорий и макро-блок | `current_index`, `delta_24h`, `status_badge` (`norma`/`pending`/`avariya`), `tail_risk_guard`, `top_factors[]`, `other_factors_sum`, `history[]`, `categories[5]`, `macro_indicators[4]` |
| `GET /api/events?days=30&department=&category=&tone=&search=&sort=abs_impact` | Лента событий (по умолчанию сортировка по `|impact|` по убыванию, критические `|impact| >= 4`) | `total`, `critical_count`, `items[]` (оценки 5 категорий, `impact`, `tone`, `departments[]`, `explanation`, `sources_count`, `source_urls[]`) |
| `POST /api/evaluate` | Песочница жюри: скоринг 1 новости без записи или с симуляцией сдвига индекса | Вход: `{title, text, source, published_at, use_llm, simulate_index}` -> Выход: полный объект оценки Уровня 1 + `{index_before, index_after, index_delta}` |
| `POST /api/evaluate/batch` | Проверка пачки невиденных новостей (JSON или загруженный CSV-файл) | Массив полных оценок + сводка по шуму/критическим + возможность скачать результат JSON/CSV |
| `POST /api/refresh` | Запуск живого обновления RSS + внешних API и пересчёт индекса | `new_news`, `new_clusters`, `macro_updated`, `errors[]`, обновлённый `current_index` |
| `GET /api/meta` | Справочник 18 подразделений, 5 категорий, весов, $T_{1/2}$ и `metrics_report.json` | Полная конфигурация + метрики на `golden_test` для прозрачности на защите |

---

## Этапы реализации

### Этап 1. Каркас проекта, онтология, схема БД и сборщики данных + snapshot

1. **`backend/ontology.py`:**
   - Машиночитаемый справочник **18 подразделений (`DEPARTMENTS`)** из Приложения 1 (`mine`, `zif`, `energy_hpp`, `assets_maint`, `geotech`, `capex`, `procurement_logistics`, `finance`, `hr`, `ohs`, `ecology`, `gr_pr`, `security`, `it_asu`, `data_analytics`, `medical`, `camp_admin`, `executive`) с официальным русским названием, расширенным семантическим описанием для `e5-small` и словарём ключевых лемм.
   - **5 категорий риска (`RISK_CATEGORIES`)** из Приложения 2 с весами и периодами полураспада:
     - `economic`: вес `0.25`, $T_{1/2} = 10.0$ дн
     - `political`: вес `0.25`, $T_{1/2} = 30.0$ дн
     - `technological`: вес `0.22`, $T_{1/2} = 5.0$ дн *(повышенный вес: малая ГЭС вводится только в 2028 году, текущая генерация 0%, 100% зависимость от внешней энергосети КР и ДГУ)*
     - `natural`: вес `0.18`, $T_{1/2} = 2.5$ дн
     - `social`: вес `0.10`, $T_{1/2} = 14.0$ дн
   - Гео-онтология (строго без неподтверждённых лагерей «Пионерский»/«2700»):
     - Контур прямого попадания: «Альянс Алтын», «Джеруй», «Альянс Гидро», Таласская область, перевалы **Отмок** и **Тёо-Ашуу**, вахта `15/15`, ЗИФ Джеруй.
     - Контур отрасли и страны: закон о недрах КР, лицензии на недропользование, энергосистема КР, Токтогульская ГЭС/маловодье, веерные отключения, НБКР, налоги, пошлины ЕАЭС, дизтопливо/ГСМ, ДГУ.
     - Стоп-контексты омонимов: спорт («золотая медаль», «выиграл золото», турнир, чемпионат, футбол), шоу-бизнес, рестораны, кино.
2. **Сборщики данных с изоляцией ошибок и таймаутами:**
   - `news_rss.py`: RSS СМИ КР (`24.kg`, `kaktus.media`, `economist.kg`, `kabar.kg`, `akchabar.kg`), целевые Google News RSS (`hl=ru&gl=KG`: *«Альянс Алтын» OR Джеруй*, *Таласская область OR Отмок OR Тёо-Ашуу*, *Кыргызстан недропользование OR золото OR налог*, *Кыргызстан электроэнергия OR Токтогульская ГЭС OR дизтопливо*) и мировой рынок золота (`Kitco`, `Mining.com`, Google News EN). Неработающий источник логируется и пропускается без падения пайплайна.
   - `macro_yfinance.py`: `GC=F` (золото `XAU/USD`) и `BZ=F` (нефть `Brent` — дневной прокси стоимости ДТ/ГСМ).
   - `macro_nbkr.py`: официальный `https://www.nbkr.kg/XML/daily.xml` (+ архивный запрос) для `USD/KGS` и `RUB/KGS` + учётная ставка НБКР с fallback на последнее известное значение.
   - `macro_weather.py`: `Open-Meteo` (archive + forecast) для 2 точек: рудник Джеруй (`lat=42.54, lon=72.71`) и перевал Отмок (`lat=42.33, lon=73.12`).
   - `macro_seismic.py`: `USGS Earthquake API` (`lat=42.54, lon=72.71, maxradiuskm=250, minmagnitude=3.0`) за 60 дней.
   - `sync.py`: объединяет обновление и экспортирует замороженный snapshot `data/snapshot/altyn_snapshot.db` (30–60 дней истории).

---

### Этап 2. Пайплайн подготовки датасета и разметка `gemini-3.8-flash` Batch API

1. **`backend/labeling/prompts.py`:** жёсткий системный промпт для учителя (`gemini-3.8-flash`), включающий Приложения 1–2, шкалу `0..5` и `-5..+5`, подтверждённый факт «малая ГЭС вводится в 2028 году, сейчас 100% зависимость от внешней сети КР и ДГУ», правила полярности (`XAU/USD+ -> +`, `USD/KGS+ -> +`, `ДТ/тариф+ -> -`, «золотая медаль» -> `0`), деловой стиль объяснения (1–2 предложения без `!` и эмодзи) и строгий пакетный формат (10 новостей в 1 JSON-массиве).
2. **`prepare_manual.py` & `synthetic_rare.py`:**
   - Стратифицированный отбор непересекающихся по `cluster_id` ручных наборов: `data/manual/prompt_dev.jsonl` (**25 новостей** для калибровки промпта) и `data/manual/golden_test.jsonl` (**75 новостей**, включая 15–20 шумовых с омонимами, 35 типовых, 20 сложных ловушек).
   - `synthetic_rare.py`: генерация **~300 примеров** для редких подразделений (*Геотехническая служба*, *Медицинская служба*, *Служба безопасности*, *УКС*, *Дирекция по техсостоянию активов*, *ИТ и АСУ*, *Управление дата-аналитики*) и редких ЧП уровня `±5`.
3. **`audit_prompt.py`:** прогон `gemini-3.8-flash` (`thinking_budget=0`, `temperature=0`) на `prompt_dev.jsonl` и сверка с ручной разметкой (`Sign Accuracy`, `Noise FPR`, `MAE`, `Dept Micro-F1`) до достижения ≥90% согласия.
4. **`batch_label.py`:** официальный SDK `google-genai` (`client.files.upload` + `client.batches.create(model="gemini-3.8-flash", ...)`), в каждой строке JSONL — пачка из **10 новостей**, `thinkingBudget: 0`, `temperature: 0.0`, `responseMimeType: "application/json"`.
   - `--smoke`: обязательный первый запуск на 1 пакете из 10 новостей для замера реального времени очереди.
   - `--full` и `--resume`: полная пакетная разметка (~140 пакетов / ~1400 новостей) с сохранением `job.name` в `data/processed/train_labeled.jsonl`.
5. **`validator.py`:** 100% проверка инвариантов (`all(cat == 0) <=> impact == 0 and tone == "neutral" and departments == []`, совпадение знака `impact` и `tone`, диапазоны `[0, 5]` / `[-5, 5]`, валидность ID 18 подразделений) + выгрузка всех `|impact| >= 4` в `data/processed/review_critical.jsonl` для быстрого ручного ревью.

---

### Этап 3. Контур 1 (автономное CPU-ядро Уровня 1) и валидация метрик

1. **`backend/ml/preprocess.py`:** очистка текста, лемматизация `pymorphy3` (`lru_cache`), дедупликация репостов в окне **48 ч** (`cosine(e5_small) > 0.85` или `cosine(TF-IDF lemmas) > 0.72`) в единый `cluster_id`, выбор канонической новости и расчёт коэффициента достоверности $C_{\text{src}} = \min(1.15,\ 1.0 + 0.05 \cdot \ln(\text{sources\_count}))$.
2. **`backend/ml/features.py`:** детерминированный вектор `X` (~427 фич):
   - `v_news` (384): замороженный `intfloat/multilingual-e5-small` (`"passage: " + title + ". " + text[:1500]`, L2-нормированный).
   - `sim_depts` (18) + `sim_cats` (5): косинусное сходство с предрасчитанными (`prototype_embeddings.npz`) `"query: "` векторами 18 подразделений и 5 категорий.
   - `domain_features` (~20): гео-маркеры Джеруй/Талас/Отмок/Тёо-Ашуу/КР, направленность факторов в окне ±8 лемм (`gold_dir`, `usd_dir`, `fuel_tariff_dir` в `{-1, 0, +1}`), маркеры энергосети/ДГУ/ЧП/законов, стоп-контекст омонимов, `geo_multiplier`.
3. **`backend/ml/train.py` & `evaluate.py`:**
   - **5-fold GroupCV** (группировка по `cluster_id`): сравнение **L2-Linear** (`LogisticRegression`/`Ridge` на ~427 фичах) и **LightGBM** (`max_depth=4, num_leaves=15, min_child_samples=15` на `PCA(32) от v_news + 23 косинуса + 20 доменных`) с авто-выбором победителя для каждой из **4 ML-голов**:
     1. Голова 1 (`relevance`): бинарный классификатор + порог $\tau$ под `FPR < 5%`.
     2. Голова 2 (`categories_5`): 5 независимых регрессоров `[0, 5]` (на `relevant == 1`).
     3. Голова 3 (`impact`): `sign_clf` (`-1` vs `+1`) + `mag_reg` (`1..5` с учётом 5 выходов Головы 2) → тон из знака.
     4. Голова 4 (`departments_18`): `OneVsRest` 18 бинарных классификаторов с подбором порога по `Micro-F1`.
   - Параллельное обучение `TF-IDF` baseline (`tfidf_baseline.joblib`) для честного сравнения на защите.
   - `evaluate.py`: замер на неприкосновенном `golden_test.jsonl` → `data/processed/metrics_report.json` (целевые KPI: шум `F1 ≥ 0.90`, `FPR < 5%`; тон `Macro-F1 ≥ 0.85`; влияние `MAE ≤ 0.75`, `Spearman ≥ 0.85`; подразделения `Micro-F1 ≥ 0.80`).
4. **`backend/ml/rules.py`, `inference.py`, `llm_enricher.py`:**
   - Guardrails полярности (анти-омоним «золотая медаль» → `0`, страховка знака для однозначных макро/ЧП сигналов, согласование ненулевой категории и хотя бы 1 подразделения при `relevant == 1`).
   - Автономный деловой генератор объяснений (без `!` и эмодзи).
   - `Level1Scorer` (~35 мс/новость на CPU) + опциональный Контур 2 `llm_enricher.py` (таймаут 6 сек, при отключении или сбое возвращает Контур 1).

---

### Этап 4. Уровень 2 (Индекс 65/35, Tail-Risk Guard и стресс-тесты)

1. **`backend/index/macro_scoring.py`:** перевод макро-ряда в `[-5, +5]` с весами внутри 35% блока:
   - `XAU/USD` (вес `0.45`): отклонение от 14-дневной средней (`clip((pct_14d / 5.0) * 3.5, -5, +5)`).
   - `Энергосистема / ДТ` (вес `0.25`): 50% инверсный Brent + 50% сигнал свежих 72-часовых новостей об энергосети КР (с учётом 100% зависимости до 2028 года).
   - `Погода Отмок / Джеруй + Сейсмика USGS` (вес `0.15`, асимметрично `[-5, 0]`): мороз `< -20°C / -25°C` и ветер на Джеруй, снег `> 10 / 20 мм` на Отмоке, землетрясения $M \ge 4.0$ в радиусе 250 км.
   - `USD/KGS` (вес `0.15`): умеренный плюс при плавном росте, штраф за резкую волатильность (`|pct_14d| > 3%`).
2. **`backend/index/engine.py`:**
   - Для каждого события в 30-дневном окне: средневзвешенные $W_{\text{cat}}(i)$ и $T_{1/2}(i)$ по ненулевым категориям события, вес $\alpha_i = |s_i|^2 \cdot W_{\text{cat}}(i) \cdot 0.5^{\Delta t_i / T_{1/2}(i)} \cdot C_{\text{src}, i}$.
   - $I_{\text{news}}(t) = \frac{\sum_i \alpha_i s_i}{\sum_i \alpha_i + 2.0}$, $I_{\text{raw}}(t) = 0.65 \cdot I_{\text{news}}(t) + 0.35 \cdot I_{\text{macro}}(t)$.
   - **Tail-Risk Guard:** при активном $s_i \le -4.0$ за 72 часа и $I_{\text{raw}}(t) > 0$ индекс ограничивается `0.0`, а `tail_risk_delta = -I_raw(t)` добавляется явной строкой в декомпозицию.
   - **Точная аддитивная декомпозиция:** сумма всех вкладов событий, макро-индикаторов, `tail_risk_delta` и `clip_delta` равна `I(t)` с точностью `1e-6`. Плюс агрегированная сводка по 5 категориям Приложения 2.

---

### Этап 5. FastAPI REST API, React/Vite дашборд в фирменном стиле и упаковка запуска

1. **`frontend/` (React + Vite + TypeScript + Recharts + официальная Дизайн-система):**
   - Подключение официальных `colors_and_type.css`, шрифта `Onest`, `Lato` для цифр, SVG-логотипов (`logo-color-white.svg`, `logo-color-black.svg`, `favicon-color.svg`) и компонентов (`SectionTitle`, `StatCard`, `Badge`, `Tag`, `Tabs`, `Button`, `Field`, `FileUploader`) через `window.React = React` в `main.tsx`.
   - Строго корпоративная палитра (`#FCB018`, `#FF760D` только акцент, `#00948D` «Норма», `#E22D00` «Авария», нейтральные `#FFFFFF/#F4F4F4/#333333/#646464/#A7A7A7/#000000`), контурные SVG-иконки (`lucide-react`), **ноль эмодзи и восклицательных знаков**.
   - **3 вкладки:**
     1. *Сводка руководителя («Картина дня за 60 секунд»)*: текущий индекс (`Lato`), статус, баннер Tail-Risk Guard, раскладка вкладов (строго сходящаяся с `I(t)`), график динамики 7/14/30/60 дн с кликабельными пиками, 5 категорий риска, панель макро-показателей.
     2. *Лента событий*: сортировка по `|impact|` (`-5`/`+5` наверху), выделение критических (`|impact| >= 4`), фильтры по 18 подразделениям/5 категориям/тону, раскрытие полного объяснения и склеенных источников.
     3. *Песочница жюри и качество модели*: форма проверки своей новости с симуляцией сдвига индекса, загрузка JSON/CSV с экспортом оценок, тумблер «Без внешних ИИ», кнопка обновления парсеров, таблица честных метрик `TF-IDF Baseline vs Контур 1`.
2. **Упаковка запуска одной командой:**
   - Статика React/Vite собирается в `backend/static/` и раздаётся самим FastAPI на порту `8000`.
   - `Dockerfile` + `docker-compose.yml` (с предкэшированием `e5-small` и вшитым snapshot) + локальный `./run.sh` + пошаговый `README.md` для жюри.

---

## План проверки (Verification Plan)

### Автоматические тесты
```bash
# 1. Проверка сборщиков и генерации snapshot (Этап 1)
python3 -m backend.collectors.sync --days 30 --export-snapshot
python3 -c "import sqlite3; c=sqlite3.connect('data/snapshot/altyn_snapshot.db'); print('news:', c.execute('select count(*) from raw_news').fetchone()[0], 'macro:', c.execute('select indicator, count(*) from macro_series group by indicator').fetchall())"

# 2. Валидация размеченного train-датасета (Этап 2)
python3 -m backend.labeling.validator --input data/processed/train_labeled.jsonl

# 3. Обучение Контура 1 + честная оценка на неприкосновенном golden_test (Этап 3)
python3 -m backend.ml.train
python3 -m backend.ml.evaluate --golden data/manual/golden_test.jsonl
cat data/processed/metrics_report.json

# 4. Юнит- и стресс-тесты ядра, индекса, автономности и REST API (Этапы 3-5)
pytest -v tests/

# 5. Сборка фронтенда и проверка отсутствия ошибок TypeScript/Vite (Этап 5)
cd frontend && npm ci && npm run build

# 6. Проверка живого запуска и реальных ответов API (Этап 5)
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 &
curl -sf http://127.0.0.1:8000/api/health
curl -sf "http://127.0.0.1:8000/api/index?days=30"
curl -sf -X POST http://127.0.0.1:8000/api/evaluate -H "Content-Type: application/json" -d '{"title":"Снегопад закрыл перевал Отмок","text":"Движение по трассе Бишкек-Талас через перевал Отмок временно перекрыто из-за лавиноопасности.","source":"test","simulate_index":true}'
```

### Ручная проверка в браузере (включая offline-режим)
1. Проверить рендер шрифта `Onest` и цифр `Lato`, официальный SVG-логотип, отсутствие посторонних цветов, эмодзи и `!`.
2. Убедиться, что сумма вкладов на вкладке «Сводка руководителя» совпадает с текущим индексом, а фильтры и клик по графику работают без ошибок консоли.
3. Прогнать через «Песочницу жюри» 4 контрольные невиденные новости:
   - «Сборная Кыргызстана выиграла золото на чемпионате Азии по борьбе» -> `impact = 0`, все категории `0`, пустые подразделения.
   - «Курс доллара в Кыргызстане вырос на 2%» -> `impact > 0`, `Экономический > 0`, *Финансы и экономика*.
   - «В Таласской области введены веерные отключения электроэнергии» -> `impact <= -4`, `Технологический >= 4`, *Энергетика и ГЭС*, *ЗИФ*, *Рудник*, *Закупки и логистика*.
   - «В Таласской области зафиксировано землетрясение магнитудой 5.2» -> `impact <= -4`, `Природный >= 4`, *Геотехническая служба*, *Рудник*, *Охрана труда*.
4. Проверить запуск `docker compose up --build` (или `./run.sh`) с нуля по инструкции из `README.md`.

### Условия пересмотра плана (Re-plan if)
- 10-новостной `--smoke` в `gemini-3.8-flash` Batch API висит в очереди дольше 20 минут -> переключаем `batch_label.py` на синхронные пачки по 10 новостей (~$1.3 за весь прогон).
- На `prompt_dev` учитель даёт `< 85%` согласия по знаку или `> 10%` шума после 2 правок промпта -> пересматриваем few-shot примеры до запуска большого батча.
- На `golden_test` Контур 1 не достигает `FPR < 5%` или `Spearman >= 0.85` -> усиливаем доменные фичи и калибровку порогов до сборки финала.
- Какой-либо из внешних API (`yfinance`, `nbkr.kg`, `Open-Meteo`, `USGS`) заблокирован в сети окружения -> согласуем альтернативный источник или расширяем локальный snapshot.
