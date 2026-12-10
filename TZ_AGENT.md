# Техническое задание (для AI-агента): Система оценки влияния внешней среды и единого индекса для ОсОО «Альянс Алтын»

> **Команда:** `Dream Team` (направление «Дата-аналитика»).
> **Критичные дедлайны Дня 2 (10 декабря):**
> - **12:30** — сдача папки `DreamTeam_Дата-аналитика`: презентация PDF до 12 слайдов + ссылка на код + инструкция запуска.
> - **13:30** — прототип должен запускаться одной командой на машине проверяющих без участия команды и отрабатывать на невиденных новостях.
>
> Данный документ полностью самодостаточен. Выполняй требования строго по приоритетам (**P0** — обязательно для работоспособности и защиты; **P1** — подключается после полной стабилизации P0).

---

## 1. Цель и архитектура решения

Построить автономную двухуровневую систему мониторинга новостей Кыргызстана/мира и числовых внешних показателей, которая рассчитывает единый индекс влияния внешней среды на деятельность ОсОО «Альянс Алтын» (золоторудное месторождение Джеруй, Таласская область) в шкале **`[-5, +5]`** с точной факторной декомпозицией и привязкой к **18 подразделениям**.

Двухуровневая логика:
1. **Уровень 1 (Оценка события, Контур 1 на CPU):** получает новость (`title`, `text`, `source`, `published_at`) → определяет релевантность (`0`/`1`), оценки по 5 категориям риска (`0..5`, без знака), силу и знак влияния (`-5..+5`), тон (`positive`/`neutral`/`negative`), список затронутых подразделений (из 18) и деловое текстовое объяснение.
2. **Уровень 2 (Единый индекс компании):** агрегирует дедуплицированные события за 30 дней (65% веса) и нормализованные внешние числовые показатели (35% веса) с разными периодами полураспада по категориям, квадратичным приоритетом сильных рисков, защитой `Tail-Risk Guard` и точной аддитивной декомпозицией.

---

## 2. Жёсткие ограничения и запреты (DO / DO NOT)

### DO (обязательно)
- **Автономность ядра:** Контур 1 должен работать полностью локально на CPU (`~35 мс` на новость) без внешних LLM API и без доступа в интернет.
- **Offline-snapshot:** проект обязан включать замороженную SQLite-базу `data/snapshot/altyn_snapshot.db` (история 30–60 дней), чтобы после запуска у жюри дашборд сразу показывал живую картину даже без сети.
- **Подтверждённые факты о Джеруе:**
  - Малая ГЭС строится, плановый ввод в эксплуатацию — **2028 год**. Сейчас собственная генерация **0%**, компания на **100% зависит от внешней энергосети КР** и аварийно переходит на дизель-генераторы (ДГУ).
  - Высокогорное месторождение Джеруй в Таласской области, вахтовый график **15/15**, критические транспортные узлы — перевалы **Өтмөк** и **Тоо-Ашуу**.
  - В коде поиска, нормализации и правил матчить оба варианта написания перевалов (`өтмөк` / `отмок` / `отмек`, `тоо-ашуу` / `тёо-ашуу` / `тео-ашуу`), а в UI и шаблонах объяснений выводить единообразно **`Өтмөк`** и **`Тоо-Ашуу`**.
- **Относительные пути:** все пути в коде вычисляются от корня репозитория (`Path(__file__).resolve().parents[1]`) или через переменные окружения.
- **Официальная дизайн-система:** использовать строго токены, шрифт `Onest`, `Lato` для цифр, SVG-логотипы и компоненты из папки `Дизайн-система Альянс Алтын/` (см. раздел 7.2 — учесть macOS NFD-кодировку имени папки при копировании).

### DO NOT (категорически запрещено)
- **НЕ** использовать акции компании или других золотодобытчиков как целевую переменную: ОсОО «Альянс Алтын» — непубличная компания (акций нет), а мировые котировки не отражают перекрытие перевала Өтмөк и отключения сети в Таласе.
- **НЕ** упоминать ни в коде, ни в онтологии, ни в промптах, ни в UI неподтверждённые названия лагерей («Пионерский» / «2700»).
- **НЕ** полагаться на стандартный sentiment-BERT в качестве знака влияния: «курс доллара вырос» в СМИ звучит негативно, но для экспортёра золота это `+`; «снижение цен на золото обрадовало ювелиров» — для добытчика это `−`.
- **НЕ** хардкодить абсолютные пути вида `/Users/...`, не писать глухие `except: pass`, не коммитить `.env` и API-ключи.
- **НЕ** добавлять посторонние цвета помимо палитры брендбука, **НЕ** использовать эмодзи и **НЕ** использовать восклицательные знаки (`!`) в текстах интерфейса, статусов и сгенерированных объяснений.

---

## 3. Справочники предметной области (Приложения 1 и 2)

### 3.1. Приложение 1 — 18 подразделений компании (`DEPARTMENTS`)

| `id` | Официальное название | Описание деятельности (использовать в онтологии и для эмбеддингов) |
|---|---|---|
| `mine` | Рудник (карьер и подземная добыча) | Добыча руды открытым и подземным способом, буровзрывные работы, работа горной техники |
| `zif` | Золотоизвлекательная фабрика (ЗИФ) | Переработка руды, извлечение золота, выпуск готовой продукции |
| `energy_hpp` | Энергетика и ГЭС | Электроснабжение рудника и фабрики, проект малой ГЭС (ввод в 2028 г.), работа с энергосистемой страны, ДГУ |
| `assets_maint` | Дирекция по техническому состоянию активов | Обслуживание и ремонт оборудования, запчасти, плановые остановки |
| `geotech` | Геотехническая служба | Устойчивость бортов карьера, хвостохранилища, геологический контроль |
| `capex` | Управление капитального строительства | Строительство новых объектов, дороги, инфраструктура рудника |
| `procurement_logistics` | Закупки и логистика | Закупка оборудования, материалов, продуктов, топлива и реагентов; доставка на рудник |
| `finance` | Финансы и экономика | Бюджет, налоги, расчёты, отчётность, продажа золота |
| `hr` | Управление персоналом (HR) | Найм, вахтовые графики 15/15, обучение, зарплаты, более тысячи сотрудников |
| `ohs` | Охрана труда и промышленная безопасность | Безопасность сотрудников, проверки, расследование происшествий |
| `ecology` | Экология | Соблюдение экологических норм, мониторинг воды и воздуха, рекультивация |
| `gr_pr` | Связи с государством и общественностью (GR и PR) | Отношения с правительством, местными властями, жителями Таласской области, СМИ |
| `security` | Служба безопасности | Охрана объектов, пропускной режим, защита от хищений |
| `it_asu` | Управление по ИТ и АСУ | Корпоративные системы, связь, автоматизация производства, кибербезопасность |
| `data_analytics` | Управление дата-аналитики, инноваций и методологии | Аналитика, цифровые проекты, новые технологии |
| `medical` | Медицинская служба | Здоровье сотрудников на вахте, медосмотры, первая помощь |
| `camp_admin` | Вахтовый посёлок и административно-хозяйственная часть | Жильё, питание, транспорт сотрудников между Бишкеком, Таласом и рудником |
| `executive` | Руководство компании | Стратегия, крупные решения, отношения с акционерами |

### 3.2. Приложение 2 — 5 категорий риска (`RISK_CATEGORIES`), веса и полураспад

Шкала внутри каждой категории: `0` — не касается; `1–2` — касается отрасли/региона в целом, прямого влияния нет; `3` — заметно влияет на 1+ подразделений, требует внимания; `4` — серьёзно влияет на работу или затраты, нужна реакция руководства; `5` — может остановить работу или изменить планы компании. Знака у категорий нет; знак задаётся отдельно в `impact` (`[-5, +5]`).

| `id` | Категория | Вес $W_k$ | $T_{1/2}$ (дн) | Что относится и примеры |
|---|---|---|---|---|
| `economic` | Экономический | `0.25` | `10.0` | Цены на золото, курсы валют, налоги, пошлины ЕАЭС, ставки НБКР, стоимость ГСМ/поставок |
| `political` | Политический | `0.25` | `30.0` | Законодательство и регулирование недропользования, лицензии, требования госорганов, санкции |
| `technological` | Технологический | `0.22` | `5.0` | Электроснабжение (100% зависимость от сети КР до 2028 г.), ДГУ, дороги и перевалы Өтмөк/Тоо-Ашуу, оборудование, запчасти, кибератаки, новые технологии ЗИФ |
| `natural` | Природный | `0.18` | `2.5` | Землетрясения, сели, оползни, паводки, засуха, маловодье на Токтогульской ГЭС, сильные морозы, снегопады, эпидемии |
| `social` | Социальный | `0.10` | `14.0` | Взаимодействие с местными сообществами Таласа, общественное мнение о горной отрасли, рынок труда, зарплаты, миграция, протесты |

---

## 4. Целевая структура репозитория и стек

### Стек
- **Backend & ML:** Python `3.10+`, `fastapi`, `uvicorn[standard]`, `pydantic>=2.6`, `pydantic-settings`, `sqlite3` (WAL), `sentence-transformers` (`intfloat/multilingual-e5-small`), `torch` (CPU), `pymorphy3`, `scikit-learn`, `lightgbm`, `numpy`, `pandas`, `scipy`, `joblib`.
- **Collectors & Labeling:** `feedparser`, `httpx`, `beautifulsoup4`, `yfinance`, `google-genai`, `python-dotenv`.
- **Testing:** `pytest`, `httpx` (`TestClient`).
- **Frontend:** `React 18+`, `Vite`, `TypeScript`, `Recharts`, `lucide-react` (иконки только контурные SVG, `strokeWidth={1.5}`).

### Дерево файлов

```text
/
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── run.sh
├── README.md
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── schemas.py
│   ├── ontology.py
│   ├── collectors/
│   │   ├── __init__.py
│   │   ├── news_rss.py
│   │   ├── macro_yfinance.py
│   │   ├── macro_nbkr.py
│   │   ├── macro_weather.py
│   │   ├── macro_seismic.py
│   │   └── sync.py
│   ├── labeling/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   ├── prepare_manual.py
│   │   ├── synthetic_rare.py
│   │   ├── audit_prompt.py
│   │   ├── batch_label.py
│   │   └── validator.py
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── preprocess.py
│   │   ├── features.py
│   │   ├── rules.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── inference.py
│   │   └── llm_enricher.py
│   ├── index/
│   │   ├── __init__.py
│   │   ├── macro_scoring.py
│   │   └── engine.py
│   ├── static/                        # Сюда собирается Vite-билд фронтенда
│   └── api/
│       ├── __init__.py
│       ├── main.py
│       └── routes.py
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   ├── public/
│   │   ├── assets/                    # Копии официальных SVG-логотипов и фавиконов
│   │   └── fonts/                     # Копия Onest-VariableFont_wght.ttf
│   └── src/
│       ├── main.tsx                   # window.React = React до импорта DS-компонентов
│       ├── styles/
│       │   ├── tokens.css             # Копия colors_and_type.css (исправленный путь к шрифту)
│       │   └── app.css
│       ├── design-system/             # Копии официальных компонентов из Дизайн-системы
│       ├── api/client.ts
│       ├── components/
│       │   ├── Header.tsx
│       │   ├── IndexHeroCard.tsx
│       │   ├── FactorDecomposition.tsx
│       │   ├── HistoryChart.tsx
│       │   ├── CategorySummaryBar.tsx
│       │   ├── MacroStrip.tsx
│       │   ├── EventFeed.tsx
│       │   └── JurySandbox.tsx
│       └── App.tsx
├── data/
│   ├── snapshot/altyn_snapshot.db
│   ├── manual/                        # prompt_dev.jsonl (~25) и golden_test.jsonl (~55-60)
│   ├── processed/                     # train_labeled.jsonl, review_critical.jsonl, metrics_report.json
│   └── artifacts/                     # level1_models.joblib, prototype_embeddings.npz, tfidf_baseline.joblib
└── tests/
    ├── test_ontology_rules.py
    ├── test_dedup.py
    ├── test_index_math.py
    ├── test_autonomy.py
    └── test_api_contract.py
```

---

## 5. Спецификация по этапам реализации

### Этап 1 (P0): Каркас, БД, онтология и сборщики + snapshot

#### 5.1. SQLite DDL (`backend/db.py`)
Использовать `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`. При старте приложения, если рабочая БД пуста/отсутствует, автоматически копировать или инициализировать её из `data/snapshot/altyn_snapshot.db`.

```sql
CREATE TABLE IF NOT EXISTS raw_news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash TEXT UNIQUE NOT NULL,
    url TEXT,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    lang TEXT DEFAULT 'ru',
    published_at TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    cluster_id TEXT,
    is_canonical INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS event_scores (
    cluster_id TEXT PRIMARY KEY,
    canonical_news_id INTEGER NOT NULL REFERENCES raw_news(id),
    title TEXT NOT NULL,
    text_excerpt TEXT NOT NULL,
    source TEXT NOT NULL,
    sources_count INTEGER NOT NULL DEFAULT 1,
    c_src REAL NOT NULL DEFAULT 1.0,
    published_at TEXT NOT NULL,
    is_relevant INTEGER NOT NULL,
    relevance_prob REAL NOT NULL,
    tone TEXT NOT NULL,                  -- positive | neutral | negative
    cat_economic REAL NOT NULL,
    cat_political REAL NOT NULL,
    cat_social REAL NOT NULL,
    cat_technological REAL NOT NULL,
    cat_natural REAL NOT NULL,
    impact REAL NOT NULL,                -- -5..+5
    departments_json TEXT NOT NULL,      -- JSON list of department IDs
    explanation_local TEXT NOT NULL,
    explanation_llm TEXT,
    model_version TEXT NOT NULL,
    scored_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS macro_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator TEXT NOT NULL,             -- xau_usd | usd_kgs | rub_kgs | nbkr_rate | brent_usd | weather_jeruy | weather_otmok | seismic_usgs | grid_status
    date TEXT NOT NULL,                  -- YYYY-MM-DD
    raw_value REAL,
    meta_json TEXT,
    normalized_score REAL NOT NULL,      -- [-5, +5]
    explanation TEXT NOT NULL,
    UNIQUE(indicator, date)
);

CREATE TABLE IF NOT EXISTS index_snapshots (
    as_of_date TEXT PRIMARY KEY,
    index_value REAL NOT NULL,
    news_component REAL NOT NULL,
    macro_component REAL NOT NULL,
    tail_risk_triggered INTEGER NOT NULL,
    tail_risk_delta REAL NOT NULL,
    decomposition_json TEXT NOT NULL,
    category_summary_json TEXT NOT NULL,
    computed_at TEXT NOT NULL
);
```

#### 5.2. Сборщики данных (`backend/collectors/`)
Каждый источник оборачивается в `try/except httpx.HTTPError / Exception` с логированием и таймаутом `10s`, чтобы сбой одного сайта не останавливал `sync.py`.
- **`news_rss.py`:**
  - СМИ КР: `24.kg`, `kaktus.media`, `economist.kg`, `kabar.kg`, `akchabar.kg` (проверить доступные RSS-ленты; если сайт отдаёт 403/HTML без RSS — логировать и полагаться на Google News RSS с фильтром `site:...`).
  - Целевые Google News RSS (`hl=ru&gl=KG&ceid=KG:ru`): запросы `«Альянс Алтын» OR Джеруй`, `Таласская область OR Өтмөк OR Отмок OR Тоо-Ашуу`, `Кыргызстан недропользование OR золото OR налог`, `Кыргызстан электроэнергия OR Токтогульская ГЭС OR дизтопливо`, `site:24.kg OR site:economist.kg OR site:akchabar.kg экономика OR энергетика`.
  - Мировой рынок золота: Google News RSS (`hl=en&gl=US&ceid=US:en` по `gold price OR gold mining`) + `Mining.com` / `Kitco` RSS.
  - Извлечение текста: `title` + очищенный `summary/description` (и при доступности без блокировки — короткий добор первого абзаца статьи).
- **`macro_yfinance.py`:** загрузка 60–90 дней для `GC=F` (XAU/USD) и `BZ=F` (Brent). Обязательна проверка на пустой DataFrame и `NaN`.
- **`macro_nbkr.py`:** официальный `https://www.nbkr.kg/XML/daily.xml` (`USD`, `RUB`) + при доступности архивный XML НБКР; при сбое или отсутствии истории >14 дн — безопасный fallback через `yfinance` (`KGS=X`) для исторического ряда USD/KGS с обязательным приоритетом НБКР для актуального дня. Учётная ставка НБКР — парсинг официальной страницы/XML с fallback на последнее известное значение.
- **`macro_weather.py`:** `Open-Meteo` archive + forecast API (без ключа) за 60 дней + 3 дня вперёд для 2 точек:
  - Рудник Джеруй: `lat=42.54, lon=72.71` (`temperature_2m_min`, `precipitation_sum`, `snowfall_sum`, `wind_gusts_10m_max`).
  - Перевал Өтмөк: `lat=42.33, lon=73.12` (`temperature_2m_min`, `snowfall_sum`, `precipitation_sum`, `wind_gusts_10m_max`).
- **`macro_seismic.py`:** `USGS Earthquake API` (`https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&latitude=42.54&longitude=72.71&maxradiuskm=250&minmagnitude=3.0` за 60 дней).
- **`sync.py`:** CLI `python -m backend.collectors.sync --days 45 --export-snapshot` — собирает новости + макро, пересчитывает/обновляет историю (если модели уже обучены) и сохраняет чистый `data/snapshot/altyn_snapshot.db`.

---

### Этап 2 (P0): Подготовка датасета, разметка `gemini-3.8-flash` и валидатор

1. **`backend/labeling/prompts.py`:** системный промпт, содержащий:
   - Полные Приложения 1 (18 `id` подразделений) и 2 (5 категорий и шкалу `0..5`, стр. 7–8).
   - Контекст Джеруя: малая ГЭС вводится в **2028 г.** (сейчас 0%, 100% зависимость от сети КР и ДГУ), вахта 15/15, перевалы Өтмөк и Тоо-Ашуу.
   - Правила знака: рост XAU/USD → `+`, умеренный рост USD/KGS → `+`, рост ДТ/тарифов/налогов → `−`, омонимы («золотая медаль»/спорт/шоу) → `0` везде.
   - Деловое объяснение (1–2 предложения, строго без `!` и эмодзи).
   - Пакетная JSON-схема: массив из **10 объектов** `[{id, is_relevant, tone, categories: {economic, political, social, technological, natural}, impact, departments, explanation}]`.
2. **`prepare_manual.py`:** после сбора реальных новостей (`~1200`) стратифицированно отбирает и блокирует по `cluster_id` от попадания в `train`:
   - `data/manual/prompt_dev.jsonl` (`~20–25` новостей для калибровки промпта учителя).
   - `data/manual/golden_test.jsonl` (`~55–60` новостей — итого **~80 ручных новостей Golden Set**; включает `15+` явного шума с омонимами, `25` типовых новостей, `15–20` ловушек по всем 5 категориям).
   Скрипт создаёт готовые JSONL-шаблоны с пустыми полями разметки для быстрого заполнения командой.
3. **`synthetic_rare.py`:** генерирует **~300** разнообразных по формулировкам и языку (RU + EN) примеров для редких подразделений (`geotech`, `medical`, `security`, `capex`, `assets_maint`, `it_asu`, `data_analytics`) и редких ЧП `±5` (авария на ЗИФ, оползень борта карьера, кибератака на АСУ, вспышка ОРВИ на вахте, землетрясение в Таласе, запуск ГЭС в 2028), чтобы у каждого из 18 классов было `>= 25` позитивных примеров в `train`.
4. **`audit_prompt.py`:** прогоняет `gemini-3.8-flash` (`thinking_budget=0`, `temperature=0`) на `prompt_dev.jsonl` и печатает метрики согласия с человеком (`Sign Accuracy`, `Noise FPR`, `MAE`, `Dept Micro-F1`) и список расхождений. Цель — `>= 90%` согласия до массовой разметки.
5. **`batch_label.py`:** использует официальный SDK `google-genai` (`GEMINI_API_KEY` из `.env`), модель `gemini-3.8-flash`, `thinking_budget=0`, пачки по **10 новостей**:
   - **Режим `--mode batch --smoke`:** загрузка JSONL в `client.files.upload` → `client.batches.create(model="gemini-3.8-flash", ...)` на 10 новостей для замера очереди. **Тайм-бокс для Дня 2:** если smoke-batch не завершается за `5–7 минут`, автоматически/по флагу переключаться на быстрый режим.
   - **Режим `--mode sync` (быстрый фолбэк Дня 2):** `ThreadPoolExecutor(max_workers=8)` отправляет ~140 пакетных запросов (по 10 новостей в каждом, `thinking_budget=0`, `response_mime_type="application/json"`) за `~2–3 минуты` (ориентировочная стоимость ~$1.3).
   - Поддержка `--resume` и сохранение чекпоинтов в `data/processed/train_labeled.jsonl`.
6. **`validator.py`:** детерминированная проверка **100%** строк `train_labeled.jsonl`:
   - `all(cat == 0)` ↔ `impact == 0` и `tone == "neutral"` и `departments == []`.
   - `impact > 0` → `tone == "positive"`; `impact < 0` → `tone == "negative"`.
   - Диапазоны: категории `[0, 5]`, `impact` `[-5, 5]`, `|impact| <= max(cats) + 1.0`, все `departments` входят в 18 ID Приложения 1, в `explanation` нет `!` и эмодзи.
   - Строки с исправимым несоответствием либо чистятся по инварианту, либо логируются в отчёт; все кейсы с `|impact| >= 4` дополнительно сохраняются в `data/processed/review_critical.jsonl` для быстрого ручного просмотра командой.

---

### Этап 3 (P0 + P1): Контур 1 (автономное CPU-ядро Уровня 1)

1. **`backend/ml/preprocess.py` (P0):**
   - Очистка HTML, нормализация, кэшируемая лемматизация `pymorphy3`.
   - **Дедупликация репостов в окне 48 ч:** два текста склеиваются в один `cluster_id`, если `cosine(e5_small) > 0.85` ИЛИ `cosine(TF-IDF lemmas) > 0.72` при `|Δt| <= 48h`. Каноническая новость — с самым полным текстом.
   - Коэффициент достоверности: $C_{\text{src}} = \min\big(1.15,\ 1.0 + 0.05 \cdot \ln(\text{sources\_count})\big)$, где `sources_count` — число уникальных СМИ в кластере.
2. **`backend/ml/features.py` (P0):** единый вектор `X` (~427 фич):
   - `v_news` (`384`): `intfloat/multilingual-e5-small` (`"passage: " + title + ". " + text[:1500]`, L2-нормированный).
   - `sim_depts` (`18`) + `sim_cats` (`5`): косинусная близость к заранее предрасчитанным (`prototype_embeddings.npz`) `"query: "`-векторам описаний 18 подразделений и 5 категорий.
   - `domain_features` (`~20`):
     - `has_alliance_altyn`, `has_jeruy`, `has_talas`, `has_pass_otmok_teo` (матчит `өтмөк/отмок` и `тоо-ашуу/тёо-ашуу`), `has_kyrgyzstan`, `has_gold_mining`, `has_energy_grid_dgu`, `has_hpp_project`.
     - **Направленность факторов в окне ±8 лемм вокруг сущности:** `gold_dir` (`-1/0/+1`), `usd_dir` (`-1/0/+1`), `fuel_tariff_dir` (`-1/0/+1`).
     - `has_emergency_word`, `has_law_tax_word`, `has_social_labor_word`, `has_noise_homonym` («золото» + турнир/медаль/чемпионат/спорт), `has_noise_topic` (футбол/ресторан/шоу-бизнес/кино), `max_sim_dept`, `max_sim_cat`, `geo_multiplier` (`1.3` / `1.0` / `0.8`).
3. **`backend/ml/train.py` (P0):**
   - Строго **5-fold GroupKFold** с группировкой по `cluster_id` (и с гарантией отсутствия пересечения с `golden_test.jsonl`).
   - Сравнение двух семейств для каждой из **4 ML-голов** (победитель выбирается автоматически по целевой CV-метрике):
     - **Семейство A (`L2-Linear`):** `StandardScaler` на табличной части + `LogisticRegression` / `Ridge` на всех ~427 фичах (подбор `C`/`alpha`).
     - **Семейство B (`LightGBM`):** на сжатых признаках `PCA(n_components=32)` от `v_news` + `23` косинуса + `20` доменных фич (`~75` фич; `max_depth=4`, `num_leaves=15`, `min_child_samples=15`).
   - **4 ML-головы (сохраняются в `data/artifacts/level1_models.joblib`):**
     1. Голова 1 (`relevance`): бинарный классификатор + авто-подбор порога $\tau$ на OOF для `FPR < 5%`.
     2. Голова 2 (`categories_5`): 5 независимых регрессоров `[0, 5]` (обучаются на `relevant == 1`).
     3. Голова 3 (`impact`): `sign_clf` (`-1` vs `+1`) + `mag_reg` (`1..5`, на вход также подаются 5 OOF-предсказаний Головы 2) → итог `sign * mag` в `[-5, +5]` и тон.
     4. Голова 4 (`departments_18`): `OneVsRest` 18 бинарных классификаторов с подбором порога на OOF под `Micro-F1`.
   - Параллельно обучается `TF-IDF + Ridge/LogReg` baseline (`data/artifacts/tfidf_baseline.joblib`) для слайда сравнения.
4. **`backend/ml/rules.py` (P0):**
   - Guardrails: жёсткий фильтр омонимов (`has_noise_homonym == 1` и нет `has_alliance_altyn`/`has_jeruy`/`has_gold_mining` → принудительно `0` везде); страховка полярности (явный рост золота без налогов → `+`; закрытый перевал Өтмөк / веерные отключения / землетрясение в Таласе / рост цены ДТ → `−`); при `is_relevant == 1` минимум одна категория `>= 1` и минимум одно подразделение (top-1 по вероятности).
   - **Автономный деловой генератор объяснений:** 1–2 чётких предложения из сработавших категорий, доменных триггеров и служб (без `!` и без эмодзи).
5. **`backend/ml/evaluate.py` (P0):** прогоняет `level1_models.joblib` и `tfidf_baseline.joblib` строго на неприкосновенном `golden_test.jsonl`, записывает `data/processed/metrics_report.json` и проверяет целевые KPI:
   - Фильтр шума: `F1 >= 0.90`, `FPR < 5%`
   - Тон события: `Macro-F1 >= 0.85`
   - Влияние (`-5..+5`): `MAE <= 0.75`, `Spearman >= 0.85`
   - 18 подразделений: `Micro-F1 >= 0.80`
6. **`backend/ml/inference.py` (P0) & `llm_enricher.py` (P1):**
   - `Level1Scorer` держит `e5-small` и `level1_models.joblib` в памяти.
   - `llm_enricher.py` работает только при `use_llm=True` и наличии `GEMINI_API_KEY`; таймаут `6s`; при таймауте/ошибке возвращает текст Контура 1 без потери оценок.

---

### Этап 4 (P0): Уровень 2 — Макро-блок, единый индекс `-5..+5` и декомпозиция

1. **`backend/index/macro_scoring.py`:** расчёт дневного `I_macro(t)` из 4 взвешенных компонент (в сумме `1.0` внутри 35% макро-блока):
   - `xau_usd` (вес `0.45`): `clip((pct_vs_14d_ma / 5.0) * 3.5, -5.0, +5.0)`.
   - `energy_diesel` (вес `0.25`): `0.5 * brent_score + 0.5 * grid_signal_72h`, где `brent_score = clip(-(pct_vs_14d_ma / 7.0) * 3.0, -5.0, +5.0)`, а `grid_signal_72h` формируется из свежих релевантных новостей об энергосети КР/Таласа (`impact <= -2` при `has_energy_grid_dgu == 1`) с учётом 100% зависимости от сети до 2028 года.
   - `weather_seismic` (вес `0.15`, асимметрично `[-5.0, 0.0]`): норма = `0`; Джеруй `tmin < -20°C` (`-1.5`), `< -25°C` (`-3.0`), ветер `> 18 м/с` (`-1.5`); Өтмөк снег `> 10 мм` (`-2.0`), `> 20 мм` (`-4.0`); USGS за 72 ч ($M \ge 4.0$ в радиусе 250 км с затуханием по расстоянию; $M \ge 5.0$ и $< 100$ км → `-5.0`); итого `clip(sum_or_worst, -5.0, 0.0)`.
   - `usd_kgs` (вес `0.15`): умеренный плюс при плавном росте за 14 дн (`pct in (0, 3%]` → до `+1.5`), штраф за резкую волатильность (`|pct_14d| > 3%` → до `-3.0` из-за удорожания/риска импорта запчастей).
2. **`backend/index/engine.py`:** окно **30 дней**:
   - Для каждого канонического релевантного события $i$ ($0 \le \Delta t_i \le 30$ дн):
     $$W_{\text{cat}}(i) = \frac{\sum_{k=1}^5 c_{i,k} \cdot W_k}{\sum_{k=1}^5 c_{i,k}}, \qquad T_{1/2}(i) = \frac{\sum_{k=1}^5 c_{i,k} \cdot T_k}{\sum_{k=1}^5 c_{i,k}}$$
     $$\alpha_i = |s_i|^2 \cdot W_{\text{cat}}(i) \cdot 0.5^{\Delta t_i / T_{1/2}(i)} \cdot C_{\text{src}, i}$$
   - Новостная компонента ($\lambda = 2.0$):
     $$I_{\text{news}}(t) = \frac{\sum_i \alpha_i \cdot s_i}{\sum_i \alpha_i + 2.0}$$
   - Итог:
     $$I_{\text{raw}}(t) = 0.65 \cdot I_{\text{news}}(t) + 0.35 \cdot I_{\text{macro}}(t)$$
   - **Tail-Risk Guard:** если существует событие с $s_i \le -4.0$ и $\Delta t_i < 3.0$ дн (72 ч) и $I_{\text{raw}}(t) > 0$, то $I(t) = 0.0$, а `tail_risk_delta = -I_raw(t)`. Иначе $I(t) = \text{clip}(I_{\text{raw}}(t), -5.0, +5.0)$ с фиксацией `clip_delta`.
   - **Точный инвариант аддитивной декомпозиции:**
     - Вклад события $i$: $\text{contrib}_i = 0.65 \cdot \frac{\alpha_i \cdot s_i}{\sum_j \alpha_j + 2.0}$.
     - Вклад макро-блока $m$: $\text{contrib}_m = 0.35 \cdot w_m \cdot \text{score}_m$.
     - $\left|\sum_i \text{contrib}_i + \sum_m \text{contrib}_m + \text{tail\_risk\_delta} + \text{clip\_delta} - I(t)\right| \le 10^{-6}$.
   - Плюс расчёт сводки по **5 категориям Приложения 2** и динамики по дням за выбранный период.

---

### Этап 5 (P0): FastAPI, React/Vite на официальной дизайн-системе и упаковка

#### 5.1. REST API (`backend/api/routes.py`)
- `GET /api/health` → `{status, offline_mode, llm_enabled, model_version, events_count, last_sync_at}`
- `GET /api/index?days=30&offline=true` → `{current_index, delta_24h, status_badge, tail_risk_guard, tail_risk_delta, top_factors[], other_factors_sum, history[], categories[5], macro_indicators[4]}`
  - Маппинг `status_badge`: при `tail_risk_guard == true` или `current_index <= -2.5` → `avariya` («Авария»); при `-2.5 < current_index < 0` → `pending` («Требует оценки»); при `current_index >= 0` → `norma` («Норма»).
- `GET /api/events?days=30&department=&category=&tone=&search=&sort=abs_impact` → `{total, critical_count, items[]}` (сортировка по умолчанию по `|impact|` убыванию; критические `|impact| >= 4`).
- `POST /api/evaluate` → вход `{title, text, source, published_at, use_llm, simulate_index}` → выход: полная оценка Уровня 1 + `{index_before, index_after, index_delta}`.
- `POST /api/evaluate/batch` → приём JSON-массива или `multipart/form-data` CSV → массив оценок + сводка (шум / критические / распределение по службам).
- `POST /api/refresh` → живое обновление RSS + макро API (если `offline=false`) → `{new_news, new_clusters, macro_updated, errors[], current_index}`.
- `GET /api/meta` → справочник 18 подразделений, 5 категорий, весов, $T_{1/2}$ и `metrics_report.json`.

#### 5.2. Интеграция официальной дизайн-системы (`frontend/`)
- **Важно про macOS пути:** папка дизайн-системы называется `Дизайн-система Альянс Алтын/` (на macOS буква `й` в имени может быть в NFD `и\u0306` — при копировании используй Python `pathlib` / поиск по маске, а не жёстко вбитую NFC-строку).
- Скопировать в `frontend/public/`:
  - `fonts/Onest-VariableFont_wght.ttf` -> `frontend/public/fonts/Onest-VariableFont_wght.ttf`
  - `assets/logo-color-white.svg`, `logo-color-black.svg`, `favicon-color.svg` -> `frontend/public/assets/`
- Скопировать и адаптировать в `frontend/src/styles/tokens.css` официальный `colors_and_type.css` (поправить `url('/fonts/Onest-VariableFont_wght.ttf')` и убрать внешний Google Fonts `@import`, если работаем полностью offline; шрифт `Lato` подключить с безопасным локальным fallback `font-variant-numeric: tabular-nums`).
- Скопировать в `frontend/src/design-system/` готовые компоненты из `components/` (`SectionTitle`, `StatCard`, `Badge`, `Tag`, `Tabs`, `Button`, `Field`, `FileUploader`). В `frontend/src/main.tsx` **до импорта компонентов дизайн-системы** выполнить `import React from 'react'; (window as any).React = React;` (так как компоненты DS используют глобальный `React.createElement`).
- **Строгие правила палитры и тона:**
  - Только `--corp-yellow` (`#FCB018`), `--corp-yellow-soft` (`#FFECC5`), `--corp-orange` (`#FF760D` только акценты/плюсы/метки), `--corp-norma` (`#00948D`), `--corp-avariya` (`#E22D00`), нейтральные `#FFFFFF`, `#F4F4F4`, `#EAEAEA`, `#A7A7A7`, `#646464`, `#333333`, `#222222`, `#121212`, `#000000`.
  - **Ноль эмодзи, ноль восклицательных знаков (`!`).**
- **3 вкладки в `App.tsx`:**
  1. **Сводка руководителя («Картина дня за 60 секунд»):** тёмная шапка (`#121212`) с `logo-color-white.svg`, период `7/14/30/60`, статус «Автономное ядро: активно», тумблер «Без внешних ИИ»; крупный индекс + `Badge` + `Tail-Risk Guard` баннер; точная раскладка вкладов (горизонтальные бары); график динамики Recharts (кликабельные точки); сводка 5 категорий риска; карточки 4–5 макро-показателей.
  2. **Лента событий:** сортировка по `|impact|` (`-5`/`+5` наверху), выделение `|impact| >= 4`, фильтры по 18 подразделениям, 5 категориям, тону и поиску; раскрытие карточки с 5 баллами категорий, службами, объяснением и списком склеенных СМИ-дублей.
  3. **Песочница жюри и качество модели:** форма ввода произвольной новости + симуляция сдвига индекса; загрузчик пачки JSON/CSV (`FileUploader`) с выгрузкой результата; кнопка «Обновить данные»; таблица честных метрик `TF-IDF Baseline vs Контур 1` из `/api/meta`.
- **Сборка и упаковка:** `vite.config.ts` собирает бандл в `../backend/static`; `backend/api/main.py` раздаёт статику на `/` и SPA-роутах; один процесс на порту `8000`. Подготовить `Dockerfile` (с предкэшированием `intfloat/multilingual-e5-small`), `docker-compose.yml`, `./run.sh` и `README.md` (запуск 1 командой для жюри).

---

## 6. Обязательный протокол проверки и приёмки (Definition of Done)

> **Выход с кодом 0 не является доказательством готовности.** После реализации необходимо выполнить все команды ниже и **проверить реальный вывод/содержимое файлов/ответов API**.

```bash
# 1. Этап 1: сбор данных и snapshot
python3 -m backend.collectors.sync --days 30 --export-snapshot
python3 -c "import sqlite3; c=sqlite3.connect('data/snapshot/altyn_snapshot.db'); print('news:', c.execute('select count(*) from raw_news').fetchone()[0], 'macro:', c.execute('select indicator, count(*) from macro_series group by indicator').fetchall())"

# 2. Этап 2: валидатор датасета
python3 -m backend.labeling.validator --input data/processed/train_labeled.jsonl

# 3. Этап 3: обучение и независимый экзамен на golden_test
python3 -m backend.ml.train
python3 -m backend.ml.evaluate --golden data/manual/golden_test.jsonl
cat data/processed/metrics_report.json

# 4. Этапы 3-5: юнит-, стресс- и интеграционные тесты
pytest -v tests/

# 5. Этап 5: сборка фронтенда
cd frontend && npm ci && npm run build

# 6. Живая проверка FastAPI + 4 контрольных кейса
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 &
curl -sf http://127.0.0.1:8000/api/health
curl -sf "http://127.0.0.1:8000/api/index?days=30"
curl -sf -X POST http://127.0.0.1:8000/api/evaluate -H "Content-Type: application/json" -d '{"title":"Сборная КР выиграла золото на чемпионате Азии по борьбе","text":"Спортсмен завоевал золотую медаль на международном турнире в Бишкеке.","source":"test","simulate_index":true}'
curl -sf -X POST http://127.0.0.1:8000/api/evaluate -H "Content-Type: application/json" -d '{"title":"Курс доллара в Кыргызстане вырос на 2 процента","text":"Официальный курс доллара США к сому укрепился на фоне внешнего спроса.","source":"test","simulate_index":true}'
curl -sf -X POST http://127.0.0.1:8000/api/evaluate -H "Content-Type: application/json" -d '{"title":"В Таласской области введены веерные отключения электроэнергии","text":"Из-за дефицита мощности в энергосистеме вводятся графики ограничений электроснабжения.","source":"test","simulate_index":true}'
curl -sf -X POST http://127.0.0.1:8000/api/evaluate -H "Content-Type: application/json" -d '{"title":"В Таласской области зафиксировано землетрясение магнитудой 5.2","text":"Сейсмостанция зарегистрировала подземные толчки вблизи горных районов Таласской области.","source":"test","simulate_index":true}'
```

### Обязательные авто-тесты (`tests/`)
1. `test_ontology_rules.py`: «выиграл золото на турнире» → `0`; рост USD → `+`; рост ДТ → `−`; отключение э/э → `<= -4` + `energy_hpp, zif, mine, procurement_logistics`; отсутствие `!`, эмодзи и «Пионерский»/«2700» в объяснениях.
2. `test_dedup.py`: 5 репостов одной новости за 24 ч → ровно 1 кластер, `sources_count == 5`, `1.0 < C_src <= 1.15`.
3. `test_index_math.py`: 1 событие `-5` перекрывает 10 событий `+1`; `Tail-Risk Guard` при активном `-4` за 48 ч удерживает `I(t) <= 0`; точная аддитивная декомпозиция сходится до `1e-6`.
4. `test_autonomy.py`: при отключении LLM (`use_llm=false` / отсутствие `GEMINI_API_KEY`) скоринг и индекс работают без ошибок и `|ΔI| <= 0.5`.
5. `test_api_contract.py`: проверка `/api/health`, `/api/index`, `/api/events`, `/api/evaluate`, `/api/evaluate/batch`, `/api/meta`.
