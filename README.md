# FMLP-Rec на Amazon Toys и Beauty

Учебный проект по последовательным рекомендациям. По истории отзывов модель предсказывает следующий товар. Мы воспроизвели FMLP-Rec и проверили, помогает ли модели информация о датах отзывов и сходстве соседних товаров. Отдельно измерили скорость и качество каузального FFT-фильтра при обучении по всем позициям. Основа реализации — [код авторов FMLP-Rec](https://github.com/Woeee/FMLP-Rec) к [статье Zhou et al., WWW 2022](https://arxiv.org/abs/2202.13556).

## Что получилось

Тестовый MRR на **Toys and Games**, seed 42. Среди 100 кандидатов модель ранжирует следующий товар и 99 фиксированных негативов. При оценке по полному каталогу из выдачи исключаются уже известные товары, целевой товар сохраняется. В обеих колонках использован один и тот же чекпойнт каждой модели.

| Модель | MRR, 100 кандидатов | MRR, весь каталог |
| --- | ---: | ---: |
| FMLP-Rec | 0,30012 | 0,03567 |
| Gap + Decay, 365 дней | 0,30327 | 0,03548 |
| Drift-Adaptive | 0,29947 | 0,03455 |

Среди 100 кандидатов Gap + Decay обошёл FMLP-Rec в двух из трёх запусков с seed 42, 43 и 44. В полном каталоге базовая модель показала больший MRR во всех трёх. Настройка фильтра по сходству эмбеддингов соседних товаров (Drift-Adaptive) также не улучшила MRR.

Каузальный фильтр позволяет предсказывать следующий товар сразу для нескольких позиций одной истории. На Apple M5 Pro среднее время обучения эпохи на Toys сократилось с **7,67 до 1,56 с**, а тестовый MRR среди 100 кандидатов снизился с **0,30012 до 0,29498**. В одном сравнении изменились и свёртка, и способ формирования обучающих примеров.

[Метрики по моделям, датасетам и seed](results/quality.csv) · [Замеры обучения и инференса](results/causal_performance.csv) · [Замеры при разной длине истории](results/scaling.csv) · [Парный бутстрэп для Gap + Decay](results/time_bootstrap.csv) · [Парный бутстрэп для Causal FFT](results/causal_bootstrap.csv) · [Коэффициенты обученного Drift-Adaptive](results/drift_filters.csv)

## Установка и первый запуск

Выполняйте команды из корня репозитория. Нужен Python 3.11 или новее. Для вычислений доступны CPU, CUDA и Apple MPS. По умолчанию программа выбирает доступное устройство.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --data_name Beauty --epochs 1 --validation_only --output_dir output/quickstart
python evaluate.py output/quickstart
```

Последовательности и кандидаты **Beauty** уже лежат в `data/`. Одна эпоха в примере нужна для проверки установки. Скрипт оценки запишет результаты в `output/quickstart/metrics.json`, а ранги отдельных пользователей — в `test_predictions.csv` рядом с ним.

Для **Toys** загрузите последовательности и кандидатов авторов. Ключ `--with-time` также загрузит архив Amazon Reviews 2014 и сопоставит даты с последовательностями по каждому пользователю и товару. Для Beauty даты готовятся отдельной командой.

```bash
python prepare_toys.py --with-time
python prepare_toys.py --dataset Beauty --with-time
```

Для запуска Toys без временных признаков достаточно `python prepare_toys.py`. Если исходный архив отзывов уже скачан, его можно передать как `--reviews /path/to/reviews.json.gz`. Скрипт проверяет контрольные суммы файлов. [Amazon Reviews 2014](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) · [Обработанные наборы авторов](https://drive.google.com/drive/folders/1omfrWZiYwmj3eFpIpb-8O29wbt4SVGzP)

## Как повторить эксперименты

В примере ниже обе модели обучаются до ранней остановки. Лучший чекпойнт выбирается по валидационному MRR среди 100 кандидатов. Затем `evaluate.py` оценивает его на тесте в обоих режимах ранжирования.

```bash
python main.py --data_name Toys_and_Games --seed 42 --validation_only --output_dir output/toys/fmlp
python evaluate.py output/toys/fmlp

python main.py --data_name Toys_and_Games --seed 42 --time_mode gap --decay_half_life_days 365 --validation_only --output_dir output/toys/gap_decay
python evaluate.py output/toys/gap_decay
```

Остальные варианты запускаются той же командой обучения. Для каждого запуска укажите отдельный `--output_dir`. Если в папке уже несколько запусков, передайте в `evaluate.py` путь к нужному файлу `*-validation.json`.

| Вариант | Что добавить к команде обучения |
| --- | --- |
| Gap Add — прибавить эмбеддинг паузы к эмбеддингу товара | `--time_mode gap` |
| Gap Concat — объединить эмбеддинги товара и паузы через линейный слой | `--time_mode gap_concat` |
| Календарная сетка — усреднить эмбеддинги товаров внутри интервала | `--time_mode grid --grid_days 24` |
| Decay — уменьшить вес старых событий | `--decay_half_life_days 365` |
| Drift-Adaptive — настроить фильтр по сходству соседних товаров | `--model_name drift_adaptive` |
| Self-attention в архитектуре FMLP-Rec, обучение по префиксам | `--no_filters` |
| Original SASRec, обучение по всем допустимым позициям | `--model_name sasrec_original` |
| Causal FFT, обучение по всем допустимым позициям | `--model_name causal_fft` |

Чтобы повторить подбор календарного шага (7, 16 и 24 дня) по валидации, выполните `python experiments/grid_search.py`. Для базового ранжирования по популярности на Toys выполните `python popularity_toys.py`. Полный список параметров обучения доступен по `python main.py --help`.

## Данные и протокол

| Amazon Reviews 2014, 5-core | Пользователи | Товары | Взаимодействия |
| --- | ---: | ---: | ---: |
| Toys and Games | 19 412 | 11 924 | 167 597 |
| Beauty | 22 363 | 12 101 | 198 502 |

У каждого пользователя последний отзыв отложен для теста, предпоследний — для валидации. На тесте предпоследний отзыв входит в известную историю. Признаки пауз и давности вычисляются только по видимым событиям. В основных запусках длина входа — до 50 позиций, размер эмбеддинга — 64, число блоков — 2, batch size — 256. Для проверки устойчивости на Toys повторите команды с `--seed 43` и `--seed 44`, сохраняя каждый результат в отдельную папку (в этих запусках верхняя граница — `--epochs 1000`, patience — 10).

## Тесты и замеры скорости

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют обработку пауз и паддинга, расчёт затухания, персонализацию, каузальность и градиенты фильтра. Для отдельного замера производительности на MPS обучите четыре модели Toys с seed 42 и стандартными размерами, задав каждой папку внутри `output/toys/`.

| Папка | Модель |
| --- | --- |
| `fmlp` | FMLP-Rec |
| `no_filters` | FMLP-Rec с `--no_filters` |
| `sasrec` | `--model_name sasrec_original` |
| `causal_fft` | `--model_name causal_fft` |

Команда `python experiments/benchmark.py` запишет в `output/benchmark/` время инференса, число целей по эпохам и замеры прямого и обратного проходов. Опубликованные замеры получены на Apple M5 Pro с PyTorch 2.15 и MPS.

Исходная реализация FMLP-Rec использует код [S3-Rec](https://github.com/RUCAIBox/CIKM2020-S3Rec). Сравнение с Original SASRec опирается на [реализацию Kang и McAuley](https://github.com/kang205/SASRec).
