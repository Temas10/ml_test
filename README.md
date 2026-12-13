# Ранжирование объявлений — инструкция по запуску

## Требования

```powershell
pip install pandas numpy lightgbm scikit-learn
```

## Файлы в папке проекта

```
train.csv.gz
test.csv.gz
sample_submission.csv
pack_submission.py
make_baseline.py
make_submission.py
make_catboost.py
make_stack.py
make_torch.py
```

Все команды выполняются из этой папки.

## Порядок запуска

### 1. Бейзлайн

```powershell
python make_baseline.py
```

Выход: `submission.csv`, `submission-top10.txt`. Время: ~1 мин.

### 2. Основная модель

```powershell
python make_submission.py
```

Выход: `submission.csv`, `submission-top10.txt`, `submission_valid.csv`. Время: ~25 мин.

### 3. Тюнинг основной модели

```powershell
python make_submission.py --no-day
python make_submission.py --objective rank_xendcg
python make_submission.py --lr 0.03 --num-leaves 255 --min-data-in-leaf 50
python make_submission.py --lr 0.03 --num-leaves 127 --min-data-in-leaf 100
python make_submission.py --valid-days 3
```

Перед каждым прогоном сохраняйте предыдущий результат — файлы перезаписываются:

```powershell
Copy-Item submission-top10.txt submission-top10_best.txt
Copy-Item submission_valid.csv submission_valid_best.csv
Copy-Item submission.csv submission_best.csv
```

### 4. CatBoost (вторая модель)

```powershell
pip install catboost
python make_catboost.py --iterations 2000
```

Если мало памяти или долго:

```powershell
python make_catboost.py --iterations 2000 --no-text
```

Выход: `submission_catboost.csv`, `submission_catboost_valid.csv`. Время: 1–3 ч.

### 5. Стек LightGBM + CatBoost

```powershell
python make_stack.py `
  --valid submission_valid_best.csv submission_catboost_valid.csv `
  --test  submission_best.csv submission_catboost.csv
```

Печатает подобранные веса, NDCG@10 и сравнение по дням. Пишет итоговый `submission.csv` и `submission-top10.txt`.

### 6. PyTorch-ранкер (опционально)

```powershell
pip install torch
python make_torch.py
```

Выход: `submission_torch.csv`, `submission_torch_valid.csv`. Может использоваться как третий член стека:

```powershell
python make_stack.py `
  --valid submission_valid_best.csv submission_catboost_valid.csv submission_torch_valid.csv `
  --test  submission_best.csv submission_catboost.csv submission_torch.csv
```

### 7. Упаковка (если нужна вручную)

```powershell
python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

## Флаги `make_submission.py`

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--data-dir` | `.` | папка с данными |
| `--valid-days N` | `2` | число последних дней в валидации |
| `--no-text` | выкл. | без TF-IDF |
| `--no-te` | выкл. | без target encoding |
| `--te-alpha A` | `20` | сглаживание TE |
| `--no-day` | выкл. | не использовать `day` |
| `--objective` | `lambdarank` | альтернатива `rank_xendcg` |
| `--lr` | `0.05` | learning rate |
| `--num-leaves` | `127` | листьев в дереве |
| `--min-data-in-leaf` | `100` | мин. в листе |
| `--max-rounds` | `2500` | максимум итераций |
| `--seeds N` | `1` | ансамбль сидов |
| `--seed` | `42` | seed |

Аналогичные флаги у `make_catboost.py` и `make_torch.py` (`--help`).

## Что смотреть в логе

```
train: 3,241,272 строк, 95,040 выдач; target>0: 0.0193, контакт: 0.0005
split: train <день 3 / valid дни [3, 4]
NDCG@10 valid: модель 0.2667 | бейзлайн pctr 0.2628 | итераций 114
  день 3: модель 0.2652 | pctr 0.2621
  день 4: модель 0.2681 | pctr 0.2636
```

## Диагностика

| Ошибка | Решение |
|---|---|
| `fingerprint не совпадает` | другой `test.csv.gz`, проверьте файл |
| `MemoryError` на TF-IDF | запуск с `--no-text` |
| `FileExistsError` при упаковке | удалить старый `submission-top10.txt` |
| `ImportError: lightgbm` | `pip install lightgbm` |
| `ImportError: sklearn` | `pip install scikit-learn` |
| `ImportError: catboost` | `pip install catboost` |
| `ImportError: torch` | `pip install torch` |