# Курсовая работа V26: классификация Fashion-MNIST с помощью LSTM

Курсовая по дисциплине «Методы искусственного интеллекта в управлении и обработке информации».

**Вариант:** V26 — LSTM, датасет Fashion-MNIST (D8), 10 классов.
**Итоговая модель:** 2-слойный LSTM (hidden_size=256), Linear(256→10), dropout=0.0, batch_size=32.
**Результаты (3 seed):** test accuracy 0.9028 ± 0.0035, macro-F1 0.9027 ± 0.0029; лучший seed 64 — test_acc 0.9031, test_f1 0.9028.

## Структура
- `src/` — скрипты (подготовка данных, модель, обучение, Optuna, benchmark)
- `results/` — метрики, графики, `summary.json`, итоговая модель `results/final/final_model.pth`

## Запуск
```bash
pip install -r requirements.txt
python src/prepare_data.py      # скачать и верифицировать D8
python src/train_final.py       # финальное обучение (3 seed) + оценка на test
python src/benchmark.py         # замеры 25/50/100% train

## Данные
Используется датасет Fashion-MNIST (D8):
- Xiao H., Rasul K., Vollgraf R. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms, 2017.
- Источник: https://github.com/zalandoresearch/fashion-mnist
- Лицензия: MIT (сохранено уведомление об авторстве Zalando Research).
- Данные не входят в репозиторий и загружаются скриптом `src/prepare_data.py` с проверкой MD5.