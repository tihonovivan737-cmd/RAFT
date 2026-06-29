# RAFT

Проект для дообучения и оценки LoRA-адаптера для `Qwen2.5-7B-Instruct` на JSON-датасете в формате question answering с документами и цитированием источников.

## Что есть в проекте

- `RAFT_train.py` - обучение LoRA-адаптера
- `RAFT_Evaluate.py` - оценка модели по метрикам качества ответа и корректности цитирования
- `Train.json` - обучающий датасет
- `Test.json` - тестовый датасет
- `raft/` - сохраненный LoRA-адаптер и чекпоинты
- `results_base.csv`, `results_lora.csv` - примеры сохраненных результатов оценки

## Требования

- Python 3.10+
- NVIDIA GPU с CUDA
- локальная базовая модель в папке `./Qwen2.5-7B-Instruct`
- локальная модель эмбеддингов в папке `./all-MiniLM-L6-v2`

Установка зависимостей:

```powershell
pip install -r requirements.txt
```

Если `torch` ставится отдельно под вашу версию CUDA, сначала установите его своей командой, а затем выполните установку остальных зависимостей.

## Формат данных

Скрипты ожидают JSON-массив объектов со следующими полями:

- `system_prompt`
- `question`
- `documents`
- `answer`
- `cited_docs` - строка с номерами документов через запятую, например `0, 2`

## Обучение

Запуск обучения:

```powershell
python RAFT_train.py
```

Что делает скрипт:

- загружает локальную модель `Qwen2.5-7B-Instruct`
- включает 4-bit квантование через `bitsandbytes`
- берет первые `5000` примеров из `Train.json`
- обучает LoRA-адаптер
- сохраняет результат в папку `./raft`

Основные параметры обучения задаются в начале файла `RAFT_train.py`:

- `MAX_SEQ_LENGTH`
- `BATCH_SIZE`
- `GRAD_ACCUM`
- `EPOCHS`
- `OUTPUT_DIR`

## Оценка

Запуск оценки:

```powershell
python RAFT_Evaluate.py
```

Скрипт оценивает ответы по метрикам:

- `ROUGE-L`
- `BERTScore F1`
- `RAGAS answer_similarity`
- `Citation Accuracy`

Результаты сохраняются в CSV-файл:

- `results_base.csv` или
- `results_lora.csv`

Количество оцениваемых примеров настраивается через `EVAL_SAMPLES` в `RAFT_Evaluate.py`.

## Примечания

- В текущем состоянии `RAFT_Evaluate.py` запускает `run_evaluation(mode=2)`, то есть оценку LoRA-модели.
- Для оценки используются GPU и локальные эмбеддинги `all-MiniLM-L6-v2`.
- Папка `raft/` уже содержит сохраненные адаптеры и промежуточные чекпоинты.
