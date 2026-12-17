# Calllab / speechtotext

Каркас для самостоятельных экспериментов:

- транскрибация (**faster-whisper**)
- диаризация (**pyannote**)
- разбиение по ролям (manager / customer)
- опциональный анализ через Ollama
- FastAPI: файл на вход → JSON на выход

Модели **не хранятся в git** — скачиваются при первом запуске (Whisper + Hugging Face).

## Структура

```
speechtotext/
  app/           # код
  audio/         # тестовый .wav (не коммитится)
  out/           # результаты прогонов
  run.py         # CLI
  requirements.txt
  .env.example
```

## Ubuntu (CPU) — быстрый старт

Подойдёт обычный системный `python3` (3.10–3.13). Отдельный Python 3.11 **не нужен**.

```bash
cd ~/Документы/speechtotext   # или куда склонировали

sudo apt update
sudo apt install -y python3-venv python3-pip python3-dev ffmpeg git

# пересоздать окружение
deactivate 2>/dev/null
rm -rf venv
python3 -m venv venv
source venv/bin/activate

python --version
which pip
# pip должен быть .../speechtotext/venv/bin/pip

pip install -U pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp -n .env.example .env
nano .env
```

В `.env`:

```env
HF_TOKEN=hf_...
HF_HOME=/home/ВАШ_ЮЗЕР/whisper-models
WHISPER_MODEL=small
DEVICE=cpu
COMPUTE_TYPE=int8
LANGUAGE=ru
```

Лицензии Hugging Face (обязательно):

- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

Аудио:

```bash
mkdir -p audio
cp /path/to/audio.wav audio/audio.wav
```

Запуск:

```bash
source venv/bin/activate
python run.py -f audio/audio.wav -m small
```

Сравнение моделей:

```bash
python run.py -f audio/audio.wav --compare small medium
```

## FastAPI

```bash
source venv/bin/activate
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

- Docs: http://127.0.0.1:8000/docs
- `POST /process` + файл
- `GET /jobs/{id}`

## Результаты

`out/<имя_файла>__<модель>/`:

- `transcription.json`
- `diarization.json`
- `conversation.json` / `conversation.txt`
- `roles.json`
- `analysis.json` (если `--analyze`)
- `result.json`

## Замечания

- `SPEAKER_00/01` — анонимные метки; роли в `app/roles.py`
- направление звонка: `--direction inbound|outbound` или по имени файла
- это учебный каркас, не production
