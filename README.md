# Calllab

Каркас для самостоятельных экспериментов:

- транскрибация (WhisperX)
- диаризация (pyannote через WhisperX)
- разбиение по ролям (manager / customer)
- опциональный анализ через Ollama
- FastAPI: файл на вход → JSON на выход

Модели **не хранятся в git** — скачиваются с Hugging Face при первом запуске.

## Структура

```
calllab/
  app/           # код
  audio/         # положите сюда тестовый .wav (не коммитится)
  out/           # результаты прогонов
  run.py         # CLI
  requirements.txt
  .env.example
```

## 1. GitHub

```bash
cd calllab
cp .env.example .env
# в .env пропишите HF_TOKEN и HF_HOME

git add .
git commit -m "Initial calllab scaffold"
git branch -M main
git remote add origin https://github.com/<YOU>/calllab.git
git push -u origin main
```

Не коммитьте `.env` и аудиозаписи с персональными данными.

## 2. Ubuntu (CPU)

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip ffmpeg git

git clone https://github.com/<YOU>/calllab.git
cd calllab

python3 -m venv venv
source venv/bin/activate
pip install -U pip

# CPU-сборка torch (важно без GPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env
nano .env
```

В `.env`:

```env
HF_TOKEN=hf_...
HF_HOME=/home/<YOU>/whisperx-models
WHISPER_MODEL=small
DEVICE=cpu
COMPUTE_TYPE=int8
```

На Hugging Face примите лицензии:

- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

Положите тестовый файл:

```bash
mkdir -p audio
cp /path/to/call.wav audio/
```

## 3. CLI

Один прогон:

```bash
source venv/bin/activate
python run.py -f audio/call.wav -m small
```

Сравнение моделей на одном файле:

```bash
python run.py -f audio/call.wav --compare small medium large-v3
```

С анализом Ollama (нужен установленный Ollama + модель):

```bash
python run.py -f audio/call.wav -m small --analyze
```

Результаты: `out/<имя_файла>__<модель>/`

- `transcription.json`
- `diarization.json`
- `conversation.json` / `conversation.txt`
- `roles.json`
- `analysis.json` (если `--analyze`)
- `result.json`

## 4. FastAPI

```bash
source venv/bin/activate
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Документация: http://127.0.0.1:8000/docs

Пример:

```bash
curl -F "file=@audio/call.wav" -F "model=small" -F "analyze=false" \
  http://127.0.0.1:8000/process

curl http://127.0.0.1:8000/jobs/<job_id>
```

## Что сравнивать

| Модель | Время | Качество текста | Спикеры | Роли |
|--------|-------|-----------------|---------|------|
| small | | | | |
| medium | | | | |
| large-v3 | | | | |

На CPU начинайте с `small` / `medium`. `large-v3` будет заметно дольше.

## Замечания

- `SPEAKER_00/01` — анонимные метки; роли назначает эвристика в `app/roles.py`
- для звонков Битрикс направление можно передать `--direction inbound|outbound` или оставить автоопределение по имени файла
- это учебный каркас, не production
