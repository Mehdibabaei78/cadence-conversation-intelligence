<div align="center">

# 🎙️ Cadence — Conversation Intelligence Studio

**End-to-End 5-Stage Conversation Intelligence Platform Built on the AMI Meeting Corpus**  
*GPU Transcription · Neural Speaker Diarization · Structured LLM Intelligence · Real-time WebSocket Streaming · Neural Text-to-Speech*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![AMI Corpus](https://img.shields.io/badge/Dataset-AMI%20Meeting%20Corpus-1D4ED8?style=flat-square)](https://huggingface.co/datasets/edinburghcstr/ami)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[**🇬🇧 English Documentation**](#english-documentation) · [**🇮🇷 مستندات کامل فارسی**](#persian-documentation)

</div>

---

<a id="english-documentation"></a>

## 🇬🇧 English Documentation

**Cadence** is a full-stack, bilingual (**English / Persian RTL**) Conversation Intelligence Studio powered by the **AMI Meeting Corpus** and a **Multi-Source Audio Library**. It turns raw meeting audio or live microphone streams into speaker-diarized transcripts, Pydantic-validated structured intelligence (summaries, topic chapters, decisions, prioritized action items, open questions), quantitative ASR/diarization benchmarks (**WER / CER / DER / RTF**), and synthesized voice briefings.

### ✨ Key Capabilities (All 5 Pipeline Stages)

| Stage | Capability | Engine & Implementation |
| --- | --- | --- |
| **1. Transcription (ASR)** | GPU-accelerated speech recognition with Silero VAD & word-level timestamps | [`faster-whisper`](backend/app/services/transcription.py) (`ctranslate2` CUDA `float16` / CPU `int8`) |
| **2. Speaker Diarization** | Zero-gate neural segmentation + speaker embedding clustering + word alignment + speaker analytics | [`sherpa-onnx`](backend/app/services/diarization.py) (Pyannote 3.0 ONNX + WeSpeaker CAM++) + optional `pyannote.audio` |
| **3. Structured Output** | Strict Pydantic v2 schema: executive summary, topic chapters, decisions, action items, open questions, speaker profiles & TTS script | [`structured_output.py`](backend/app/services/structured_output.py) (`OpenAI-compatible` router, local `Qwen2.5`, or bilingual offline extractive NLP) |
| **4. Real-time Processing** | Full-duplex WebSocket streaming for live microphone & real-time audio simulation with `LocalAgreement-2` & online speaker clustering | [`realtime_engine.py`](backend/app/services/realtime_engine.py) (`WS /ws/realtime`) |
| **5. Text-to-Speech (TTS)** | Executive audio briefings, multi-speaker dialogue replays (distinct voice per speaker), and custom EN/FA synthesis | [`tts_engine.py`](backend/app/services/tts_engine.py) (`edge-tts` EN/FA, local `sherpa-onnx` Kokoro, offline SAPI5 fallback) |
| **+ Audio Library & Eval** | Streaming loader for 6 HuggingFace datasets (`AMI IHM`, `AMI SDM`, `Common Voice FA`, `Earnings-22`, `LibriSpeech`, `MINDS-14`), built-in demos, URL import, and WER/CER/DER benchmarking | [`audio_library.py`](backend/app/services/audio_library.py) & [`evaluation.py`](backend/app/services/evaluation.py) |

---

### 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph Client["React 19 + TypeScript Studio (English LTR / Persian RTL)"]
        UI_WS["Meeting Workspace\n(SpeakerTape + 4-Tab Inspector + Add Audio Modal)"]
        UI_LIB["Multi-Source Audio Library & Benchmark Lab\n(6 Datasets + Instant Demos + WER/DER)"]
        UI_RT["Real-time Studio\n(Live Microphone + Stream Simulator)"]
        UI_TTS["Voice & TTS Studio\n(Executive Briefing + Multi-Speaker Replay)"]
    end

    subgraph API["FastAPI Backend (Python 3.12 + Async SQLite)"]
        REST["REST API (/api/v1/*)"]
        WS["WebSocket (/ws/realtime)"]
        JOBS["Async Pipeline Runner"]
        DB[("SQLite + Media Store")]
    end

    subgraph Engine["5-Stage AI & Audio Engine"]
        S1["1. faster-whisper (CUDA)"]
        S2["2. sherpa-onnx Diarizer + Word Alignment"]
        S3["3. Structured Intelligence (OpenAI-compat / Local / Extractive)"]
        S4["4. Streaming VAD + LocalAgreement-2 + Speaker Centroids"]
        S5["5. edge-tts (EN/FA) / Kokoro ONNX / SAPI5"]
    end

    UI_WS & UI_LIB & UI_TTS --> REST
    UI_RT <--> WS
    REST --> JOBS --> S1 --> S2 --> S3 --> S5
    WS <--> S4
    JOBS & S4 --> DB
```

---

### 🖥️ User Interface Guide (Step-by-Step)

#### 1. Meeting Workspace & Multi-Track `SpeakerTape`
The **Workspace** is your main hub for analyzing recordings:
1. Click **`+ Add Audio`** in the top-left panel to **upload a local audio/video file**, pick from **ready-to-test cached samples**, or paste a **direct audio URL**.
2. Track execution progress across the 4 visual pipeline steps (**Transcription → Diarization → Structured Output → Audio Briefing**).
3. Scrub anywhere on the color-coded **`SpeakerTape`** waveform & per-speaker lanes — clicking any timestamp in the Action Items, Decisions, Topic Chapters, or Transcript immediately jumps playback to that exact second.
4. Click **`Export ▾`** to download **JSON**, **Markdown**, **SRT**, **VTT**, or **Action Items CSV**.

![Cadence Meeting Workspace Overview](docs/screenshots/workspace-overview.png)

> **Full Persian RTL Support:** Toggle **English / فارسی** in the sidebar at any time. All labels, directionality (`RTL`/`LTR`), and even Persian summaries & action items adapt cleanly.

![Cadence Persian RTL Workspace](docs/screenshots/workspace-persian-rtl.png)

#### 2. Diarized Transcript & Inline Speaker Renaming
Switch to the **Transcript** tab to search across spoken turns, filter by speaker, click any utterance to seek audio, or click the pencil icon on any speaker badge (e.g., `SPEAKER_00`) to rename them globally (e.g., `Project Manager`).

![Cadence Diarized Transcript](docs/screenshots/workspace-transcript.png)

#### 3. Multi-Source Audio Library & Benchmark Lab
Open **Audio Library** from the navigation rail to explore and test diverse speech domains beyond AMI:
- **Instant Multi-Speaker Demos:** Generate crisp 2-speaker Persian or English conversations in one click.
- **6 Online HuggingFace Datasets:** Stream `AMI (IHM)`, `AMI (SDM far-field)`, `Common Voice Persian (FA)`, `Earnings-22 Financial Calls`, `LibriSpeech`, and `MINDS-14 Support Calls` without downloading gigabytes of raw archives.
- **Evaluate Accuracy:** Click **Analyze in Workspace** to inspect the full 5-stage output, or **Run WER/DER Benchmark** to measure Word Error Rate, Character Error Rate, Diarization Error Rate (0.25s collar), and Real-Time Factor.

![Cadence Multi-Source Audio Library](docs/screenshots/audio-library.png)

#### 4. Real-time Conversation Intelligence Studio
Open **Real-time Studio** to run Stage 4 live over WebSocket (`/ws/realtime`):
- Choose **Live Stream Simulator** (replay any library sample at `1x`, `2x`, or `4x` speed) or **Live Microphone**.
- Watch tentative captions stabilize into committed speaker-attributed segments alongside live speaker talk-time bars and rolling intelligence updates.
- Click **Stop & Save Session** to persist the recorded live session directly into your Workspace.

![Cadence Real-time Studio](docs/screenshots/realtime-studio.png)

#### 5. Voice & Text-to-Speech Studio (Stage 5)
Open **Voice & TTS** to turn insights into audio:
- **Executive Briefing:** Converts the Stage 3 `briefing_script` into a spoken executive recap.
- **Multi-Speaker Replay:** Assigns distinct voices to each speaker and stitches turns into a playable dialogue.
- **Custom TTS:** Synthesize arbitrary English or **Persian (`fa-IR-DilaraNeural` / `fa-IR-FaridNeural`)** scripts with adjustable speed (`0.7x–1.4x`).

![Cadence Voice and TTS Studio](docs/screenshots/tts-studio.png)

---

### 📊 Measured AMI Meeting Corpus Benchmarks

Evaluated on real AMI Meeting Corpus `ihm/test` multi-speaker clips using `faster-whisper` (`base`, CUDA `float16` on NVIDIA GeForce RTX 4070 Laptop GPU) and `sherpa-onnx` (`sherpa-onnx-pyannote-segmentation-3-0` + `wespeaker_en_voxceleb_CAM++_LM.onnx`, 0.25s forgiveness collar):

| AMI Meeting ID | Duration | Speakers | WER | CER | DER (Collar 0.25s) | Miss / FA / Confusion | Speed (RTF) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `EN2002a` | 49.1s | 4 (`FEO070`, `FEO072`, `MEE071`, `MEE073`) | **37.8%** | 29.8% | **38.6%** | 17.2% / 6.2% / 15.1% | **0.381x** (`0.159x` warm) |
| `EN2002c` | 55.8s | 3 (`FEO072`, `MEE071`, `MEE073`) | **29.4%** | 22.5% | **32.9%** | 17.4% / 4.8% / 10.7% | **0.166x** |

---

### 🚀 Quickstart & Installation

#### Prerequisites
- **Python 3.12+**
- **Node.js 20+** and `npm`
- **FFmpeg** installed and available on system `PATH`
- *(Optional)* NVIDIA GPU with CUDA 12 for accelerated `faster-whisper` inference (automatically falls back to CPU `int8` if no GPU is present)

#### Option 1 — Automated Windows PowerShell Setup
```powershell
git clone https://github.com/<your-username>/cadence-conversation-intelligence.git
cd cadence-conversation-intelligence

# 1. Create Python .venv, install dependencies, preload ONNX models & install frontend packages
.\scripts\setup_env.ps1

# 2. Download real AMI Meeting Corpus clips for testing
.\backend\.venv\Scripts\python backend\cli.py download-ami --count 2 --clip-seconds 60

# 3. Launch both FastAPI backend (:8000) and React studio (:5173)
.\scripts\start_dev.ps1
```
Open **http://localhost:5173** in your browser (API Swagger docs at **http://127.0.0.1:8000/docs**).

#### Option 2 — Manual Setup (Windows / Linux / macOS)
```bash
# Backend
python -m venv backend/.venv
# Windows: backend\.venv\Scripts\activate  |  Linux/macOS: source backend/.venv/bin/activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
python backend/cli.py preload-models
python backend/cli.py serve --host 127.0.0.1 --port 8000

# Frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

#### Option 3 — Docker Compose
```bash
docker compose up --build
```

---

### ⚙️ Configuration (`.env` & Settings UI)

Copy `backend/.env.example` to `backend/.env` or configure everything live inside the **Settings** modal (`⚙`) in the UI:

```env
CADENCE_DEVICE=auto                 # auto | cuda | cpu
CADENCE_WHISPER_MODEL=base          # tiny | base | small | medium | large-v3-turbo
CADENCE_DIARIZER=sherpa             # sherpa | pyannote | acoustic_fallback

# Stage 3 Structured Output LLM
CADENCE_LLM_PROVIDER=auto           # auto | extractive | local_llm | openai_compatible
CADENCE_OPENAI_BASE_URL=https://api.openai.com/v1
CADENCE_OPENAI_API_KEY=             # Any OpenAI-compatible router (OpenAI, Gemini, OpenRouter, Verboo, Ollama)
CADENCE_OPENAI_MODEL=gpt-4o-mini

# Optional HuggingFace token (only required if switching diarizer to pyannote.audio)
CADENCE_HF_TOKEN=

# Stage 5 TTS
CADENCE_TTS_ENGINE=kokoro           # kokoro | edge
```

> **Note on Security:** `backend/.env`, `data/settings.json`, `data/*.db`, and cached audio datasets are excluded via `.gitignore` so personal API keys and local artifacts are never committed to Git.

---

### 🛠️ CLI & API Reference

```powershell
# Preload ONNX diarization models
.\backend\.venv\Scripts\python backend\cli.py preload-models

# Stream & cache AMI Meeting Corpus recordings
.\backend\.venv\Scripts\python backend\cli.py download-ami --count 2 --subset ihm --clip-seconds 60

# Run full 5-stage pipeline on a local audio/video file
.\backend\.venv\Scripts\python backend\cli.py analyze path\to\meeting.wav

# Benchmark Stage 1 & 2 on cached AMI clips
.\backend\.venv\Scripts\python backend\cli.py benchmark --whisper-model base --diarizer sherpa

# Synthesize speech from text
.\backend\.venv\Scripts\python backend\cli.py tts "Meeting briefing complete."
```

<details>
<summary><b>Key REST & WebSocket Endpoints</b></summary>

- `GET /api/v1/system/health` · `GET/PUT /api/v1/system/settings` · `GET /api/v1/system/llm/models` · `POST /api/v1/system/llm/test`
- `GET /api/v1/meetings` · `POST /api/v1/meetings/upload` · `GET /api/v1/meetings/{id}` · `POST /api/v1/meetings/{id}/run` · `PATCH /api/v1/meetings/{id}/speakers` · `GET /api/v1/meetings/{id}/export/{json|markdown|srt|vtt|csv}`
- `GET /api/v1/library/sources` · `GET /api/v1/library/samples` · `POST /api/v1/library/fetch` · `POST /api/v1/library/generate-demo` · `POST /api/v1/library/import/{sample_id}` · `POST /api/v1/library/import-url` · `POST /api/v1/library/benchmark/{sample_id}`
- `GET /api/v1/tts/voices` · `POST /api/v1/tts/briefing/{meeting_id}` · `POST /api/v1/tts/dialogue/{meeting_id}` · `POST /api/v1/tts/synthesize`
- `WS /ws/realtime` (Full-duplex streaming audio & JSON events)

</details>

---

### 🧪 Verification & Project Structure

```powershell
# Backend tests (12 passed)
.\backend\.venv\Scripts\pytest backend\tests -v

# Frontend TypeScript & Vite production build
cd frontend
npm run build
```

<details>
<summary><b>Repository Layout</b></summary>

```text
Conversation Intelligence/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (meetings, library, ami, tts, realtime, system)
│   │   ├── schemas/        # Strict Pydantic v2 schemas
│   │   ├── services/       # ASR, Diarization, Structured Output, Real-time, TTS, Library, Eval
│   │   ├── config.py       # Settings & persisted runtime preferences
│   │   ├── database.py     # Async SQLAlchemy + SQLite models
│   │   └── main.py         # FastAPI entrypoint + static media mounts
│   ├── tests/              # 7 pytest suites (12 automated tests)
│   ├── cli.py              # Typer + Rich CLI
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/     # Workspace, SpeakerTape, AddAudioModal, AudioLibraryView, RealtimeStudio, TtsStudio, SettingsModal
│       ├── i18n/           # Bilingual EN / FA RTL translations
│       └── lib/api.ts      # Typed REST client
├── docs/screenshots/       # Real UI screenshots for documentation
├── scripts/                # setup_env.ps1 & start_dev.ps1
├── Dockerfile.backend
├── Dockerfile.frontend
└── docker-compose.yml
```

</details>

---
---

<a id="persian-documentation"></a>

<div dir="rtl">

## 🇮🇷 مستندات کامل فارسی (راهنمای اجرا و استفاده)

**کیدنس (Cadence)** یک پلتفرم کامل و حرفه‌ای **هوشمندی مکالمه (Conversation Intelligence)** است که بر پایه دیتاست **AMI Meeting Corpus** و چندین منبع صوتی متنوع ساخته شده و هر ۵ مرحله پردازش مکالمه را از صفر تا صد در یک محیط وب دوزبانه (**فارسی راست‌به‌چپ / انگلیسی**) و API و CLI ارائه می‌دهد.

### ✨ ۵ مرحله اصلی پروژه

1. **گفتار به متن (Transcription / ASR):** تبدیل دقیق گفتار به متن همراه با زمان‌بندی سطح کلمه و حذف سکوت (Silero VAD) با `faster-whisper` روی کارت گرافیک CUDA یا CPU.
2. **تشخیص گوینده (Speaker Diarization):** جداسازی خودکار گویندگان با مدل عصبی آفلاین `sherpa-onnx` (Pyannote 3.0 + WeSpeaker CAM++)، نگاشت هر کلمه به گوینده، تغییر نام گویندگان و محاسبه آمار دقیق مکالمه (سهم صحبت، تعداد نوبت و سرعت کلام).
3. **خروجی ساختاریافته (Structured Output):** استخراج خلاصه مدیریتی، فصل‌های موضوعی زمان‌دار، تصمیمات، اقدامات و وظایف (Action Items با اولویت و زمان)، سوالات باز و اسکریپت خلاصه صوتی با اعتبارسنجی دقیق Pydantic v2 — قابل اجرا با **مدل‌های API (مثل OpenAI، Gemini، Verboo، Ollama)**، **مدل محلی Qwen2.5** یا **تحلیلگر آفلاین دوزبانه (فارسی/انگلیسی)**.
4. **پردازش زنده (Real-time Processing):** استریم زنده از طریق WebSocket برای **میکروفون زنده** یا **شبیه‌ساز پخش زنده فایل‌های کتابخانه** با نمایش آنی متن و خوشه‌بندی آنلاین گویندگان و ذخیره مستقیم در میز کار.
5. **تبدیل متن به صدا (Text-to-Speech):** تولید خلاصه صوتی مدیریتی، بازپخش گفت‌وگوی چندگوینده‌ای و تبدیل متن دلخواه به صوت با پشتیبانی از صداهای **فارسی (`fa-IR-DilaraNeural` / `fa-IR-FaridNeural`)** و **انگلیسی**.

---

### 🖥️ آموزش گام‌به‌گام استفاده از محیط کاربری

#### گام ۱ — میز کار و خط‌زمان صوتی (`Workspace`)
در نمای **«میز کار»**:
- روی دکمه آبی **«+ افزودن صدا»** بزنید تا از ۳ روش مختلف صدا وارد کنید:
  1. **آپلود فایل:** انتخاب فایل صوتی یا ویدیویی از سیستم (`WAV`, `MP3`, `M4A`, `OGG`, `MP4`) همراه با انتخاب زبان (`تشخیص خودکار`، `فارسی` یا `انگلیسی`).
  2. **صداهای آماده:** انتخاب مستقیم از فایل‌های کش‌شده کتابخانه (AMI، فارسی، مالی و...).
  3. **لینک مستقیم (URL):** وارد کردن لینک مستقیم یک فایل صوتی اینترنتی.
- پس از تحلیل، در نوار **`SpeakerTape`** می‌توانید موج صوتی و نوار رنگی هر گوینده را ببینید و با کلیک روی هر نقطه به همان ثانیه بروید.
- در پایین صفحه ۴ تب تمیز برای بررسی نتیجه دارید: **«خلاصه و هوشمندی»**، **«متن مکالمه»**، **«تحلیل گویندگان»** و **«خلاصه صوتی (TTS)»**.
- از منوی **«دانلود خروجی ▾»** می‌توانید خروجی‌های `JSON`، `Markdown`، `SRT`، `VTT` و `CSV` را دانلود کنید.

![نمای فارسی راست‌به‌چپ میز کار کیدنس](docs/screenshots/workspace-persian-rtl.png)

#### گام ۲ — بررسی و ویرایش متن تفکیک‌شده گویندگان
در تب **«متن مکالمه»** می‌توانید در صحبت‌ها جستجو کنید، فیلتر بر اساس یک گوینده خاص بزنید، روی هر جمله کلیک کنید تا صوت دقیقاً از همان لحظه پخش شود، یا با آیکون مداد کنار نام گوینده (مثلاً `SPEAKER_00`) نام واقعی او را ثبت کنید.

![متن تفکیک‌شده گویندگان](docs/screenshots/workspace-transcript.png)

#### گام ۳ — کتابخانه صداها و آزمایشگاه بنچمارک (`Audio Library`)
در بخش **«کتابخانه صداها»** منابع متنوعی برای تست در اختیار دارید:
- **دموهای آماده چندگوینده‌ای:** با یک کلیک مکالمه دوگوینده‌ای فارسی یا انگلیسی بسازید و تست کنید.
- **۶ دیتاست واقعی از HuggingFace:** دریافت مستقیم نمونه از `AMI (IHM)`، `AMI (SDM)`، `Common Voice فارسی`، `تماس‌های مالی Earnings-22`، `LibriSpeech` و `تماس‌های پشتیبانی MINDS-14`.
- با دکمه **«تحلیل در میز کار»** صوت را کامل تحلیل کنید و با **«تست دقت WER/DER»** خطای گفتار به متن (`WER` / `CER`) و خطای تشخیص گوینده (`DER`) را به‌صورت عددی بسنجید.

![کتابخانه منابع صوتی و آزمایشگاه بنچمارک](docs/screenshots/audio-library.png)

#### گام ۴ — پردازش زنده (`Real-time Studio`)
در بخش **«پردازش زنده»** می‌توانید بین **«شبیه‌ساز استریم زنده»** (انتخاب هر نمونه از کتابخانه با سرعت `1x`، `2x` یا `4x`) و **«میکروفون زنده»** جابه‌جا شوید. جملات به‌صورت زنده روی صفحه ظاهر می‌شوند، سهم صحبت هر گوینده لحظه‌ای به‌روز می‌شود و در پایان با **«توقف و ذخیره جلسه»** کل جلسه در میز کار ذخیره می‌گردد.

![استودیو پردازش زنده](docs/screenshots/realtime-studio.png)

#### گام ۵ — استودیو تبدیل متن به صدا (`Voice & TTS`)
در بخش **«تبدیل به صدا»** می‌توانید از ۳ حالت استفاده کنید:
- **خلاصه صوتی جلسه:** تبدیل خلاصه استخراج‌شده به فایل صوتی آماده پخش.
- **بازپخش چندگوینده‌ای:** اختصاص صدای متفاوت به هر گوینده و ساخت فایل صوتی گفت‌وگو.
- **متن دلخواه:** تبدیل هر متن فارسی یا انگلیسی به صوت با تنظیم سرعت (`0.7x` تا `1.4x`).

![استودیو تبدیل متن به صدا](docs/screenshots/tts-studio.png)

---

### 🚀 راهنمای نصب و اجرا

#### ۱. پیش‌نیازها
- **Python 3.12+** و **Node.js 20+**
- نصب بودن **FFmpeg** در PATH سیستم

#### ۲. نصب و اجرا در ویندوز (یک دستور)
```powershell
# ۱. نصب محیط پایتون، کتابخانه‌ها، مدل‌های ONNX و پکیج‌های فرانت‌اند
.\scripts\setup_env.ps1

# ۲. دانلود نمونه جلسات دیتاست AMI (اختیاری)
.\backend\.venv\Scripts\python backend\cli.py download-ami --count 2 --clip-seconds 60

# ۳. اجرای هم‌زمان بک‌اند (پورت 8000) و رابط کاربری (پورت 5173)
.\scripts\start_dev.ps1
```
سپس مرورگر را روی **http://localhost:5173** باز کنید.

#### ۳. تنظیم مدل زبانی (LLM API) از داخل محیط کاربری
از آیکون چرخ‌دنده (**تنظیمات ⚙**) در پایین منوی کناری می‌توانید بدون دست زدن به کد:
- مدل Whisper (`tiny` / `base` / `small` / `medium` / `large-v3-turbo`) را انتخاب کنید.
- ارائه‌دهنده Stage 3 را روی `OpenAI / Gemini / Ollama API` بگذارید، `Base URL` و `API Key` و نام مدل دلخواه خود را وارد کنید و با دکمه‌های **Fetch Models** و **تست اتصال LLM** از برقراری اتصال مطمئن شوید.

---

### 🧪 اجرای تست‌های خودکار
```powershell
# تست‌های بک‌اند (۱۲ تست موفق)
.\backend\.venv\Scripts\pytest backend\tests -v

# بیلد نسخه نهایی فرانت‌اند
cd frontend
npm run build
```

</div>
