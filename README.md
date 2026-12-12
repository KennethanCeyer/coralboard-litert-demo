<h1 align="center">Coralboard | Edge Device Serving on LiteRT</h1>

<p align="center">
  <img width="320" src="./assets/coralboard.png" alt="Synaptics Coralboard SL2619" />
</p>

<p align="center">
  Fully offline, multimodal Edge AI demo running inside <strong>2 GB RAM</strong> on the <strong>Synaptics Coralboard SL2619</strong><br/>
  <code>LiteRT</code> + <code>Torq (Coral) NPU</code> Vision · <code>SenseVoice</code> Speech Recognition · <code>Gemma 3 270M</code> Edge LLM · Sensor HAT I/O
</p>

<p align="center">
  <a href="https://youtube.com/shorts/r1NrjeQpde0">Live Demo Video</a> ·
  <a href="https://developer.synaptics.com/coral/">Coralboard Docs</a> ·
  <a href="https://ai.google.dev/edge/litert">LiteRT Docs</a> ·
  <a href="https://synaptics-torq.github.io/">Torq Compiler</a> ·
  <a href="https://huggingface.co/google/gemma-3-270m-it">Gemma 3 270M</a>
</p>

---

## Live Demo

Watch the Coralboard SL2619 running hand-gesture recognition on the Torq NPU alongside Korean voice commands, arithmetic/word counting, and Gemma 3 270M sentiment analysis — all offline with physical RGB LED and buzzer feedback:

<p align="center">
  <a href="https://youtube.com/shorts/r1NrjeQpde0">
    <img width="420" src="https://img.youtube.com/vi/r1NrjeQpde0/hqdefault.jpg" alt="Watch the Coralboard SL2619 Live Edge AI Demo on YouTube Shorts" />
  </a>
  <br/>
  <sub>Click to watch on YouTube Shorts: <a href="https://youtube.com/shorts/r1NrjeQpde0">https://youtube.com/shorts/r1NrjeQpde0</a></sub>
</p>

### Live Web Dashboard (`http://127.0.0.1:8090`)

Every Coralboard serves a zero-dependency, offline web dashboard directly from [app/dashboard.py](./app/dashboard.py) with live OV5647 video + vector hand landmarks, a 90-second min–max latency range chart, live NPU vs. CPU switching, real-time **Gemma 3 270M** token streaming (`TTFT`, `tok/s`, and token chips), Sensor HAT RGB LED/buzzer controls, and automatic reconnection over USB-C via [`./connect_dashboard.sh`](./connect_dashboard.sh):

<p align="center">
  <img width="840" src="./assets/dashboard_demo.png" alt="Coralboard SL2619 Live Web Dashboard showing OV5647 feed, range chart, Gemma 3 270M token streaming, and Sensor HAT I/O" />
</p>

---

## What Is This Project? (Start Here)

If you are new to embedded AI or have never seen a **Coralboard** before, here is the short version:

- **What is the Coralboard SL2619?**
  The [Synaptics Coralboard SL2619](https://developer.synaptics.com/coral/) (Google I/O Limited Edition, manufactured by [Grinn](https://developer.grinn-global.com/)) is a credit-card-sized Linux single-board computer with **2 GB RAM** and a built-in **1 TOPS Coral NPU** (powered by Synaptics [Astra SL2619](https://developer.synaptics.com/astra/sl2610) and the open-source [Torq](https://synaptics-torq.github.io/) AI stack). Unlike cloud AI demos, every model in this repository runs **100% on-device** with zero internet connection.
- **What is LiteRT?**
  [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite) is Google's lightweight runtime for on-device ML. Here, quantized INT8 `.tflite` vision models are compiled through MLIR/[IREE](https://iree.dev/) using [`torq-compiler`](https://github.com/synaptics-torq/torq-compiler) into `.vmfb` binaries that execute directly on the Coral NPU in **~1.3 ms per frame**.
- **What does the demo actually do?**
  Once powered on, the board boots straight into an always-on multimodal assistant that combines **camera vision**, **wake-word speech recognition**, **on-device LLM routing**, **physical LED/buzzer output**, and a **live browser dashboard**:

| Try This on the Board | What Runs On-Device | Physical & Dashboard Response |
| :--- | :--- | :--- |
| Show **Rock / Paper / Scissors** above the camera | `rps_int8_npu.vmfb` on **Torq NPU** (`~1.4 ms`) + inscribed-palm hand landmarks | **Red** (Rock), **Green** (Paper), **Blue** (Scissors) + live SVG hand keypoints *(optional buzzer)* |
| Say **"Hey Coral"** → *"What is 2 plus 3?"* | `kws2025` → `Silero VAD` → `SenseVoice-Small` → Math Parser / **Gemma 3 270M** | Computes `2 + 3 = 5` → **Yellow LED** pulses and **buzzer beeps 5 times** |
| Say **"Hey Coral"** → *"I like strawberry milk and strawberry cake"* → *"How many times did I say strawberry?"* | `SenseVoice-Small` → Deterministic Word-Count Router | Counts exact occurrences (`2`) → **Magenta LED** + **2 buzzer beeps** |
| Say **"Hey Coral"** → *"I feel really great today!"* | `SenseVoice-Small` → **Gemma 3 270M** (`llama.cpp` + GBNF grammar) | Classifies sentiment in `~1.0 s` → **Green** (Positive), **Red** (Negative), or **Blue** (Neutral) |
| Press the **User Button** on the board | `gpio-keys` (`/dev/input/event0`) | **Short press**: toggle Torq NPU ↔ Cortex-A55 CPU live; **Long press**: mute/unmute buzzer |

---

## System Architecture

Running real-time 60 fps vision, continuous wake-word audio, speech-to-text, and a 270M-parameter LLM simultaneously inside **2 GB of DDR4 RAM** requires splitting workloads by compute profile:

- **Torq NPU (always-on vision):** High-frequency INT8 CNNs (`rps_int8_npu.vmfb`, `mbv2_v151_npu.vmfb`) run on the dedicated NPU so the dual-core CPU stays free for audio, networking, and web streaming.
- **Cortex-A55 CPU (on-demand voice & LLM):** Wake-word detection (`kws2025`) and `Silero VAD` stream lightweight audio chunks continuously, while `SenseVoice-Small` (STT) and `Gemma 3 270M` (`llama-server`) activate only after `"Hey Coral"` is heard. During transcription, the vision loop briefly yields CPU so voice latency stays under ~2 seconds.

```mermaid
flowchart LR
  subgraph Sensors["Board & Sensor HAT Inputs"]
    CAM["OV5647 CSI Camera\n640x480 NV12 @ 60fps"]
    MIC["Dual PDM Mics\nALSA hw:0,0 @ 16kHz"]
    BTN["User Button\n/dev/input/event0"]
  end

  subgraph NPU["Torq / Coral NPU (1 TOPS INT8)"]
    VIS["LiteRT -> MLIR -> .vmfb\nRPS Gesture (1.4ms)\nMobileNetV2 (7.5ms)"]
  end

  subgraph CPU["Dual Arm Cortex-A55 @ 2.0 GHz"]
    KWS["Hey Coral KWS\n+ Silero VAD"]
    STT["SenseVoice-Small INT8\nKorean / English STT"]
    LLM["Edge Router +\nGemma 3 270M Q4_0\n(llama-server :8091)"]
    WEB["Live Web Dashboard\nHTTP + MJPEG (:8090)"]
  end

  subgraph Outputs["Physical & Visual Outputs"]
    LED["HAT RGB Status LED\n+ Board NPU LED"]
    BUZ["Active Buzzer\nMLT-9650 (gpiochip0)"]
    UI["Browser Dashboard\nhttp://127.0.0.1:8090"]
  end

  CAM --> VIS
  MIC --> KWS --> STT --> LLM
  VIS --> LED
  VIS --> BUZ
  VIS --> WEB
  LLM --> LED
  LLM --> BUZ
  LLM --> WEB
  BTN --> VIS
  BTN --> BUZ
  WEB --> UI
```

<details>
<summary>View Voice-to-Action Sequence Diagram</summary>

```mermaid
sequenceDiagram
  autonumber
  participant U as User
  participant V as voice_pipeline.py (KWS + VAD + SenseVoice)
  participant R as llm_router.py (Parser + Gemma 3 :8091)
  participant H as hat_io.py (RGB LED + Buzzer)

  U->>V: Speaks "Hey Coral"
  V->>H: Wake chime (2 beeps) + WHITE LED
  U->>V: Speaks math, word-count, or Korean/English sentence
  V->>V: Silero VAD detects end of speech (~0.8s silence)
  V->>H: CYAN LED (transcribing)
  V->>V: SenseVoice-Small INT8 transcribes audio (~0.6-0.9s)
  V->>R: Sends transcript + acoustic emotion tag
  alt Arithmetic or Word Count
    R-->>V: Deterministic result (or Gemma 3 MATH_GRAMMAR fallback)
    V->>H: YELLOW / MAGENTA LED + N synchronized buzzer beeps
  else General Sentiment
    R->>R: Gemma 3 270M zero-shot + SENT_GRAMMAR (~1.0s)
    R-->>V: positive / negative / neutral
    V->>H: GREEN / RED / BLUE LED + sentiment chime (5s hold)
  end
```

</details>

---

## Hardware & Peripherals Overview

You can run the full demo with the Coralboard connected to a host laptop over a single USB-C cable (for power + USB NCM networking + ADB). For extended high-load sessions, use a stable 5 V USB-C power supply.

| Component | Hardware Model / Specs | Interface | Linux Device Path |
| :--- | :--- | :---: | :--- |
| **Main SoC** | [Synaptics Astra SL2619](https://developer.synaptics.com/astra/sl2610) (`2x Cortex-A55 @ 2.0 GHz` + `Cortex-M52` + `1 TOPS Torq NPU`) | On-board SoM | `/dev/torq` |
| **Memory & OS** | `2 GB DDR4` (`~1.9 GB` usable), Yocto Linux ([Astra SDK v2.5.0](https://synaptics-astra.github.io/doc/)) | On-board eMMC | `/etc/astra_version` |
| **Camera Module** | Arducam OV5647 (`640x480`, `NV12`, `60 fps`) | 22-pin MIPI CSI-2 | `/dev/video0`, `media-ctl` |
| **Dual Microphones** | Sensor HAT `GSA4030H10 x 2` (`S32_LE`, `16 kHz`, stereo) | mikroBUS PDM | `ALSA hw:0,0` |
| **RGB Status LEDs** | Sensor HAT RGB LED (`red`, `green`, `blue`) + Board NPU LED | Linux sysfs LEDs | `/sys/class/leds/{red,green,blue}:status` |
| **Buzzer & Button** | Active Buzzer `MLT-9650` (Active-Low) + Board User Button | `gpiochip0 line 6`, `gpio-keys` | `/dev/gpiochip0`, `/dev/input/event0` |

<details>
<summary>How the Coralboard connects over USB-C (ADB + USB NCM Networking)</summary>

The Coralboard SL2619 enumerates over USB-C as a **composite USB gadget** providing two interfaces at once:

1. **USB CDC NCM Ethernet (`usb0` on the board):**
   - On Linux/macOS, the host sees a USB network adapter (for example `en8` on macOS or `usb0`/`enx...` on Linux).
   - The board attempts DHCP for 30 seconds and falls back to static IP `192.168.137.2/24`, while **IPv6 link-local (`fe80::...`)** is always available immediately for passwordless `ssh root@fe80::...%<iface>`.
2. **Android Debug Bridge (`adbd` on port `5555` / USB ADB):**
   - On Linux, WSL2, or macOS with `android-platform-tools` installed, you can also use `adb shell`, `adb push`, and `adb forward tcp:8090 tcp:8090`.

</details>

---

## Inside the Vision & Voice Pipelines

### 1. Real-Time Vision Pipeline (`camera.py` + `inference.py`)

- **Zero-copy NV12 capture:** [app/camera.py](./app/camera.py) pulls raw `640x480 NV12` buffers from `GStreamer` (`v4l2src`) so the CPU spends `0 ms` in GStreamer color conversion. Extracting grayscale luminance for the `84x84` gesture CNN is a zero-copy NumPy view of the Y-plane.
- **Auto-recovery & exposure warmup:** The first 12 frames after camera start or restart are discarded while OV5647 auto-exposure settles, and a built-in 3-second stall watchdog automatically restarts the GStreamer pipeline if ISP DMA stalls.
- **Hybrid NPU + hand-geometry fusion:** [app/inference.py](./app/inference.py) fuses `rps_int8_npu.vmfb` probabilities with a `<1 ms` `120x120` YCbCr skin-mask contour analysis (finger valley count & hull solidity), followed by a 10-frame moving average and a 6-frame stability gate to eliminate flicker and false triggers.
- **Live NPU vs. CPU switching:** Toggle between `torq` (NPU) and `local-task` (Cortex-A55 CPU) or switch between Gesture Detection and MobileNetV2 224x224 from the dashboard or the physical User Button to see the real-time latency jump against the `33.3 ms` (30 fps) frame budget.

### 2. Always-On Voice & Edge LLM Router (`voice_pipeline.py` + `llm_router.py`)

- **Continuous wake-word listening:** [app/voice_pipeline.py](./app/voice_pipeline.py) streams stereo `16 kHz` PDM audio from `arecord` with hardware DC-offset filtering (`amixer -c 0 cset numid=4 1`). The `kws2025` detector stays active even during the 5-second `RESULT_HOLD` window, so you can immediately say **"Hey Coral"** again without waiting.
- **Clean EPD & Korean STT:** Once triggered, the board plays a 2-beep chime, switches the LED to **White**, waits for speech completion with [Silero VAD](https://github.com/snakers4/silero-vad), applies distortion-free linear peak normalization, and transcribes with [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) INT8 via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- **Deterministic fast-path + Gemma 3 270M GBNF routing:** [app/llm_router.py](./app/llm_router.py) handles English and Korean spoken arithmetic (including compound numbers, decimals, exponents such as `2^3`, and square roots such as `sqrt(16)`) and word-counting deterministically first, falling back to [Gemma 3 270M IT QAT](https://huggingface.co/google/gemma-3-270m-it) (`Q4_0` via [llama.cpp](https://github.com/ggml-org/llama.cpp) on `127.0.0.1:8091`) with strict **GBNF grammar constraints** so the model outputs a single valid token in `~1.0 s`:

```text
# GBNF Grammar Constraints (app/llm_router.py)
SENT_GRAMMAR = 'root ::= "positive" | "negative" | "neutral"'
MATH_GRAMMAR = r'root ::= [0-9]+ ("+" | "-" | "*" | "/" | "**") [0-9]+'

# Zero-Shot Sentiment Prompt
Classify the sentiment of the Korean/English sentence as exactly one word:
positive, negative, or neutral.
Use neutral for plain facts, schedules, dates, or statements without emotion.
Sentence: {text}
Sentiment:
```

- **Continuous voice telemetry:** Every 30 seconds, a background audit loop appends recognition latency, EPD success rate, and recent utterances to `/home/root/coral_demo/voice_audit.jsonl` and `/home/root/coral_demo/voice_30s_report.log`.

---

## Performance & 2 GB RAM Co-Residency

With all vision, speech, LLM, and web dashboard processes loaded simultaneously, total board usage stays around **~1.1 GB** (leaving **700 MB+ available RAM** with swap disabled):

| Model & Role | Execution Target | Format / Quantization | Avg. Latency | Throughput | Resident RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rps_int8_npu.vmfb` (Rock-Paper-Scissors) | **Torq NPU** | LiteRT INT8 `.vmfb` | **1.3 – 1.5 ms** | 65+ fps (60 fps cam cap) | ~8 MB |
| `mbv2_v151_npu.vmfb` (MobileNetV2 224x224) | **Torq NPU** | LiteRT INT8 `.vmfb` | **7.5 ms** | ~133 fps theoretical | ~18 MB |
| `kws2025` + `Silero VAD` (Wake Word & EPD) | Cortex-A55 CPU | ONNX INT8 | ~12 ms / chunk | Real-time streaming | ~45 MB |
| `SenseVoice-Small` (Korean/English STT) | Cortex-A55 CPU | ONNX INT8 (`ko`) | ~0.6 – 0.9 s | Immediate after EPD | ~240 MB |
| `Gemma 3 270M IT QAT` (Router & Sentiment) | Cortex-A55 CPU (`llama.cpp`) | GGUF `Q4_0` (381 MB) | **~1.0 s** (1 token) | `109.1 tok/s` prompt / `5.95 tok/s` gen | ~410 MB |

<details>
<summary>Model Selection Notes: Why Gemma 3 270M on CPU (vs. Qwen2.5-0.5B and NPU LLM)</summary>

#### Gemma 3 270M vs. Qwen2.5-0.5B on Cortex-A55
Applying a zero-shot prompt with single-word GBNF grammar reduced sentiment latency on `llama-server` from `6.9 s` down to `~1.0 s`, and Gemma 3 270M outperformed Qwen2.5-0.5B in both memory footprint and response speed:

| Metric | `Qwen2.5-0.5B` (`Q4_K_M`) | `Gemma 3 270M IT QAT` (`Q4_0`) |
| :--- | :---: | :---: |
| GGUF File Size | ~398 MB | **381 MB** |
| Sentiment Latency (with GBNF) | ~2.4 s | **~1.0 s** |
| Korean Math vs. Sentiment Routing | Occasional misrouting of arithmetic | Consistent split with deterministic parser |

#### Why Not Run Gemma 3 270M on the Torq NPU Directly?
We also tested loading `Synaptics/gemma-3-270-GPTQ-int4-it-torq` directly on the Torq NPU. That package requires `Torq Runtime v2.3.0+` on Coralboard Gen II (`Astra SDK v2.7.0`), whereas the Google I/O Limited Edition official BSP (`Astra SDK v2.5.0` / `Torq v2.1 Beta 2`, `syna_npu.ko`) returns `errno 22` during `isHwCompatible()`. Placing always-on vision on the **Torq NPU** and on-demand STT/LLM on the **Cortex-A55 CPU** is therefore the most reliable heterogeneous layout for the Google I/O Edition board.

</details>

---

## Step-by-Step Quickstart

All runtime files live under `/home/root/coral_demo/` on the board. Large model weights (`.gguf`, `.vmfb`, `.onnx`), `noble-sysroot`, and Python virtual environments are excluded via `.gitignore`.

### Step 1. Compile a LiteRT `.tflite` Model for the Torq NPU (Host Linux / WSL2)

On a Linux/WSL2 host with `torq-compiler` (`torq-v1.5.1`) and `noble-sysroot` prepared in the repo root, import a quantized INT8 `.tflite` model to TOSA MLIR and compile it to a Torq NPU `.vmfb` binary:

```bash
# 1. Convert LiteRT (.tflite INT8) -> TOSA MLIR
.venv/bin/iree-import-tflite models/rps_int8.tflite -o models/rps_int8.mlir

# 2. Compile MLIR -> Torq NPU executable (.vmfb) targeting SL2610/SL2619
./run-torq-compile.sh \
  --torq-hw=SL2610 \
  --iree-hal-target-backends=torq \
  models/rps_int8.mlir \
  -o models/rps_int8_npu.vmfb
```

> To compile a CPU comparison binary for live NPU vs. CPU benchmarking on the dashboard, target `--iree-hal-target-backends=llvm-cpu` for `aarch64`.

### Step 2. Deploy the App & Enable Auto-Start on Boot

#### Option A: Using ADB (Linux / WSL2 / macOS with `android-platform-tools`)

```bash
# Copy application files to the Coralboard
adb shell "mkdir -p /home/root/coral_demo/app"
adb push app/. /home/root/coral_demo/app/
adb shell "chmod +x /home/root/coral_demo/app/start_demo.sh"

# Install and start the systemd service (auto-recovers on power cycle)
adb push app/coral-demo.service /etc/systemd/system/coral-demo.service
adb shell "systemctl daemon-reload && systemctl enable --now coral-demo.service"
adb shell "systemctl status coral-demo.service --no-pager"
```

#### Option B: Over USB-C Network (macOS / Linux — No `adb` Required)

When plugged into macOS via USB-C, the Coralboard appears as an `NCM Device` network interface (e.g., `en8`):

```bash
# 1. Find the NCM Device interface name (e.g., en8)
networksetup -listallhardwareports | grep -A 2 "NCM Device"

# 2. Discover the board's IPv6 link-local address
ping6 -c 2 ff02::1%en8
ndp -an | grep en8
# Example board address: fe80::aca5:1eff:fee2:564c%en8

# 3. Deploy via scp & ssh
scp app/* "root@[fe80::aca5:1eff:fee2:564c%en8]:/home/root/coral_demo/app/"
ssh root@fe80::aca5:1eff:fee2:564c%en8 "chmod +x /home/root/coral_demo/app/start_demo.sh && systemctl restart coral-demo.service"
```

> **What does `start_demo.sh` do?**
> Before launching `main.py`, [app/start_demo.sh](./app/start_demo.sh) locks both Cortex-A55 cores to `performance` (`2.0 GHz`), disables `cpuidle` deep sleep states so OV5647 CSI DMA and USB do not stall, and enables the PDM microphone hardware DC-offset filter (`amixer -c 0 cset numid=4 1`).

### Step 3. Open the Live Web Dashboard on Your Laptop

The board serves a real-time MJPEG camera view, latency budget bar, NPU/CPU switcher, voice history, and HAT controls on port `8090`.

#### On macOS / Linux (Auto-Reconnecting USB-C Tunnel — Recommended)

Use the included helper script, which automatically detects the Coralboard USB-C NCM interface and reconnects whenever the board is unplugged or power-cycled (the web UI also auto-reattaches the MJPEG camera feed with zero page refresh):

```bash
./connect_dashboard.sh
# Opens auto-reconnecting tunnel -> http://127.0.0.1:8090
```

Or run the single-shot SSH tunnel manually:

```bash
ssh -N -L 8090:127.0.0.1:8090 root@fe80::aca5:1eff:fee2:564c%en8
```

#### On Linux / WSL2 (via ADB Port Forward)

```bash
adb forward tcp:8090 tcp:8090
```

Then open **[http://127.0.0.1:8090](http://127.0.0.1:8090)** in your browser, or query/control the board directly via REST API:

```bash
# Inspect live NPU latency, gesture prediction, voice state, and HAT status
curl -s http://127.0.0.1:8090/api/status | python3 -m json.tool

# Test the Edge LLM + LED + Buzzer pipeline directly without speaking
curl -s -X POST http://127.0.0.1:8090/api/control \
  -H "Content-Type: application/json" \
  -d '{"test_utterance": "What is 2 plus 3?"}'

# Switch live between Torq NPU and Cortex-A55 CPU (or gesture / mobilenet)
curl -s -X POST http://127.0.0.1:8090/api/control \
  -H "Content-Type: application/json" \
  -d '{"backend": "npu", "model": "gesture"}'
```

### Step 4. Run Diagnostics, Unit Tests & Verification Scripts

```bash
# Korean arithmetic, power/sqrt, and word-counting router unit tests
ssh root@fe80::aca5:1eff:fee2:564c%en8 \
  "PYTHONPATH=/home/root/coral_demo/pylibs:/home/root/coral_demo/app python3 /home/root/coral_demo/app/test_router.py"

# Tail the 30-second rolling voice audit report
ssh root@fe80::aca5:1eff:fee2:564c%en8 "tail -f /home/root/coral_demo/voice_30s_report.log"

# (Optional, WSL2) Automated physical RGB LED verification using host PC webcam
CORAL_WIN_TMP_DIR=/mnt/c/Windows/Temp \
CORAL_WIN_TMP_WIN_PATH='C:\Windows\Temp' \
python3 verify_rgb_webcam.py ./webcam_verify
```

<details>
<summary>Troubleshooting Common Issues</summary>

- **Voice doesn't respond right after power-on:** Loading `kws2025` + `Silero VAD` + `SenseVoice-Small INT8` takes ~25 seconds after boot (`VOICE=LOADING` → `VOICE=IDLE_KWS`). Wait ~30 seconds after plugging in power before saying `"Hey Coral"`.
- **Dashboard unreachable at `192.168.137.2:8090` on macOS:** The board's `ncm-gadget-dhcp` falls back to `192.168.137.2/24` when the host does not run a DHCP server, while macOS assigns a `169.254.x.x` link-local IP to `en*`. Use the **IPv6 link-local SSH tunnel** (`ssh -N -L 8090:127.0.0.1:8090 root@fe80::...%en8`) shown in Step 3 instead.
- **Frequent camera restarts or USB freezes under load:** Running 2.0 GHz Cortex-A55 + Torq NPU + OV5647 + Sensor HAT draws peak current spikes. Avoid running heavy standalone benchmarks like `test_llm.py` simultaneously while `coral-demo.service` is active, and ensure a reliable USB-C cable/power port.
- **Hand gesture misdetections in a new room:** Click **Recalibrate BG** in the web dashboard (or POST `{"recalibrate_bg": true}` to `/api/control`) with no hand in front of the camera so the adaptive background model resets cleanly.

</details>

---

## Agent Development Workflow

Board bring-up, Torq `.vmfb` compilation, remote deployment, and even webcam-based physical RGB LED verification were developed and debugged interactively via a terminal agent workflow:

<p align="center">
  <img width="760" src="./assets/agy_terminal_demo.gif" alt="Coralboard Agent Development Workflow Terminal Demo" />
</p>

Because deployment and hardware initialization are codified in [app/start_demo.sh](./app/start_demo.sh) and [app/coral-demo.service](./app/coral-demo.service), the board recovers automatically after power cycles for live stage demos.

---

## Repository Layout

```text
.
├── assets/
│   ├── coralboard.png          # Synaptics Coralboard SL2619 hardware photo
│   ├── dashboard_demo.png      # Live Web Dashboard preview (vision, range chart, LLM stream)
│   └── agy_terminal_demo.gif   # Terminal agent development & verification recording
├── connect_dashboard.sh        # Auto-reconnecting macOS/Linux USB-C tunnel -> localhost:8090
├── app/
│   ├── main.py                 # Unified vision, voice, HAT I/O, and dashboard entry point
│   ├── camera.py               # OV5647 GStreamer NV12 capture, warmup & stall watchdog
│   ├── inference.py            # Torq NPU / CPU (.vmfb) engine & 120x120 NV12 hand geometry
│   ├── hat_io.py               # Sensor HAT RGB LED, active buzzer (gpiochip0), User button
│   ├── voice_pipeline.py       # Hey Coral KWS, Silero VAD EPD, SenseVoice STT & 30s audit
│   ├── llm_router.py           # Gemma 3 270M llama-server client, GBNF & math/count parser
│   ├── dashboard.py            # Built-in HTTP REST API (/api/status, /api/control) & MJPEG UI
│   ├── start_demo.sh           # 2.0 GHz performance governor, cpuidle off, PDM DC filter
│   ├── coral-demo.service      # Boot auto-start & failure-recovery systemd unit
│   ├── bench_live.py           # Live Torq NPU vs. Cortex-A55 latency benchmark
│   ├── test_llm.py             # Standalone llama-server latency & completion test
│   ├── test_router.py          # Korean math, power/sqrt & word-count router unit tests
│   └── test_speech.py          # PDM microphone capture & SenseVoice transcription test
├── run-torq-compile.sh         # Host Ubuntu sysroot wrapper for torq-compile
├── run-lld.sh                  # Wrapper for iree-lld during Torq compilation
└── verify_rgb_webcam.py        # Host webcam RGB LED physical emission verification script
```

---

## Official References & Links

| Category | Resource | Link |
| :--- | :--- | :--- |
| **Hardware & BSP** | Synaptics Coralboard Official Portal | [developer.synaptics.com/coral](https://developer.synaptics.com/coral/) |
| **Hardware & BSP** | Synaptics Astra SL2610 Series Overview | [developer.synaptics.com/astra/sl2610](https://developer.synaptics.com/astra/sl2610) |
| **Hardware & BSP** | Synaptics Astra SDK Documentation | [synaptics-astra.github.io/doc](https://synaptics-astra.github.io/doc/) |
| **Hardware & BSP** | Grinn Developer Portal (Board & SoM) | [developer.grinn-global.com](https://developer.grinn-global.com/) |
| **NPU & Compiler** | Synaptics Torq Edge AI Documentation | [synaptics-torq.github.io](https://synaptics-torq.github.io/) |
| **NPU & Compiler** | Synaptics Torq Compiler (GitHub) | [github.com/synaptics-torq/torq-compiler](https://github.com/synaptics-torq/torq-compiler) |
| **NPU & Compiler** | Synaptics Astra SL2610 AI Examples | [github.com/synaptics-astra-demos/sl2610-examples](https://github.com/synaptics-astra-demos/sl2610-examples) |
| **NPU & Compiler** | Google LiteRT (AI Edge) & IREE | [ai.google.dev/edge/litert](https://ai.google.dev/edge/litert) · [iree.dev](https://iree.dev/) |
| **On-Device Models** | Gemma 3 270M IT & llama.cpp | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) · [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| **Speech Stack** | SenseVoice, sherpa-onnx & Silero VAD | [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) · [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
