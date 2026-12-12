<h1 align="center">Coralboard | Edge Device Serving on LiteRT</h1>
<p align="center">
  <img width="320" src="./assets/coralboard.png" alt="Synaptics Coralboard SL2619" />
</p>

<p align="center">
  Synaptics Coralboard SL2619 2GB RAM 환경에서 동작하는 멀티모달 엣지 AI 서빙 데모<br/>
  <code>LiteRT</code> + <code>Torq NPU</code> 비전 추론, <code>SenseVoice</code> 한국어 음성 인식, <code>Gemma 3 270M</code> 라우팅 및 Sensor HAT 제어
</p>

---

이 저장소는 Google I/O Limited Edition 2GB Coralboard(Synaptics Astra SL2619) 위에서 카메라 비전, 호출어 기반 한국어 음성 인식, 경량 언어 모델 라우팅, 그리고 확장 보드 입출력을 단일 2GB DDR4 메모리 안에서 동시에 실행하는 코드와 설정을 담고 있습니다. 외부 클라우드 API에 의존하지 않고 보드 단독으로 부팅 직후부터 자동 동작하도록 구성했으며, 아래 각 절에서는 하드웨어 구성부터 모델 배치, 성능 수치, 실행 방법까지 순서대로 정리합니다.

---

## Hardware & System Architecture

Synaptics Astra SL2619 SoC는 일반 Linux 애플리케이션을 처리하는 듀얼 Cortex-A55(2.0 GHz), 저전력 상시 대기 처리를 맡는 Cortex-M52, 그리고 INT8 행렬 연산을 전담하는 1 TOPS Coral NPU(Synaptics Torq)를 한 칩에 통합하고 있습니다. 보드 위 22핀 MIPI CSI 포트에는 Arducam OV5647 카메라를 직접 연결하고, mikroBUS 소켓에는 Grinn Sense Add-on HAT을 장착해 듀얼 PDM 마이크, RGB 상태 LED, 능동 부저를 함께 제어합니다.

| 구성 요소 | 모델 및 사양 | 연결 인터페이스 | Linux 장치 경로 |
| :--- | :--- | :---: | :--- |
| 메인 SoC | Synaptics Astra SL2619 (`2x Cortex-A55` + `Cortex-M52` + `Torq NPU 1 TOPS`) | SoM 내장 | `/dev/accel0` |
| 메모리 및 OS | `2GB DDR4` (`1,945 MB` 가용), Yocto Linux (`Astra SDK v2.5.0`) | 온보드 | `/etc/astra_version` |
| 카메라 모듈 | Arducam OV5647 (`640x480`, `NV12`, `60 fps`) | 22-pin MIPI CSI 2-lane | `/dev/video0`, `media-ctl` |
| 듀얼 마이크 | Grinn HAT `GSA4030H10 x 2` (`S32_LE`, `16 kHz`, 스테레오) | mikroBUS PDM | `ALSA hw:0,0` |
| RGB 상태 LED | Grinn HAT RGB LED (`red`, `green`, `blue`) 및 보드 NPU LED | sysfs LED | `/sys/class/leds/{red,green,blue}:status` |
| 능동 부저 및 버튼 | Grinn HAT `MLT-9650` (Active-Low), 보드 User 버튼 | `gpiochip0 line 6`, `gpio-keys` | `/dev/gpiochip0`, `/dev/input/event0` |

실시간 영상과 음성, 언어 모델을 한정된 자원에서 충돌 없이 구동하기 위해 연산 성격을 기준으로 실행 장치를 분리했습니다. 매 프레임 들어오는 비전 모델은 `Torq NPU`에서 INT8 `.vmfb` 바이너리로 실행해 CPU 점유율을 낮추고, 호출어가 감지되었을 때만 활성화되는 한국어 음성 인식과 `Gemma 3 270M` 추론은 `Cortex-A55` CPU 메모리 영역에서 처리하도록 배치했습니다. 이 구조 덕분에 비전 파이프라인이 65 fps 이상을 유지하는 동안에도 음성 라우팅과 웹 대시보드가 끊김 없이 함께 동작합니다.

---

## Vision & Voice Pipeline

비전 경로는 `GStreamer`가 OV5647에서 받아온 `640x480 NV12` 프레임을 `camera.py`에서 수집한 뒤 `inference.py`로 넘기는 흐름으로 구성됩니다. 카메라를 시작하거나 재시작할 때 노출이 안정되기 전의 초기 12프레임은 자동으로 버려 오인식으로 인한 불필요한 부저 울림을 막고, 손 제스처 분류는 `rps_int8_npu.vmfb` 결과와 `120x120` 원시 NV12 YCbCr 피부색 마스크 기반 손 윤곽 분석을 결합합니다. 이후 10프레임 이동 평균과 6프레임 연속 안정화 조건을 통과한 결과만 확정해 가위, 바위, 보를 각각 RGB LED 색상과 짧은 부저음으로 표시합니다.

음성 경로는 `voice_pipeline.py`가 `arecord`로 `16 kHz` PDM 오디오를 상시 수신하면서 시작됩니다. 호출어 감지기(`kws2025`)는 직전 결과 표시 구간인 `RESULT_HOLD` 중에도 계속 열려 있어 이전 결과가 사라지길 기다리지 않고 곧바로 `Hey Coral`을 다시 부를 수 있습니다. 호출어가 잡히면 부저 2회 신호와 함께 `Silero VAD`가 발화 종료 시점을 판별하고, 포화 방지를 위해 선형 피크 정규화를 거친 깨끗한 음성을 한국어 고정 모드의 `SenseVoice-Small` INT8 모델로 전사합니다.

전사된 문장은 `llm_router.py`에서 두 갈래로 처리됩니다. 사칙연산, 한국어 복합 수(`십 육`, `이십 사`), 소수점, 거듭제곱(`2의 3제곱`), 제곱근(`루트 16`), 그리고 특정 단어 반복 횟수 질의는 먼저 결정론적 파서가 정확하게 계산하고 모호한 수식만 `Gemma 3 270M`의 `MATH_GRAMMAR` 제약을 거쳐 수식을 추출합니다. 일반 발화는 `127.0.0.1:8091`에 상주하는 `llama-server`(`gemma-3-270m-it-qat-Q4_0`)에 아래 제로샷 프롬프트와 GBNF 문법 제약을 적용해 단 한 토큰으로 감정을 분류합니다.

```text
# GBNF Grammar Constraints (app/llm_router.py)
SENT_GRAMMAR = 'root ::= "positive" | "negative" | "neutral"'
MATH_GRAMMAR = r'root ::= [0-9]+ ("+" | "-" | "*" | "/" | "**") [0-9]+'

# Sentiment Classification Prompt
Classify the sentiment of the Korean sentence as exactly one word:
positive, negative, or neutral.
Sentence: {text}
Answer:
```

이 라우팅이 끝나면 감정은 초록(긍정), 빨강(부정), 파랑(중립) LED로 표시되고, 산술이나 단어 횟수 계산 결과는 결과 정수만큼 보드 부저를 울리고 LED를 동기화해 깜박입니다. 동시에 백그라운드 감사 루프가 30초마다 `voice_audit.jsonl`과 `voice_30s_report.log`에 인식률과 응답 지연을 기록하므로 현장 환경에서도 음성 품질 변화를 바로 추적할 수 있습니다.

---

## Performance & 2GB RAM Co-Residency

모든 모델을 동시에 올린 상태에서 보드 메모리 사용량을 점검하면 OS와 커널 캐시를 포함해 약 `1.1 GB` 내외에서 안정적으로 유지되며, 약 `700 MB` 이상의 여유 RAM을 확보할 수 있습니다. 아래 표는 Coralboard SL2619 위에서 각 모델별 지연 시간, 처리량, 메모리 점유를 정리한 결과입니다.

| 모델 및 역할 | 실행 장치 | 포맷 / 양자화 | 평균 지연 | 처리 속도 | 상주 메모리 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rps_int8_npu.vmfb` (가위바위보) | Torq NPU | LiteRT INT8 `.vmfb` | **1.3 ~ 1.5 ms** | 65+ fps (카메라 60 fps 제한) | ~8 MB |
| `mbv2_v151_npu.vmfb` (MobileNetV2) | Torq NPU | LiteRT INT8 `.vmfb` | **7.5 ms** | ~133 fps 이론치 | ~18 MB |
| `kws2025` + `Silero VAD` (호출어 및 EPD) | Cortex-A55 CPU | ONNX INT8 | ~12 ms / 청크 | 실시간 스트리밍 | ~45 MB |
| `SenseVoice-Small` (한국어 STT) | Cortex-A55 CPU | ONNX INT8 (`ko`) | ~0.6 ~ 0.9 s | 발화 종료 후 즉시 전사 | ~240 MB |
| `Gemma 3 270M IT QAT` (라우팅 및 감정) | Cortex-A55 CPU (`llama.cpp`) | GGUF `Q4_0` (381 MB) | **~1.0 s** (단일 토큰) | `109.1 tok/s` (프롬프트) / `5.95 tok/s` (생성) | ~410 MB |

초기 구현에서는 `Qwen2.5-0.5B`를 함께 시험했으나 메모리 여유와 응답 속도 측면에서 `Gemma 3 270M QAT Q4_0`이 훨씬 유리했습니다. 또한 `llama-server`에 zero-shot 프롬프트와 GBNF 단일 단어 문법을 적용한 뒤 감정 분류 지연이 기존 `6.9 s`에서 약 `1.0 s`로 크게 줄었습니다.

| 비교 항목 | `Qwen2.5-0.5B` (`Q4_K_M`) | `Gemma 3 270M IT QAT` (`Q4_0`) |
| :--- | :---: | :---: |
| 모델 파일 크기 | ~398 MB | **381 MB** |
| 감정 분류 응답 시간 (GBNF 적용) | ~2.4 s | **~1.0 s** |
| 한국어 산술 및 감정 라우팅 안정성 | 산술 질의를 감정으로 오분류하는 사례 존재 | 결정론적 파서와 결합해 일관된 분기 유지 |

한편 `Synaptics/gemma-3-270-GPTQ-int4-it-torq`를 Torq NPU에 직접 적재하는 검증도 함께 진행했습니다. 해당 NPU 언어 모델 패키지는 `Torq Runtime v2.3.0` 이상이 포함된 Coralboard Gen II(`Astra SDK v2.7.0`) 환경을 요구하며, Google I/O Edition의 최종 공식 BSP인 `Astra SDK v2.5.0`(`Torq v2.1 Beta 2`) 커널 드라이버(`syna_npu.ko`)에서는 하드웨어 호환성 검사(`isHwCompatible()`)가 `errno 22`를 반환합니다. 따라서 현재 Google I/O Edition 보드에서는 비전 모델을 Torq NPU에, 언어 모델을 Cortex-A55 `llama.cpp`에 배치하는 이기종 구성이 가장 안정적인 운영 해법입니다.

---

## Agent Development Workflow

보드 연결 점검부터 Torq 컴파일러 셋업, C/Python 런타임 배포, 그리고 PC 웹캠을 이용한 RGB LED 물리 발광 검증까지 전체 개발과 디버깅 과정은 터미널 에이전트 워크플로로 자동화했습니다. 아래 애니메이션은 실제 보드 환경에서 모델 빌드, 원격 배포, 실시간 상태 검증을 수행한 터미널 인터랙션 기록입니다.

<p align="center">
  <img width="760" src="./assets/agy_terminal_demo.gif" alt="Coralboard Agent Development Workflow Terminal Demo" />
</p>

이처럼 반복적인 크로스 컴파일과 ADB 배포 절차를 스크립트와 서비스 단위로 고정해 두었기 때문에 보드 전원이 차단되었다가 다시 인가되는 현장 시연 환경에서도 수동 개입 없이 서비스가 그대로 복구됩니다.

---

## Repository Layout

저장소에는 보드에서 직접 실행되는 `app/` 런타임 코드와 호스트 측 Torq 컴파일 래퍼, 그리고 PC 웹캠 LED 검증 스크립트만 정리해 두었습니다. 대용량 모델 가중치(`.gguf`, `.vmfb`, `.onnx`), `noble-sysroot`, Python 가상환경은 `.gitignore`로 제외했습니다.

```text
.
├── assets/
│   ├── coralboard.png          # Synaptics Coralboard SL2619 보드 이미지
│   └── agy_terminal_demo.gif   # 터미널 에이전트 개발 및 검증 기록 애니메이션
├── app/
│   ├── main.py                 # 비전, 음성, HAT I/O, 대시보드 통합 메인 진입점
│   ├── camera.py               # OV5647 GStreamer NV12 캡처 및 초기 12프레임 안정화
│   ├── inference.py            # Torq NPU(.vmfb) 추론 및 120x120 NV12 손 윤곽 분석
│   ├── hat_io.py               # Grinn HAT RGB LED, 능동 부저(gpiochip0), User 버튼 제어
│   ├── voice_pipeline.py       # Hey Coral KWS, Silero VAD EPD, SenseVoice STT, 30초 감사 로그
│   ├── llm_router.py           # Gemma 3 270M llama-server 연동, GBNF 문법 및 한국어 수식 파서
│   ├── dashboard.py            # 내장 HTTP 상태 API(/api/status, /api/control) 및 MJPEG 웹 대시보드
│   ├── start_demo.sh           # Cortex-A55 2.0 GHz performance 고정, cpuidle 비활성화, PDM DC 필터
│   ├── coral-demo.service      # 부팅 시 자동 실행 및 장애 복구용 systemd 유닛 파일
│   ├── bench_live.py           # 비전 NPU/CPU 실시간 지연 벤치마크 스크립트
│   ├── test_llm.py             # llama-server 단독 응답 속도 및 문법 제약 점검
│   ├── test_router.py          # 한국어 수식, 거듭제곱, 단어 횟수 라우팅 단위 검증
│   └── test_speech.py          # PDM 마이크 입력 및 SenseVoice 전사 확인 스크립트
├── run-torq-compile.sh         # 호스트 Ubuntu sysroot 기반 torq-compile 실행 래퍼
├── run-lld.sh                  # IREE/Torq 컴파일용 iree-lld 실행 래퍼
└── verify_rgb_webcam.py        # ADB 제어 및 호스트 PC 웹캠을 이용한 RGB LED 발광 자동 검증
```

---

## Usage

아래 절차는 호스트 Linux(또는 WSL2)에서 `adb`로 Coralboard SL2619가 연결된 상태를 기준으로 합니다. 보드 내부 실행 경로는 `/home/root/coral_demo/`를 기본값으로 사용합니다.

### 1. LiteRT 모델을 Torq NPU용 `.vmfb`로 컴파일

```bash
# 저장소 루트에 torq-v1.5.1 컴파일러 환경과 noble-sysroot가 준비된 상태에서 실행
.venv/bin/iree-import-tflite models/rps_int8.tflite -o models/rps_int8.mlir

./run-torq-compile.sh \
  --torq-hw=SL2610 \
  --iree-hal-target-backends=torq \
  models/rps_int8.mlir \
  -o models/rps_int8_npu.vmfb
```

### 2. 보드 배포 및 `systemd` 자동 실행 등록

```bash
# 보드에 앱 코드 및 시작 스크립트 복사
adb shell "mkdir -p /home/root/coral_demo/app"
adb push app/. /home/root/coral_demo/app/
adb shell "chmod +x /home/root/coral_demo/app/start_demo.sh"

# systemd 서비스 등록 (전원 재인가 시 자동 복구)
adb push app/coral-demo.service /etc/systemd/system/coral-demo.service
adb shell "systemctl daemon-reload && systemctl enable --now coral-demo.service"
adb shell "systemctl status coral-demo.service --no-pager"
```

`start_demo.sh`는 실행 직전 두 Cortex-A55 코어의 거버너를 `performance`(2.0 GHz)로 고정하고 `cpuidle` 절전 상태를 비활성화해 OV5647 DMA나 USB 연결이 유휴 상태에서 멈추는 현상을 방지합니다. 또한 `amixer -c 0 cset numid=4 1`로 PDM 마이크의 하드웨어 DC 오프셋 필터를 자동으로 켭니다.

### 3. 실시간 웹 대시보드 및 상태 API 확인

```bash
# 보드 8090 포트를 호스트 로컬 포트로 포워딩
adb forward tcp:8090 tcp:8090

# 브라우저에서 http://127.0.0.1:8090 접속 또는 상태 JSON 조회
curl -s http://127.0.0.1:8090/api/status | python3 -m json.tool
```

### 4. 호스트 PC 웹캠으로 RGB LED 물리 발광 검증

```bash
# WSL2 환경에서 임시 디렉터리를 지정해 Red, Green, Blue LED 순차 촬영
CORAL_WIN_TMP_DIR=/mnt/c/Windows/Temp \
CORAL_WIN_TMP_WIN_PATH='C:\Windows\Temp' \
python3 verify_rgb_webcam.py ./webcam_verify
```

### 5. 단위 테스트 및 음성 감사 로그 확인

```bash
# 한국어 수식 및 감정 라우팅 검증
adb shell "PYTHONPATH=/home/root/coral_demo/pylibs:/home/root/coral_demo/app python3 /home/root/coral_demo/app/test_router.py"

# 30초 단위 음성 인식 감사 로그 실시간 추적
adb shell "tail -f /home/root/coral_demo/voice_30s_report.log"
```
