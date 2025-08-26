# pyannote.audio 화자분리 스크립트

이 스크립트는 pyannote.audio를 사용하여 오디오 파일에서 화자를 자동으로 분리하는 Python 프로그램입니다.

## 기능

- 🎤 **화자분리**: 오디오 파일에서 여러 화자를 자동으로 식별하고 분리
- 📊 **시각화**: 화자분리 결과를 그래프로 시각화
- 💾 **결과 저장**: RTTM 형식과 텍스트 요약으로 결과 저장
- 📈 **통계**: 화자별 발화 시간 및 비율 계산

## 설치

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. HuggingFace 모델 접근 권한

pyannote.audio 모델을 사용하려면 HuggingFace에서 접근 권한을 받아야 합니다:

1. [HuggingFace](https://huggingface.co/pyannote/speaker-diarization-3.1)에 가입
2. 모델 페이지에서 "Access" 버튼 클릭
3. 접근 권한 요청 제출
4. 승인 후 개인 액세스 토큰 생성

## 사용법

### 기본 사용법

```bash
python speaker_diarization.py audio_file.wav
```

### 옵션과 함께 사용

```bash
# HuggingFace 토큰 사용
python speaker_diarization.py audio_file.wav --auth_token YOUR_TOKEN

# 출력 디렉토리 지정
python speaker_diarization.py audio_file.wav --output_dir results

# 시각화 건너뛰기
python speaker_diarization.py audio_file.wav --no_visualize
```

### 모든 옵션

- `audio_path`: 분석할 오디오 파일 경로 (필수)
- `--auth_token`: HuggingFace 인증 토큰
- `--output_dir`: 결과 저장 디렉토리 (기본값: output)
- `--no_visualize`: 시각화 건너뛰기

## 지원하는 오디오 형식

- WAV
- MP3
- M4A
- FLAC
- 기타 librosa가 지원하는 형식

## 출력 파일

스크립트 실행 후 `output` 디렉토리에 다음 파일들이 생성됩니다:

1. **`{파일명}.rttm`**: RTTM 형식의 화자분리 결과
2. **`{파일명}_summary.txt`**: 화자별 발화 시간 요약
3. **`{파일명}_diarization.png`**: 화자분리 결과 시각화 그래프

## 예시 출력

```
============================================================
화자분리 결과 요약
============================================================
총 오디오 길이: 120.50초
발견된 화자 수: 3

화자별 발화 시간:
  SPEAKER_00: 45.20초 (37.5%)
  SPEAKER_01: 38.70초 (32.1%)
  SPEAKER_02: 36.60초 (30.4%)

상세 세그먼트:
------------------------------------------------------------
 1. 화자 SPEAKER_00:   0.00s -  12.50s (지속: 12.50s)
 2. 화자 SPEAKER_01:  12.50s -  25.30s (지속: 12.80s)
 3. 화자 SPEAKER_00:  25.30s -  38.20s (지속: 12.90s)
...
```

## 주의사항

1. **첫 실행 시**: 모델 다운로드로 인해 시간이 오래 걸릴 수 있습니다
2. **메모리**: GPU 사용 시 충분한 VRAM이 필요합니다
3. **오디오 품질**: 노이즈가 적고 화자가 명확한 오디오에서 더 정확한 결과를 얻을 수 있습니다

## 문제 해결

### 모델 로드 오류
- HuggingFace 토큰이 올바른지 확인
- 인터넷 연결 상태 확인

### 메모리 부족
- 더 작은 오디오 파일로 테스트
- GPU 메모리 확인

### 정확도 향상
- 고품질 오디오 사용
- 노이즈 제거
- 적절한 마이크 거리 유지

## 라이선스

이 스크립트는 MIT 라이선스 하에 배포됩니다. pyannote.audio는 자체 라이선스를 가지고 있습니다.
