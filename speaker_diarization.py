#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pyannote.audio를 사용한 화자분리 스크립트
화자분리 결과를 시각화하고 텍스트로 출력합니다.
"""

import os
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pyannote.core import Segment, notebook
from pyannote.core.notebook import Notebook
import warnings
warnings.filterwarnings("ignore")

class SpeakerDiarization:
    def __init__(self, auth_token=None):
        """
        화자분리 클래스 초기화
        
        Args:
            auth_token (str): HuggingFace 토큰 (선택사항)
        """
        self.auth_token = auth_token
        self.pipeline = None
        
    def load_pipeline(self):
        """pyannote.audio 파이프라인 로드"""
        try:
            if self.auth_token:
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=self.auth_token
                )
            else:
                # 로컬 모델 사용 (모델이 다운로드되어 있다면)
                model_path = "~/.cache/torch/pyannote/models--pyannote--speaker-diarization-3.1"
                if os.path.exists(os.path.expanduser(model_path)):
                    self.pipeline = Pipeline.from_pretrained(model_path)
                else:
                    print("경고: HuggingFace 토큰이 필요합니다.")
                    print("토큰을 설정하려면 --auth_token 옵션을 사용하세요.")
                    return False
            return True
        except Exception as e:
            print(f"파이프라인 로드 오류: {e}")
            return False
    
    def diarize(self, audio_path, output_dir="output"):
        """
        오디오 파일에서 화자분리 수행
        
        Args:
            audio_path (str): 오디오 파일 경로
            output_dir (str): 출력 디렉토리
        """
        if not self.pipeline:
            print("파이프라인이 로드되지 않았습니다.")
            return None
            
        if not os.path.exists(audio_path):
            print(f"오디오 파일을 찾을 수 없습니다: {audio_path}")
            return None
            
        # 출력 디렉토리 생성
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"화자분리 시작: {audio_path}")
        
        try:
            # 화자분리 수행
            with ProgressHook() as hook:
                diarization = self.pipeline(audio_path, hook=hook)
            
            # 결과 저장
            self.save_results(diarization, audio_path, output_dir)
            
            return diarization
            
        except Exception as e:
            print(f"화자분리 오류: {e}")
            return None
    
    def save_results(self, diarization, audio_path, output_dir):
        """화자분리 결과를 파일로 저장"""
        audio_name = Path(audio_path).stem
        
        # RTTM 형식으로 저장
        rttm_path = os.path.join(output_dir, f"{audio_name}.rttm")
        with open(rttm_path, 'w') as f:
            diarization.write_rttm(f)
        print(f"RTTM 파일 저장: {rttm_path}")
        
        # 텍스트 요약으로 저장
        txt_path = os.path.join(output_dir, f"{audio_name}_summary.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"오디오 파일: {audio_path}\n")
            f.write("=" * 50 + "\n\n")
            
            # 화자별 세그먼트 정보
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                start_time = turn.start
                end_time = turn.end
                duration = end_time - start_time
                
                f.write(f"화자 {speaker}:\n")
                f.write(f"  시작: {start_time:.2f}초\n")
                f.write(f"  종료: {end_time:.2f}초\n")
                f.write(f"  지속시간: {duration:.2f}초\n")
                f.write("-" * 30 + "\n")
        
        print(f"요약 파일 저장: {txt_path}")
    
    def visualize(self, diarization, audio_path, output_dir):
        """화자분리 결과 시각화"""
        try:
            # 시각화 설정
            plt.figure(figsize=(15, 8))
            
            # 화자분리 결과 플롯
            notebook.plot_annotation(diarization, legend=True)
            plt.title(f"화자분리 결과: {Path(audio_path).name}")
            plt.xlabel("시간 (초)")
            plt.ylabel("화자")
            plt.grid(True, alpha=0.3)
            
            # 그래프 저장
            plot_path = os.path.join(output_dir, f"{Path(audio_path).stem}_diarization.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"시각화 파일 저장: {plot_path}")
            
        except Exception as e:
            print(f"시각화 오류: {e}")
    
    def print_summary(self, diarization):
        """화자분리 결과를 콘솔에 출력"""
        print("\n" + "=" * 60)
        print("화자분리 결과 요약")
        print("=" * 60)
        
        # 화자별 통계
        speaker_stats = {}
        total_duration = 0
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if speaker not in speaker_stats:
                speaker_stats[speaker] = 0
            speaker_stats[speaker] += duration
            total_duration += duration
        
        print(f"총 오디오 길이: {total_duration:.2f}초")
        print(f"발견된 화자 수: {len(speaker_stats)}")
        print("\n화자별 발화 시간:")
        
        for speaker, duration in sorted(speaker_stats.items()):
            percentage = (duration / total_duration) * 100
            print(f"  {speaker}: {duration:.2f}초 ({percentage:.1f}%)")
        
        print("\n상세 세그먼트:")
        print("-" * 60)
        
        for i, (turn, _, speaker) in enumerate(diarization.itertracks(yield_label=True), 1):
            start_time = turn.start
            end_time = turn.end
            duration = end_time - start_time
            
            print(f"{i:2d}. 화자 {speaker}: {start_time:6.2f}s - {end_time:6.2f}s (지속: {duration:5.2f}s)")

def main():
    parser = argparse.ArgumentParser(description="pyannote.audio를 사용한 화자분리")
    parser.add_argument("audio_path", help="오디오 파일 경로")
    parser.add_argument("--auth_token", help="HuggingFace 인증 토큰")
    parser.add_argument("--output_dir", default="output", help="출력 디렉토리 (기본값: output)")
    parser.add_argument("--no_visualize", action="store_true", help="시각화 건너뛰기")
    
    args = parser.parse_args()
    
    # 화자분리 객체 생성
    diarizer = SpeakerDiarization(auth_token=args.auth_token)
    
    # 파이프라인 로드
    if not diarizer.load_pipeline():
        print("파이프라인을 로드할 수 없습니다. 프로그램을 종료합니다.")
        return
    
    # 화자분리 수행
    diarization = diarizer.diarize(args.audio_path, args.output_dir)
    
    if diarization:
        # 결과 출력
        diarizer.print_summary(diarization)
        
        # 시각화 (옵션)
        if not args.no_visualize:
            diarizer.visualize(diarization, args.audio_path, args.output_dir)
        
        print(f"\n모든 결과가 '{args.output_dir}' 디렉토리에 저장되었습니다.")
    else:
        print("화자분리를 완료할 수 없습니다.")

if __name__ == "__main__":
    main()
