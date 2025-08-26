#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pyannote.audio 화자분리 스크립트 사용 예시
"""

from speaker_diarization import SpeakerDiarization
import os

def example_basic_usage():
    """기본 사용법 예시"""
    print("=== 기본 사용법 예시 ===")
    
    # HuggingFace 토큰 설정 (실제 토큰으로 교체하세요)
    auth_token = "YOUR_HUGGINGFACE_TOKEN_HERE"
    
    # 화자분리 객체 생성
    diarizer = SpeakerDiarization(auth_token=auth_token)
    
    # 파이프라인 로드
    if diarizer.load_pipeline():
        print("파이프라인 로드 성공!")
        
        # 오디오 파일 경로 (실제 파일 경로로 교체하세요)
        audio_file = "sample_audio.wav"
        
        if os.path.exists(audio_file):
            # 화자분리 수행
            result = diarizer.diarize(audio_file, output_dir="example_output")
            
            if result:
                # 결과 출력
                diarizer.print_summary(result)
                
                # 시각화
                diarizer.visualize(result, audio_file, "example_output")
                
                print("예시 실행 완료!")
            else:
                print("화자분리 실패")
        else:
            print(f"오디오 파일을 찾을 수 없습니다: {audio_file}")
    else:
        print("파이프라인 로드 실패")

def example_without_visualization():
    """시각화 없이 사용하는 예시"""
    print("\n=== 시각화 없이 사용하는 예시 ===")
    
    auth_token = "YOUR_HUGGINGFACE_TOKEN_HERE"
    diarizer = SpeakerDiarization(auth_token=auth_token)
    
    if diarizer.load_pipeline():
        audio_file = "sample_audio.wav"
        
        if os.path.exists(audio_file):
            # 화자분리만 수행 (시각화 제외)
            result = diarizer.diarize(audio_file, output_dir="example_output_no_viz")
            
            if result:
                # 결과만 출력
                diarizer.print_summary(result)
                print("시각화 없이 실행 완료!")
            else:
                print("화자분리 실패")
        else:
            print(f"오디오 파일을 찾을 수 없습니다: {audio_file}")
    else:
        print("파이프라인 로드 실패")

def example_custom_output_directory():
    """사용자 정의 출력 디렉토리 사용 예시"""
    print("\n=== 사용자 정의 출력 디렉토리 예시 ===")
    
    auth_token = "YOUR_HUGGINGFACE_TOKEN_HERE"
    diarizer = SpeakerDiarization(auth_token=auth_token)
    
    if diarizer.load_pipeline():
        audio_file = "sample_audio.wav"
        custom_output_dir = "my_custom_results"
        
        if os.path.exists(audio_file):
            # 사용자 정의 출력 디렉토리 사용
            result = diarizer.diarize(audio_file, output_dir=custom_output_dir)
            
            if result:
                diarizer.print_summary(result)
                diarizer.visualize(result, audio_file, custom_output_dir)
                print(f"사용자 정의 디렉토리 '{custom_output_dir}'에 결과 저장 완료!")
            else:
                print("화자분리 실패")
        else:
            print(f"오디오 파일을 찾을 수 없습니다: {audio_file}")
    else:
        print("파이프라인 로드 실패")

if __name__ == "__main__":
    print("pyannote.audio 화자분리 예시 스크립트")
    print("=" * 50)
    
    # 주의사항
    print("⚠️  주의사항:")
    print("1. HuggingFace 토큰을 설정해야 합니다")
    print("2. 실제 오디오 파일 경로로 교체해야 합니다")
    print("3. pyannote.audio 모델에 대한 접근 권한이 필요합니다")
    print()
    
    # 예시 실행
    example_basic_usage()
    example_without_visualization()
    example_custom_output_directory()
    
    print("\n" + "=" * 50)
    print("예시 실행 완료!")
    print("실제 사용 시에는 다음을 확인하세요:")
    print("- HuggingFace 토큰 설정")
    print("- 실제 오디오 파일 경로")
    print("- 모델 접근 권한")
