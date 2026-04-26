import os
import glob
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore') # 忽略librosa的一些音频读取警告

def extract_pitch_aubio(filepath):
    """使用 librosa.yin 提取音高 (Pitch) 的均值和标准差"""
    try:
        y, sr = librosa.load(filepath, sr=None)
        pitches = librosa.yin(y, fmin=50, fmax=2000, sr=sr)
        pitches = pitches[pitches > 0]
        if len(pitches) == 0:
            return 0.0, 0.0
        return float(np.mean(pitches)), float(np.std(pitches))
    except Exception as e:
        print(f"[{os.path.basename(filepath)}] Pitch extraction error: {e}")
        return 0.0, 0.0

def extract_features(filepath, label):
    """提取要求的全部特征"""
    try:
        # 使用 librosa 读取音频，保持原采样率
        y, sr = librosa.load(filepath, sr=None)
        
        # 处理可能读取到空文件的情况
        if len(y) == 0:
            return None

        features = {
            'filename': os.path.basename(filepath),
            'label': label  # 1 for AI, 0 for Human
        }

        # 1. MFCC (13 coefficients, mean and std)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfcc[i])
            features[f'mfcc_{i+1}_std'] = np.std(mfcc[i])

        # 2. Tempo (BPM), Tempo Drift (std of beat intervals) & Beat Consistency Variance
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        if len(beat_times) > 1:
            beat_intervals = np.diff(beat_times)
            features['tempo_drift'] = np.std(beat_intervals)
            features['beat_consistency_variance'] = np.var(beat_intervals)
        else:
            features['tempo_drift'] = 0.0
            features['beat_consistency_variance'] = 0.0

        # 3. Spectral Centroid, Flatness, Rolloff
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        features['spectral_centroid_std'] = np.std(spectral_centroid)

        spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
        features['spectral_flatness_mean'] = np.mean(spectral_flatness)
        features['spectral_flatness_std'] = np.std(spectral_flatness)

        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)

        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)

        # 5. RMS Energy, Dynamic Range & Silence Ratio
        rms = librosa.feature.rms(y=y)[0]
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        
        max_rms = np.max(rms)
        min_rms = np.min(rms)
        features['dynamic_range'] = max_rms - min_rms
        
        # Silence ratio (定义为低于最大 RMS 能量 10% 的帧的比例)
        silence_threshold = max_rms * 0.1
        features['silence_ratio'] = np.sum(rms < silence_threshold) / len(rms) if len(rms) > 0 else 0

        # 6. Chroma features (12 values, mean)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        for i in range(12):
            features[f'chroma_{i+1}_mean'] = np.mean(chroma[i])

        # 7. Pitch (aubio)
        pitch_mean, pitch_std = extract_pitch_aubio(filepath)
        features['pitch_mean'] = pitch_mean
        features['pitch_std'] = pitch_std

        return features

    except Exception as e:
        print(f"\n[Error] Failed to process {filepath}: {e}")
        return None

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract music features for AI vs Human classification.")
    
    # 自动探测 Kaggle 环境
    is_kaggle = os.path.exists('/kaggle/input')
    default_ai = './dataset/ai'
    default_human = './dataset/human'
    default_output = './music_features_dataset.csv'

    if is_kaggle:
        print("🌍 Detected Kaggle environment. Searching for AI/Human directories in /kaggle/input...")
        # 尝试在 /kaggle/input 下寻找名为 ai 和 human 的目录
        kaggle_ai_dirs = glob.glob('/kaggle/input/**/ai', recursive=True)
        kaggle_human_dirs = glob.glob('/kaggle/input/**/human', recursive=True)
        
        default_ai = kaggle_ai_dirs[0] if kaggle_ai_dirs else '/kaggle/input/YOUR_DATASET_NAME/ai'
        default_human = kaggle_human_dirs[0] if kaggle_human_dirs else '/kaggle/input/YOUR_DATASET_NAME/human'
        default_output = '/kaggle/working/music_features_dataset.csv'

    parser.add_argument('--ai_dir', type=str, default=default_ai, help='Directory containing AI generated music')
    parser.add_argument('--human_dir', type=str, default=default_human, help='Directory containing Human generated music')
    parser.add_argument('--output_csv', type=str, default=default_output, help='Output path for the features CSV')
    
    args = parser.parse_args()

    ai_dir = args.ai_dir
    human_dir = args.human_dir
    output_csv = args.output_csv

    print(f"📂 AI Directory: {ai_dir}")
    print(f"📂 Human Directory: {human_dir}")
    print(f"📄 Output CSV: {output_csv}")

    # 扫描支持的音频格式
    extensions = ('*.wav', '*.mp3')
    ai_files = []
    human_files = []
    for ext in extensions:
        ai_files.extend(glob.glob(os.path.join(ai_dir, '**', ext), recursive=True))
        human_files.extend(glob.glob(os.path.join(human_dir, '**', ext), recursive=True))

    print(f"\nFound {len(ai_files)} AI files and {len(human_files)} Human files.")
    
    if len(ai_files) == 0 and len(human_files) == 0:
        print("⚠️ 未找到任何音频文件。请检查传入的目录路径是否正确！")
        return

    all_features = []

    if len(ai_files) > 0:
        print("\nProcessing AI generated music (Label: 1)...")
        for f in tqdm(ai_files, desc="AI Music", unit="file"):
            feat = extract_features(f, label=1)
            if feat:
                all_features.append(feat)

    if len(human_files) > 0:
        print("\nProcessing Human generated music (Label: 0)...")
        for f in tqdm(human_files, desc="Human Music", unit="file"):
            feat = extract_features(f, label=0)
            if feat:
                all_features.append(feat)

    if all_features:
        df = pd.DataFrame(all_features)
        df.to_csv(output_csv, index=False)
        print(f"\n✅ 数据集特征提取完成！共计 {len(df)} 条有效样本，已保存至 {output_csv}")
    else:
        print("\n⚠️ 未能成功提取任何特征。请检查音频文件是否有效。")

if __name__ == "__main__":
    main()
