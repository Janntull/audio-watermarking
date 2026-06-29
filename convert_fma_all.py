import os
import librosa
import numpy as np

# === CONFIG ===
fma_root = "/home/iclab/Moon/Audio_WM_DL_moon/x_my_project/fma_medium/fma_medium"
save_root = "/home/iclab/Moon/Audio_WM_DL_moon/x_my_project/prepared_dataset2/962"
sr = 16000
duration = 10
clip_len = sr * duration

os.makedirs(save_root, exist_ok=True)
file_id = 0
folder_count = 0

print("🎶 Converting FMA .mp3 files to .npy...\n")

for subdir, _, files in os.walk(fma_root):
    mp3s = [f for f in files if f.endswith(".mp3")]
    if not mp3s:
        continue

    for fname in sorted(mp3s):
        try:
            full_path = os.path.join(subdir, fname)
            audio, _ = librosa.load(full_path, sr=sr)
            if len(audio) > clip_len:
                audio = audio[:clip_len]
            else:
                audio = np.pad(audio, (0, clip_len - len(audio)))
            save_path = os.path.join(save_root, f"2961-962-{file_id:04d}.npy")
            np.save(save_path, audio)
            file_id += 1
            if file_id % 500 == 0:
                print(f"✅ Converted {file_id} files...")
        except Exception as e:
            print(f"❌ Failed: {fname} — {e}")
    folder_count += 1

print(f"\n🎉 Done! Converted {file_id} files across {folder_count} folders.")
print(f"🗂️  Output saved in: {save_root}")
