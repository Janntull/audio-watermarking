# # import torch
# # torch.cuda.empty_cache()
# # import torch
# # print(torch.backends.cudnn.is_available())  # should be True
# # print(torch.backends.cudnn.version())       # should show version like 8800+
# # import torchaudio

# # dataset = torchaudio.datasets.LIBRISPEECH(
# #     root="./data",
# #     url="test-clean",
# #     download=True
# # )

# # waveform, sr, _, _, _, _ = dataset[0]
# # print("Shape:", waveform.shape, "Sample Rate:", sr)
# import torchaudio
# import os
# import numpy as np
# import torch.nn.functional as F

# SRC_DIR = "LibriSpeech/test-clean"
# OUT_DIR = "prepared_dataset"
# TARGET_LEN = 16000  # 1 second at 16kHz

# os.makedirs(OUT_DIR, exist_ok=True)

# for root, _, files in os.walk(SRC_DIR):
#     for fname in files:
#         if fname.endswith(".flac"):
#             path = os.path.join(root, fname)
#             waveform, sr = torchaudio.load(path)

#             # Resample to 16kHz if needed
#             if sr != 16000:
#                 resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
#                 waveform = resampler(waveform)

#             # Use only mono channel
#             waveform = waveform[0]

#             # Clip or pad to 1 second
#             if waveform.shape[0] > TARGET_LEN:
#                 waveform = waveform[:TARGET_LEN]
#             elif waveform.shape[0] < TARGET_LEN:
#                 waveform = F.pad(waveform, (0, TARGET_LEN - waveform.shape[0]))

#             # Save as .npy
#             speaker = os.path.basename(root)
#             speaker_dir = os.path.join(OUT_DIR, speaker)
#             os.makedirs(speaker_dir, exist_ok=True)
#             out_path = os.path.join(speaker_dir, fname.replace(".flac", ".npy"))
#             np.save(out_path, waveform.numpy())

# print(f"✅ Preprocessing complete! Saved to: {OUT_DIR}")



# import os
# import numpy as np

# root_dir = "/home/iclab/Moon/Audio_WM_DL_moon/x_my_project/prepared_dataset2"

# total_files = 0
# per_folder_counts = {}

# print("🔍 Scanning all subfolders in prepared_dataset...\n")

# for folder in sorted(os.listdir(root_dir)):
#     folder_path = os.path.join(root_dir, folder)
#     if not os.path.isdir(folder_path):
#         continue

#     files = sorted([f for f in os.listdir(folder_path) if f.endswith('.npy')])
#     num_files = len(files)
#     total_files += num_files
#     per_folder_counts[folder] = num_files

#     print(f"📁 Folder: {folder} - {num_files} files")

#     # Load 1 sample to show shape and amplitude range
#     if num_files > 0:
#         sample_path = os.path.join(folder_path, files[0])
#         waveform = np.load(sample_path)
#         print(f"   └─ Example file: {files[0]}")
#         print(f"   └─ Shape: {waveform.shape}, Dtype: {waveform.dtype}, Min: {waveform.min():.4f}, Max: {waveform.max():.4f}")

# print("\n📊 Total folders:", len(per_folder_counts))
# print("🎧 Total audio files:", total_files)


import os
import numpy as np

root_dir = "/home/iclab/Moon/Audio_WM_DL_moon/x_my_project/prepared_dataset2"

total_files = 0
per_folder_counts = {}

print("🔍 Scanning all subfolders in prepared_dataset2...\n")

for folder in sorted(os.listdir(root_dir)):
    folder_path = os.path.join(root_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.npy')])
    num_files = len(files)
    total_files += num_files
    per_folder_counts[folder] = num_files

    print(f"📁 Folder: {folder} - {num_files} files")

    # Load 1 sample to show shape and amplitude range
    if num_files > 0:
        sample_path = os.path.join(folder_path, files[0])
        waveform = np.load(sample_path)
        print(f"   └─ Example file: {files[0]}")
        print(f"   └─ Shape: {waveform.shape}, Dtype: {waveform.dtype}, Min: {waveform.min():.4f}, Max: {waveform.max():.4f}")

print("\n📊 Total folders:", len(per_folder_counts))
print("🎧 Total audio files:", total_files)
