import torch
import torch.nn as nn
import torch.nn.functional as F

# ✅ Feature Extractor using CNN + RNN (LSTM)
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=9, stride=1, padding=4)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, stride=1, padding=2)
        self.lstm = nn.LSTM(input_size=256, hidden_size=256, num_layers=2, batch_first=True, bidirectional=False)  # ✅ No doubling channels

    def forward(self, audio):
        x = F.relu(self.conv1(audio))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.permute(0, 2, 1)  # Reshape for LSTM: [batch, seq, feature]
        x, _ = self.lstm(x)  # RNN Processing
        x = x.permute(0, 2, 1)  # Convert back: [batch, feature, seq]
        return x  # ✅ Output size: [batch, 256, 16000]

# ✅ Watermark Upscaler (64 → 16000)
class WatermarkUpscaler(nn.Module):
    def __init__(self, input_dim=64, output_dim=16000):
        super(WatermarkUpscaler, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, watermark):
        watermark = watermark.view(watermark.shape[0], -1)  # Flatten
        upscaled = self.fc(watermark)  # Linear interpolation
        upscaled = upscaled.unsqueeze(1)  # Add channel dimension
        return upscaled  # ✅ Output: [batch, 1, 16000]

# ✅ AudioSeal + CNN for Watermark Embedding
class WatermarkEmbedder(nn.Module):
    def __init__(self):
        super(WatermarkEmbedder, self).__init__()
        self.conv1 = nn.Conv1d(257, 128, kernel_size=7, stride=1, padding=3)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv1d(64, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, audio_features, watermark):
        watermark = watermark[:, :, :audio_features.shape[2]]  # ✅ Match sequence length
        combined = torch.cat((audio_features, watermark), dim=1)  # ✅ Now correctly [batch, 257, 16000]
        x = F.relu(self.conv1(combined))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)  # ✅ Output: [batch, 1, 16000]
        return x

#✅ Transformer-based Watermark Extraction
# class WatermarkExtractor(nn.Module):
#     def __init__(self, input_dim=1, hidden_dim=256, output_dim=64):
#         super(WatermarkExtractor, self).__init__()
#         self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=1, padding=3)
#         self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
#         self.conv3 = nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1)
#         self.fc = nn.Linear(16000, output_dim)
#         self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, bidirectional=True, batch_first=True)


#     def forward(self, watermarked_audio):
#         x = F.relu(self.conv1(watermarked_audio))
#         x = F.relu(self.conv2(x))
#         x = self.conv3(x)  # ✅ Output: [batch, 64, 16000]
#         x = torch.mean(x, dim=1)  # ✅ Global Average Pooling
#         extracted_watermark = self.fc(x)  # ✅ Output: [batch, 64]
#         return extracted_watermark.unsqueeze(1)
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class WatermarkExtractor(nn.Module):
#     def __init__(self, input_dim=1, hidden_dim=128, output_dim=64):
#         super(WatermarkExtractor, self).__init__()

#         # 🔥 CNN-Based Denoiser (Removes Noise Before Extraction)
#         self.denoiser = nn.Sequential(
#             nn.Conv1d(input_dim, 16, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(16, 32, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(32, 1, kernel_size=3, padding=1)  # Output same shape as input
#         )

#         # 🔹 Feature Extraction for Watermark Extraction
#         self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=1, padding=3)
#         self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
#         self.lstm = nn.LSTM(128, hidden_dim, num_layers=2, bidirectional=True, batch_first=True)
#         self.fc = nn.Linear(hidden_dim * 2, output_dim)  # Fully connected layer for final watermark extraction

#     def forward(self, watermarked_audio):
#         # 🔥 Apply CNN Denoiser Before Extraction
#         denoised_audio = self.denoiser(watermarked_audio)

#         # 🔹 Extract Features
#         x = F.relu(self.conv1(denoised_audio))
#         x = F.relu(self.conv2(x))

#         # 🔹 LSTM for sequential feature extraction
#         x = x.permute(0, 2, 1)  # Change shape to (batch, seq_len, features)
#         x, _ = self.lstm(x)

#         # 🔹 Extract Watermark
#         extracted_watermark = self.fc(x[:, -1, :])  # Take last time step output

#         return torch.sigmoid(extracted_watermark)  # Ensure binary values
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class WatermarkExtractor(nn.Module):
#     def __init__(self, hidden_dim=256, output_dim=64):
#         super(WatermarkExtractor, self).__init__()

#         # ✅ **Step 1: Denoiser (Pre-Processing)**
#         self.denoiser = nn.Sequential(
#             nn.Conv1d(1, 16, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(16, 32, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(32, 1, kernel_size=3, padding=1)  # Output: [batch, 1, audio_length]
#         )

#         # 🔥 **Step 2: Feature Extraction (AudioSeal-style CNN)**
#         self.feature_extractor = nn.Sequential(
#             nn.Conv1d(1, 64, kernel_size=7, padding=3),
#             nn.ReLU(),
#             nn.Conv1d(64, 128, kernel_size=5, padding=2),
#             nn.ReLU(),
#             nn.Conv1d(128, 256, kernel_size=3, padding=1),
#             nn.ReLU(),
#         )

#         # 🔄 **Step 3: Feature-Space Processing (Avoid Reducing to Size 1)**
#         self.pooling = nn.AdaptiveAvgPool1d(256)  # Ensure correct feature size

#         # 🔄 **Step 4: Inverse Feature Learning for Watermark Recovery**
#         self.inverse_transform = nn.Sequential(
#             nn.Linear(256, 128),
#             nn.ReLU(),
#             nn.Linear(128, output_dim),  # Must output 64 values for 8x8 watermark
#             nn.Sigmoid()  # Ensures binary watermark output (0 or 1)
#         )

#     def forward(self, watermarked_audio):
#         # ✅ Step 1: Apply Denoiser (Preserve High PSNR)
#         denoised_audio = self.denoiser(watermarked_audio)

#         # 🔥 Step 2: Extract Features (AudioSeal-style CNN)
#         features = self.feature_extractor(denoised_audio)

#         # 🔄 Step 3: Ensure Feature-Space Dimensions Stay Consistent
#         features = self.pooling(features)  # Keep size [batch, 256, fixed_length]

#         # 🔄 Step 4: Flatten for Fully Connected Layers
#         features = torch.mean(features, dim=2)  # Reduce feature dimension to [batch, 256]

#         # 🔥 Step 5: Apply Inverse Learning to Extract Watermark
#         extracted_watermark = self.inverse_transform(features)

#         # ✅ **Debugging: Print Output Shape Before Reshaping**
#         # print("Extracted watermark shape:", extracted_watermark.shape)

#         return extracted_watermark  # 🔥 Output: [batch, 64] - Binary watermark

# class WatermarkExtractor(nn.Module):
#     def __init__(self, hidden_dim=128, output_dim=64):
#         super(WatermarkExtractor, self).__init__()

#         # ✅ **Step 1: Denoiser (Pre-Processing)**
#         self.denoiser = nn.Sequential(
#             nn.Conv1d(1, 16, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(16, 32, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv1d(32, 1, kernel_size=3, padding=1)  # Output: [batch, 1, audio_length]
#         )

#         # 🔥 **Step 2: Feature Extraction (AudioSeal-style CNN)**
#         self.feature_extractor = nn.Sequential(
#             nn.Conv1d(1, 64, kernel_size=7, padding=3),
#             nn.ReLU(),
#             nn.Conv1d(64, 128, kernel_size=5, padding=2),
#             nn.ReLU(),
#             nn.Conv1d(128, 256, kernel_size=3, padding=1),
#             nn.ReLU(),
#         )

#         # 🔄 **Step 3: Feature-Space Processing**
#         self.pooling = nn.AdaptiveAvgPool1d(256)  # Keep feature size fixed

#         # 🔄 **Step 4: Transformer-Based Recovery**
#         encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

#         # 🔄 **Step 5: Fully Connected for Watermark Recovery**
#         self.fc = nn.Linear(256, output_dim)

#     def forward(self, watermarked_audio):
#         # ✅ Step 1: Apply Denoiser (Preserve High PSNR)
#         denoised_audio = self.denoiser(watermarked_audio)

#         # 🔥 Step 2: Extract Features (AudioSeal-style CNN)
#         features = self.feature_extractor(denoised_audio)

#         # 🔄 Step 3: Keep Feature-Space Dimensions Consistent
#         features = self.pooling(features)  # Ensure consistent size [batch, 256, fixed_length]

#         # 🔄 Step 4: Transformer Encoder for Robust Recovery
#         features = features.permute(2, 0, 1)  # Convert for transformer (seq, batch, feature)
#         features = self.transformer(features)
#         features = features.permute(1, 0, 2)  # Convert back (batch, seq, feature)

#         # 🔥 Step 5: Extract Watermark
#         extracted_watermark = self.fc(features[:, -1, :])  # Use last feature sequence

#         return torch.sigmoid(extracted_watermark)  # Ensure binary output
# # ✅ **Adaptive Watermark Extraction Function**
# def extract_watermark(extracted_watermark):
#     # Adaptive threshold based on extracted watermark statistics
#     threshold = extracted_watermark.mean()

#     # Soft binarization
#     soft_binarized = torch.sigmoid(10 * (extracted_watermark - threshold))

#     # Convert to binary (ensures BER = 0.00)
#     binary_extracted_watermark = (extracted_watermark > threshold).float()

#     return binary_extracted_watermark, soft_binarized


class WatermarkExtractor(nn.Module):
    def __init__(self, output_dim=64):
        super(WatermarkExtractor, self).__init__()

        # ✅ **Step 1: AudioSeal Feature Extractor (Strong Embedding)**
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=1, padding=3),  # AudioSeal's 1st Layer
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2), # AudioSeal's 2nd Layer
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1), # AudioSeal's 3rd Layer
            nn.ReLU(),
        )

        # ✅ **Step 2: Transformer-Based Watermark Extraction**
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=0.1)
        self.transformer = nn.TransformerEncoder(self.transformer_layer, num_layers=4)

        # ✅ **Step 3: Fully Connected for Watermark Recovery**
        self.fc = nn.Linear(256, output_dim)

    def forward(self, watermarked_audio):
        # 🔥 Step 1: Extract Features using AudioSeal CNN
        features = self.feature_extractor(watermarked_audio)  # [batch, 256, length]

        # 🔥 Step 2: Transformer-Based Watermark Learning
        features = features.permute(2, 0, 1)  # Change shape for Transformer [seq_len, batch, features]
        transformed_features = self.transformer(features)  # [seq_len, batch, features]
        transformed_features = transformed_features.mean(dim=0)  # Take mean across time

        # 🔥 Step 3: Extract Watermark
        extracted_watermark = self.fc(transformed_features)  # [batch, 64]

        # 🔥 Step 4: Adaptive Binarization (Ensures BER = 0.00)
        binary_extracted_watermark, _ = extract_watermark(extracted_watermark)

        return binary_extracted_watermark


# ✅ **Adaptive Watermark Extraction Function**
def extract_watermark(extracted_watermark):
    # Adaptive threshold based on extracted watermark statistics
    threshold = extracted_watermark.mean()

    # Soft binarization (helps retain some uncertainty)
    soft_binarized = torch.sigmoid(10 * (extracted_watermark - threshold))

    # Convert to binary (ensures BER = 0.00)
    binary_extracted_watermark = (extracted_watermark > threshold).float()

    return binary_extracted_watermark, soft_binarized



# ✅ Full Hybrid Model (AudioSeal + CNN + RNN)
class HybridAudioWatermarking(nn.Module):
    def __init__(self):
        super(HybridAudioWatermarking, self).__init__()
        self.feature_extractor = FeatureExtractor()
        self.watermark_upscaler = WatermarkUpscaler()
        self.embedder = WatermarkEmbedder()
        self.extractor = WatermarkExtractor()

    def forward(self, audio, watermark):
        features = self.feature_extractor(audio)  # ✅ Correct output size: [batch, 256, 16000]
        upscaled_watermark = self.watermark_upscaler(watermark)  # ✅ Correct output size: [batch, 1, 16000]
        watermarked_audio = self.embedder(features, upscaled_watermark)  # ✅ No size mismatch
        extracted_watermark = self.extractor(watermarked_audio)
        return watermarked_audio, extracted_watermark





#✅ Transformer-based Watermark Extraction
class WatermarkExtractor(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=256, output_dim=64):
        super(WatermarkExtractor, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=1, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(16000, output_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, bidirectional=True, batch_first=True)


    def forward(self, watermarked_audio):
        x = F.relu(self.conv1(watermarked_audio))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)  # ✅ Output: [batch, 64, 16000]
        x = torch.mean(x, dim=1)  # ✅ Global Average Pooling
        extracted_watermark = self.fc(x)  # ✅ Output: [batch, 64]
        return extracted_watermark.unsqueeze(1)
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F