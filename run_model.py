from silentcipher_wrapper import SilentCipherWrapper
import torch

# Dummy STFT magnitude [Batch, 1, Freq, Time]
dummy_mag = torch.randn(4, 1, 1025, 128)

# Dummy watermark message [Batch, 1, 36]
dummy_msg = torch.randint(0, 2, (4, 1, 36)).float()

# Initialize model
model = SilentCipherWrapper(message_dim=36)

# Run the model
watermarked_mag, recovered_msg = model(dummy_mag, dummy_msg)

print("✅ Watermarked STFT shape:", watermarked_mag.shape)
print("✅ Recovered message shape:", recovered_msg.shape)
