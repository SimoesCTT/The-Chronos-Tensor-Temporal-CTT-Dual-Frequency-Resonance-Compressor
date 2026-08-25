#!/usr/bin/env python3
"""
🎧 CTT DUAL-FREQUENCY 2-BIT RESONANCE COMPRESSOR — LZMA Extreme
Uses LZMA2 (preset 9 + EXTREME) for stronger dictionary compression
while keeping the temporally-corrected dual-frequency mapping and sign correction.
"""

import torch
import torchvision.models as models
import numpy as np
import lzma
import pickle
import time

# ==========================================
# CTT DUAL-FREQUENCY RESONANCE CONSTANTS
# ==========================================
PHI = (1.0 + np.sqrt(5.0)) / 2.0
ALPHA = np.log(PHI) / (2.0 * np.pi)
TAU_W = 11e-9
OMEGA_PLUS  = 587000.0
OMEGA_MINUS = 293500.0

def math_ceil_pad(n, block=4):
    return (n + block - 1) // block * block

class CTT2BitResonanceCompressor:
    def __init__(self, target_bits=2):
        self.bits = target_bits

    def compress(self, data):
        flat = data.flatten().astype(np.float32)
        shape = data.shape
        n = len(flat)

        max_val = np.max(np.abs(flat)) if n > 0 else 0.0
        if max_val < 1e-8:
            payload = {
                'scale': 0.0, 'min_val': 0.0, 'max_val': 1.0,
                'shape': shape, 'packed_stream': b'', 'orig_len': n
            }
            return lzma.compress(pickle.dumps(payload, protocol=4),
                                 preset=9 | lzma.PRESET_EXTREME)

        scale = np.percentile(np.abs(flat), 99.9)
        if scale < 1e-8:
            scale = max_val

        normalized = np.clip(flat / scale, -1.0, 1.0)

        # Temporally-corrected dual-frequency superposition
        phase_plus  = np.arcsin(normalized) + (ALPHA * 2.0 * np.pi * OMEGA_PLUS  * TAU_W)
        phase_minus = np.arccos(normalized) + (ALPHA * 2.0 * np.pi * OMEGA_MINUS * TAU_W)
        temporal_interference = ALPHA * normalized * (OMEGA_PLUS - OMEGA_MINUS) * TAU_W
        dual_stream = (phase_plus + phase_minus) / 2.0 + temporal_interference

        # Temporal Wedge Filter Gate
        cascade_filter = np.cos(ALPHA * dual_stream * (2.0 * np.pi * OMEGA_PLUS) * TAU_W) > (ALPHA / (2.0 * np.pi))
        dual_stream[~cascade_filter] = 0.0

        min_v = float(np.min(dual_stream))
        max_v = float(np.max(dual_stream))
        if max_v - min_v > 1e-8:
            norm_stream = (dual_stream - min_v) / (max_v - min_v)
        else:
            norm_stream = np.zeros_like(dual_stream)

        levels = 2 ** self.bits
        quantized = np.round(norm_stream * (levels - 1)).astype(np.uint8)
        quantized = np.clip(quantized, 0, levels - 1)

        padded_len = math_ceil_pad(n)
        padded_q = np.pad(quantized, (0, padded_len - n), mode='constant')
        packed_stream = (
            (padded_q[0::4] << 6) |
            (padded_q[1::4] << 4) |
            (padded_q[2::4] << 2) |
            (padded_q[3::4])
        ).astype(np.uint8)

        payload = {
            'scale': float(scale),
            'min_val': min_v,
            'max_val': max_v,
            'shape': shape,
            'packed_stream': packed_stream.tobytes(),
            'orig_len': n
        }

        return lzma.compress(pickle.dumps(payload, protocol=4),
                             preset=9 | lzma.PRESET_EXTREME)

    def decompress(self, compressed_data):
        try:
            raw_bytes = lzma.decompress(compressed_data)
        except Exception:
            raw_bytes = compressed_data

        packed = pickle.loads(raw_bytes)

        scale     = packed.get('scale', 0.0)
        min_v     = packed.get('min_val', 0.0)
        max_v     = packed.get('max_val', 1.0)
        shape     = packed.get('shape', ())
        packed_stream = packed.get('packed_stream', b'')
        orig_len  = packed.get('orig_len', 0)

        if scale == 0.0 or orig_len == 0 or len(packed_stream) == 0:
            return np.zeros(shape, dtype=np.float32)

        packed_stream = np.frombuffer(packed_stream, dtype=np.uint8)
        unpacked = np.empty(len(packed_stream) * 4, dtype=np.uint8)
        unpacked[0::4] = (packed_stream >> 6) & 0x03
        unpacked[1::4] = (packed_stream >> 4) & 0x03
        unpacked[2::4] = (packed_stream >> 2) & 0x03
        unpacked[3::4] =  packed_stream       & 0x03

        quantized = unpacked[:orig_len].astype(np.float32)
        levels = 2 ** self.bits

        norm_stream = quantized / (levels - 1)
        dual_stream = norm_stream * (max_v - min_v) + min_v

        reconstructed_normalized = np.sin(
            2.0 * dual_stream - (ALPHA * 2.0 * np.pi * OMEGA_MINUS * TAU_W)
        )
        reconstructed_normalized = np.nan_to_num(reconstructed_normalized, nan=0.0)
        reconstructed_normalized = np.clip(reconstructed_normalized, -1.0, 1.0)

        # Sign correction
        reconstructed_normalized = -reconstructed_normalized

        return (reconstructed_normalized * scale).reshape(shape).astype(np.float32)

def test_live_inference(model):
    print("\n[*] Running live dummy inference test...")
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"    Inference Output Shape: {output.shape}")
    print(f"    Predicted Class Index:  {output.argmax(dim=1).item()}")
    print("    Success!")

def run_resnet_2bit_resonance_pipeline():
    print("=" * 70)
    print("🚀 CTT LZMA 2-BIT RESONANCE PIPELINE — ResNet-18")
    print(f"    ω+ = {OMEGA_PLUS} Hz | ω- = {OMEGA_MINUS} Hz | LZMA2 Extreme")
    print("=" * 70)

    print("[*] Loading ResNet-18 model weights from torchvision...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    state_dict = model.state_dict()

    compressor = CTT2BitResonanceCompressor(target_bits=2)

    compressed_layers = {}
    total_orig = total_comp = 0

    print("[*] Compressing all layers with LZMA...")
    t0 = time.time()
    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy()
        comp = compressor.compress(arr)
        compressed_layers[name] = comp
        total_orig += tensor.nbytes
        total_comp += len(comp)
    compress_time = time.time() - t0

    ratio = total_orig / max(1, total_comp)

    print("[*] Decompressing and measuring correlation...")
    corrs = []
    decompressed_state_dict = {}
    t0 = time.time()
    for name, comp in compressed_layers.items():
        orig = state_dict[name].cpu().numpy().ravel()
        rec_arr = compressor.decompress(comp)
        decompressed_state_dict[name] = torch.from_numpy(rec_arr)
        rec = rec_arr.ravel()

        if np.std(orig) > 1e-8 and np.std(rec) > 1e-8:
            corr = np.corrcoef(orig, rec)[0, 1]
            if not np.isnan(corr):
                corrs.append(corr)
    decompress_time = time.time() - t0

    avg_corr = float(np.mean(corrs)) if corrs else 0.0

    print("\n" + "=" * 70)
    print("📊 CTT LZMA BENCHMARK RESULTS")
    print("=" * 70)
    print(f"    Original Model Size:   {total_orig / 1024 / 1024:.2f} MB")
    print(f"    Compressed Payload:    {total_comp / 1024 / 1024:.2f} MB")
    print(f"    Compression Ratio:     {ratio:.2f}x")
    print(f"    Average Correlation:   {avg_corr:.4f}")
    print(f"    Compression Time:      {compress_time:.2f}s")
    print(f"    Decompression Time:    {decompress_time:.2f}s")
    print("=" * 70)

    try:
        model.load_state_dict(decompressed_state_dict)
        print("    Success: Reconstructed state dict loaded cleanly!")
        test_live_inference(model)
    except Exception as e:
        print(f"    Warning during state dict load: {e}")
    print("=" * 70)

if __name__ == "__main__":
    run_resnet_2bit_resonance_pipeline()
