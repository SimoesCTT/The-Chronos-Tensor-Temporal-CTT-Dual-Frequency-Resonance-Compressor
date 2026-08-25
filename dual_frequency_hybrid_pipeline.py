#!/usr/bin/env python3
"""
🎧 CTT HYBRID RESONANCE COMPRESSOR — CTT Wavefield + Non-Uniform Percentile Binning
Chines CTT dual-frequency temporal resonance with a non-uniform percentile quantization stage 
prior to LZMA2 Extreme compression to push ratios and preserve high structural correlation.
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
ALPHA = np.log(PHI) / (2.0 * np.pi)       # Universal temporal viscosity constant ≈ 0.0302011
TAU_W = 11e-9                             # 11 ns temporal wedge horizon
OMEGA_PLUS = 587000.0                     # Positive resonance frequency (587,000 Hz)
OMEGA_MINUS = 293500.0                    # Negative resonance frequency (293,500 Hz)

class CTTPercentileHybridCompressor:
    """
    Hybrid Compressor: Bridges CTT dual-frequency wavefield topology with 
    adaptive non-uniform percentile binning for maximized entropy packing.
    """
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
                'percentiles': [], 'shape': shape, 'packed_stream': b'', 'orig_len': n
            }
            return lzma.compress(pickle.dumps(payload, protocol=4), preset=9 | lzma.PRESET_EXTREME)
        
        scale = np.percentile(np.abs(flat), 99.9)
        if scale < 1e-8:
            scale = max_val
            
        normalized = np.clip(flat / scale, -1.0, 1.0)
        
        # =====================================================================
        # 1. CTT TEMPORALLY-CORRECTED DUAL-FREQUENCY SUPERPOSITION MAPPING
        # =====================================================================
        phase_plus  = np.arcsin(normalized) + (ALPHA * 2.0 * np.pi * OMEGA_PLUS  * TAU_W)
        phase_minus = np.arccos(normalized) + (ALPHA * 2.0 * np.pi * OMEGA_MINUS * TAU_W)
        temporal_interference = ALPHA * normalized * (OMEGA_PLUS - OMEGA_MINUS) * TAU_W
        dual_stream = (phase_plus + phase_minus) / 2.0 + temporal_interference
        
        # Temporal Wedge Filter Gate
        cascade_filter = np.cos(ALPHA * dual_stream * (2.0 * np.pi * OMEGA_PLUS) * TAU_W) > (ALPHA / (2.0 * np.pi))
        dual_stream[~cascade_filter] = 0.0
        
        min_v, max_v = float(np.min(dual_stream)), float(np.max(dual_stream))
        if max_v - min_v > 1e-8:
            norm_stream = (dual_stream - min_v) / (max_v - min_v)
        else:
            norm_stream = np.zeros_like(dual_stream)
            
        # =====================================================================
        # 2. NON-UNIFORM PERCENTILE QUANTIZATION STAGE (HYBRID SERIES STEP)
        # =====================================================================
        # Compute adaptive dynamic percentiles across the wavefield continuum
        levels = 2 ** self.bits
        if levels > 2:
            pct_bins = np.percentile(norm_stream[norm_stream > 0], np.linspace(0, 100, levels))
            pct_bins[0] = 0.0
            pct_bins[-1] = 1.0
        else:
            pct_bins = np.array([0.0, 1.0])
            
        # Digitize / quantize via non-uniform percentile thresholds
        quantized = np.digitize(norm_stream, pct_bins[1:-1]).astype(np.uint8)
        quantized = np.clip(quantized, 0, levels - 1)
        
        # Pack 4 elements per byte (2 bits each)
        padded_len = math_ceil_pad(n, 4)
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
            'percentiles': pct_bins.tolist(),
            'shape': shape,
            'packed_stream': packed_stream.tobytes(),
            'orig_len': n
        }
        
        return lzma.compress(pickle.dumps(payload, protocol=4), preset=9 | lzma.PRESET_EXTREME)
    
    def decompress(self, compressed_data):
        try:
            raw_bytes = lzma.decompress(compressed_data)
        except Exception:
            raw_bytes = compressed_data
            
        packed = pickle.loads(raw_bytes)
        
        scale = packed.get('scale', 0.0)
        min_v = packed.get('min_val', 0.0)
        max_v = packed.get('max_val', 1.0)
        pct_bins = np.array(packed.get('percentiles', [0.0, 1.0]))
        shape = packed.get('shape', ())
        packed_stream = packed.get('packed_stream', b'')
        orig_len = packed.get('orig_len', 0)
        
        if scale == 0.0 or orig_len == 0 or len(packed_stream) == 0:
            return np.zeros(shape, dtype=np.float32)
            
        # Unpack 2-bit bytes
        packed_stream = np.frombuffer(packed_stream, dtype=np.uint8)
        unpacked = np.empty(len(packed_stream) * 4, dtype=np.uint8)
        unpacked[0::4] = (packed_stream >> 6) & 0x03
        unpacked[1::4] = (packed_stream >> 4) & 0x03
        unpacked[2::4] = (packed_stream >> 2) & 0x03
        unpacked[3::4] = packed_stream & 0x03
        
        quantized = unpacked[:orig_len]
        
        # Inverse non-uniform percentile mapping back to norm_stream continuum
        if len(pct_bins) > 2:
            # Map index bins back to midpoint or threshold values
            norm_stream = np.zeros_like(quantized, dtype=np.float32)
            for idx in range(len(pct_bins) - 1):
                mask = (quantized == idx)
                norm_stream[mask] = (pct_bins[idx] + pct_bins[idx+1]) / 2.0
        else:
            norm_stream = quantized.astype(np.float32) / 3.0
            
        dual_stream = norm_stream * (max_v - min_v) + min_v
        
        # Inverse dual-frequency demodulation back to waveform continuum
        reconstructed_normalized = np.sin(2.0 * dual_stream - (ALPHA * 2.0 * np.pi * OMEGA_MINUS * TAU_W))
        reconstructed_normalized = np.nan_to_num(reconstructed_normalized, nan=0.0)
        reconstructed_normalized = np.clip(reconstructed_normalized, -1.0, 1.0)
        
        # Odd-parity sign correction
        reconstructed_normalized = -reconstructed_normalized
        
        return (reconstructed_normalized * scale).reshape(shape).astype(np.float32)

def math_ceil_pad(n, block=4):
    return (n + block - 1) // block * block

def test_live_inference(model):
    print("\n[*] Running live dummy inference test on Hybrid Pipeline ResNet-18...")
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"    Inference Output Shape: {output.shape}")
    print(f"    Predicted Class Index:  {output.argmax(dim=1).item()}")
    print("    Success: Hybrid model successfully executed forward pass!")

def run_resnet_hybrid_pipeline():
    print("=" * 70)
    print("🚀 CTT-PERCENTILE HYBRID RESONANCE PIPELINE — ResNet-18 Evaluation Suite")
    print(f"    ω+ = {OMEGA_PLUS} Hz | ω- = {OMEGA_MINUS} Hz | Series: CTT Wavefield + Adaptive Percentiles")
    print("=" * 70)
    
    print("[*] Loading ResNet-18 model weights from torchvision...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    state_dict = model.state_dict()
    
    compressor = CTTPercentileHybridCompressor(target_bits=2)
    
    compressed_layers = {}
    total_orig = total_comp = 0
    
    print("[*] Compressing all layers using CTT-Percentile Hybrid series...")
    t0 = time.time()
    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy()
        comp = compressor.compress(arr)
        compressed_layers[name] = comp
        total_orig += tensor.nbytes
        total_comp += len(comp)
    compress_time = time.time() - t0
    
    ratio = total_orig / max(1, total_comp)
    
    print("[*] Decompressing and evaluating structural correlation...")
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
    print("📊 CTT HYBRID BENCHMARK RESULTS")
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
    run_resnet_hybrid_pipeline()
