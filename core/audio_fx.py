import numpy as np
import soundfile as sf

def generate_bgm(out_path: str, duration: float, category: str, sr: int = 22050):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    if category == "horror":
        drone = 0.25 * np.sin(2 * np.pi * 55 * t) + 0.15 * np.sin(2 * np.pi * 58.5 * t)
        pulse = (np.sin(2 * np.pi * 1.1 * t) > 0.85).astype(float) * np.sin(2 * np.pi * 45 * t) * 0.4
        audio = (drone + pulse) * 0.18
    else:
        notes = [523.25, 587.33, 659.25, 783.99, 880.00, 783.99, 659.25, 587.33]
        beat_len = int(sr * 0.4)
        audio = np.zeros_like(t)
        for i in range(0, len(t), beat_len):
            freq = notes[(i // beat_len) % len(notes)]
            chunk_t = np.linspace(0, beat_len / sr, min(beat_len, len(t) - i), endpoint=False)
            env = np.exp(-5 * chunk_t)
            audio[i:i+len(chunk_t)] = 0.25 * env * np.sin(2 * np.pi * freq * chunk_t)
        audio *= 0.14
    sf.write(out_path, audio.astype(np.float32), sr)
