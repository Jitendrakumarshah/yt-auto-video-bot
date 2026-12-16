import wave
import numpy as np

def generate_bgm(out_path: str, duration: float, category: str, jumpscare_times=None):
    sr = 22050
    n_samples = int(duration * sr)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(123)

    if category == "horror":
        drone = 0.20 * np.sin(2 * np.pi * 48 * t) + 0.13 * np.sin(2 * np.pi * 51.5 * t)
        shimmer = 0.05 * np.sin(2 * np.pi * 310 * t + 3.0 * np.sin(2 * np.pi * 0.4 * t))
        wind = rng.normal(0, 0.035, n_samples) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.22 * t))

        beat_phase = (t * 1.15) % 1.0
        heartbeat = 0.22 * np.exp(-28 * beat_phase) * np.sin(2 * np.pi * 42 * t)

        audio = drone + shimmer + wind + heartbeat

        if jumpscare_times:
            for js_start in jumpscare_times:
                s_idx = int(js_start * sr)
                e_idx = min(n_samples, int((js_start + 1.4) * sr))
                if e_idx > s_idx:
                    seg_t = np.linspace(0, (e_idx - s_idx) / sr, e_idx - s_idx)
                    env = np.exp(-2.8 * seg_t)
                    screech = (
                        0.50 * np.sin(2 * np.pi * (920 - 260 * seg_t) * seg_t + 8 * np.sin(2 * np.pi * 35 * seg_t))
                        + 0.30 * np.sin(2 * np.pi * (1380 - 400 * seg_t) * seg_t)
                        + 0.40 * np.sin(2 * np.pi * 38 * seg_t)
                    ) * env
                    audio[s_idx:e_idx] += screech
    else:
        notes = [261.63, 329.63, 392.00, 523.25, 392.00, 329.63]
        step = int(sr * 0.45)
        melody = np.zeros(n_samples)
        for i in range(0, n_samples, step):
            freq = notes[(i // step) % len(notes)]
            seg_len = min(step, n_samples - i)
            st = np.linspace(0, seg_len / sr, seg_len, endpoint=False)
            env = np.exp(-4.0 * st)
            melody[i:i+seg_len] = 0.14 * env * np.sin(2 * np.pi * freq * st)
        audio = melody

    audio = np.clip(audio, -0.95, 0.95)
    pcm = (audio * 32767).astype(np.int16)

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
