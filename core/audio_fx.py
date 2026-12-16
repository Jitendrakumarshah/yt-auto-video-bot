import wave
import numpy as np

def generate_bgm(out_path: str, duration: float, category: str, scene_timeline=None):
    """
    Generates dynamic, story-adaptive background music synchronized to each scene's mood.
    scene_timeline: list of dicts [{"start": float, "end": float, "mood": str, "scene_type": str}, ...]
    """
    sr = 22050
    n_samples = int(duration * sr)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(123)
    audio = np.zeros(n_samples, dtype=np.float64)

    if not scene_timeline:
        scene_timeline = [{"start": 0.0, "end": duration, "mood": "suspense" if category == "horror" else "happy", "scene_type": "normal"}]

    for seg in scene_timeline:
        s_idx = max(0, int(seg["start"] * sr))
        e_idx = min(n_samples, int(seg["end"] * sr))
        if e_idx <= s_idx:
            continue

        seg_len = e_idx - s_idx
        st = np.linspace(0, seg_len / sr, seg_len, endpoint=False)
        mood = seg.get("mood", "suspense" if category == "horror" else "happy").lower()
        s_type = seg.get("scene_type", "normal")

        if category == "horror":
            if mood == "chase":
                # Fast anxious heartbeat + rising synth pulse
                drone = 0.22 * np.sin(2 * np.pi * 55 * st)
                beat_phase = (st * 2.4) % 1.0
                heartbeat = 0.32 * np.exp(-24 * beat_phase) * np.sin(2 * np.pi * 45 * st)
                tension = 0.10 * np.sin(2 * np.pi * (220 + 18 * st) * st)
                seg_audio = drone + heartbeat + tension

            elif mood == "sad":
                # Eerie, lonely minor-key music box / piano notes
                notes = [220.0, 261.63, 246.94, 196.00]
                step = int(sr * 0.85)
                piano = np.zeros(seg_len)
                for i in range(0, seg_len, step):
                    freq = notes[(i // step) % len(notes)]
                    chunk = min(step, seg_len - i)
                    ct = np.linspace(0, chunk / sr, chunk, endpoint=False)
                    piano[i:i+chunk] = 0.16 * np.exp(-2.5 * ct) * np.sin(2 * np.pi * freq * ct)
                wind = rng.normal(0, 0.025, seg_len)
                seg_audio = piano + wind

            else:
                # 'suspense' or 'jumpscare': Deep sub-bass drone + clock tick + cold wind
                drone = 0.20 * np.sin(2 * np.pi * 46 * st) + 0.14 * np.sin(2 * np.pi * 49.5 * st)
                wind = rng.normal(0, 0.035, seg_len) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * st))
                tick_phase = (st * 1.0) % 1.0
                clock_tick = 0.12 * np.exp(-45 * tick_phase) * np.sin(2 * np.pi * 880 * st)
                seg_audio = drone + wind + clock_tick

            # Climax / Jumpscare sudden horror screech + sub-bass impact
            if s_type == "jumpscare" or mood == "jumpscare":
                js_offset = int(min(1.1, (seg_len / sr) * 0.30) * sr)
                js_end = min(seg_len, js_offset + int(1.5 * sr))
                if js_end > js_offset:
                    jt = np.linspace(0, (js_end - js_offset) / sr, js_end - js_offset)
                    env = np.exp(-2.5 * jt)
                    screech = (
                        0.48 * np.sin(2 * np.pi * (950 - 280 * jt) * jt + 9 * np.sin(2 * np.pi * 36 * jt))
                        + 0.30 * np.sin(2 * np.pi * (1420 - 420 * jt) * jt)
                        + 0.42 * np.sin(2 * np.pi * 36 * jt)
                    ) * env
                    seg_audio[js_offset:js_end] += screech

        else:
            # Kids / Story-adaptive cheerful or emotional score
            if mood == "suspense":
                notes = [293.66, 311.13, 293.66, 261.63]
                tempo = 0.55
            elif mood == "emotional":
                notes = [261.63, 246.94, 220.00, 196.00]
                tempo = 0.75
            elif mood == "adventure":
                notes = [392.00, 440.00, 523.25, 587.33, 523.25, 440.00]
                tempo = 0.32
            else:
                notes = [261.63, 329.63, 392.00, 523.25, 392.00, 329.63]
                tempo = 0.42

            step = int(sr * tempo)
            melody = np.zeros(seg_len)
            for i in range(0, seg_len, step):
                freq = notes[(i // step) % len(notes)]
                chunk = min(step, seg_len - i)
                ct = np.linspace(0, chunk / sr, chunk, endpoint=False)
                melody[i:i+chunk] = 0.15 * np.exp(-3.8 * ct) * (
                    np.sin(2 * np.pi * freq * ct) + 0.35 * np.sin(2 * np.pi * freq * 2 * ct)
                )
            seg_audio = melody

        # Smooth 0.15s crossfade at scene boundaries so music transitions naturally
        fade_samples = min(int(0.15 * sr), seg_len // 3)
        if fade_samples > 0:
            seg_audio[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples)
            seg_audio[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples)

        audio[s_idx:e_idx] += seg_audio

    audio = np.clip(audio, -0.95, 0.95)
    pcm = (audio * 32767).astype(np.int16)

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
