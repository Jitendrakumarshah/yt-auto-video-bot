import wave
import numpy as np


def _apply_sfx(seg_audio: np.ndarray, sfx: str, sr: int, rng: np.random.Generator):
    seg_len = len(seg_audio)
    if seg_len < int(0.5 * sr):
        return seg_audio

    sfx = (sfx or "none").lower().strip()

    if sfx == "thunder":
        # Low rolling thunder rumble + sharp crack
        start = int(min(0.8, (seg_len / sr) * 0.20) * sr)
        dur = min(seg_len - start, int(2.6 * sr))
        if dur > 0:
            tt = np.linspace(0, dur / sr, dur, endpoint=False)
            rumble = rng.normal(0, 0.35, dur) * np.exp(-1.4 * tt)
            sub = 0.28 * np.sin(2 * np.pi * (62 - 18 * tt / 2.6) * tt) * np.exp(-1.2 * tt)
            seg_audio[start:start + dur] += (rumble + sub) * 0.65

    elif sfx == "footsteps":
        # Slow eerie footsteps walking on dry ground
        step_gap = int(0.65 * sr)
        step_dur = int(0.12 * sr)
        for pos in range(int(0.4 * sr), seg_len - step_dur, step_gap):
            ft = np.linspace(0, step_dur / sr, step_dur, endpoint=False)
            thud = 0.24 * np.exp(-28 * ft) * np.sin(2 * np.pi * 110 * ft)
            crunch = rng.normal(0, 0.08, step_dur) * np.exp(-22 * ft)
            seg_audio[pos:pos + step_dur] += thud + crunch

    elif sfx == "door":
        # Creaky wooden door sweep
        start = int(min(0.6, (seg_len / sr) * 0.25) * sr)
        dur = min(seg_len - start, int(1.2 * sr))
        if dur > 0:
            dt = np.linspace(0, dur / sr, dur, endpoint=False)
            creak = 0.14 * np.sin(2 * np.pi * (340 + 180 * dt + 25 * np.sin(2 * np.pi * 14 * dt)) * dt)
            env = np.sin(np.pi * dt / (dur / sr))
            seg_audio[start:start + dur] += creak * env

    elif sfx == "scream":
        # Distant haunting shriek
        start = int(min(1.0, (seg_len / sr) * 0.35) * sr)
        dur = min(seg_len - start, int(1.4 * sr))
        if dur > 0:
            st = np.linspace(0, dur / sr, dur, endpoint=False)
            env = np.exp(-1.8 * st) * np.minimum(1.0, st * 15)
            shriek = (
                0.22 * np.sin(2 * np.pi * (880 - 240 * st) * st + 6 * np.sin(2 * np.pi * 24 * st))
                + 0.14 * np.sin(2 * np.pi * (1320 - 300 * st) * st)
            ) * env
            seg_audio[start:start + dur] += shriek

    elif sfx == "wind":
        # Extra cold gust howl
        wt = np.linspace(0, seg_len / sr, seg_len, endpoint=False)
        gust = rng.normal(0, 0.04, seg_len) * (0.4 + 0.6 * np.sin(2 * np.pi * 0.45 * wt) ** 2)
        seg_audio += gust

    return seg_audio


def generate_bgm(out_path: str, duration: float, category: str, scene_timeline=None):
    """
    Generates dynamic, story-adaptive background music + horror SFX synchronized to each scene.
    scene_timeline: [{"start": float, "end": float, "mood": str, "scene_type": str, "sfx": str}, ...]
    """
    sr = 22050
    n_samples = max(1, int(duration * sr))
    rng = np.random.default_rng(123)
    audio = np.zeros(n_samples, dtype=np.float64)

    if not scene_timeline:
        scene_timeline = [{
            "start": 0.0,
            "end": duration,
            "mood": "suspense" if category == "horror" else "happy",
            "scene_type": "normal",
            "sfx": "wind" if category == "horror" else "none",
        }]

    for seg in scene_timeline:
        s_idx = max(0, int(seg["start"] * sr))
        e_idx = min(n_samples, int(seg["end"] * sr))
        if e_idx <= s_idx:
            continue

        seg_len = e_idx - s_idx
        st = np.linspace(0, seg_len / sr, seg_len, endpoint=False)
        mood = seg.get("mood", "suspense" if category == "horror" else "happy").lower()
        s_type = seg.get("scene_type", "normal")
        sfx = seg.get("sfx", "none")

        if category == "horror":
            if mood == "chase":
                drone = 0.20 * np.sin(2 * np.pi * 55 * st)
                beat_phase = (st * 2.4) % 1.0
                heartbeat = 0.30 * np.exp(-24 * beat_phase) * np.sin(2 * np.pi * 45 * st)
                tension = 0.08 * np.sin(2 * np.pi * (220 + 18 * st) * st)
                seg_audio = (drone + heartbeat + tension) * 0.60

            elif mood == "sad":
                notes = [220.0, 261.63, 246.94, 196.00]
                step = int(sr * 0.85)
                piano = np.zeros(seg_len)
                for i in range(0, seg_len, step):
                    freq = notes[(i // step) % len(notes)]
                    chunk = min(step, seg_len - i)
                    ct = np.linspace(0, chunk / sr, chunk, endpoint=False)
                    piano[i:i + chunk] = 0.16 * np.exp(-2.5 * ct) * np.sin(2 * np.pi * freq * ct)
                wind = rng.normal(0, 0.02, seg_len)
                seg_audio = (piano + wind) * 0.60

            else:
                drone = 0.18 * np.sin(2 * np.pi * 46 * st) + 0.12 * np.sin(2 * np.pi * 49.5 * st)
                wind = rng.normal(0, 0.03, seg_len) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * st))
                tick_phase = (st * 1.0) % 1.0
                clock_tick = 0.10 * np.exp(-45 * tick_phase) * np.sin(2 * np.pi * 880 * st)
                seg_audio = (drone + wind + clock_tick) * 0.55

            # Optional scene SFX overlay
            seg_audio = _apply_sfx(seg_audio, sfx, sr, rng)

            # Climax / Jumpscare sudden screech + sub-bass impact
            if s_type == "jumpscare" or mood == "jumpscare":
                js_offset = int(min(1.1, (seg_len / sr) * 0.30) * sr)
                js_end = min(seg_len, js_offset + int(1.5 * sr))
                if js_end > js_offset:
                    jt = np.linspace(0, (js_end - js_offset) / sr, js_end - js_offset)
                    env = np.exp(-2.5 * jt)
                    screech = (
                        0.45 * np.sin(2 * np.pi * (950 - 280 * jt) * jt + 9 * np.sin(2 * np.pi * 36 * jt))
                        + 0.28 * np.sin(2 * np.pi * (1420 - 420 * jt) * jt)
                        + 0.40 * np.sin(2 * np.pi * 36 * jt)
                    ) * env
                    seg_audio[js_offset:js_end] += screech

        else:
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
                melody[i:i + chunk] = 0.14 * np.exp(-3.8 * ct) * (
                    np.sin(2 * np.pi * freq * ct) + 0.35 * np.sin(2 * np.pi * freq * 2 * ct)
                )
            seg_audio = melody * 0.65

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
