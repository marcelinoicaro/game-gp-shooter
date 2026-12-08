"""Procedural synthwave soundtrack and SFX synthesis using pure Python + Pygame."""

from __future__ import annotations

from array import array
import math
import random
from typing import Dict, Optional

import pygame


SAMPLE_RATE = 22050


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _clamp16(v: float) -> int:
    iv = int(v * 32767.0)
    if iv > 32767:
        return 32767
    if iv < -32767:
        return -32767
    return iv


def _tri(phase: float) -> float:
    """Smooth triangle wave in [-1, 1] from phase in radians."""
    x = (phase / math.tau) % 1.0
    return 4.0 * abs(x - 0.5) - 1.0


def _soft_saw(phase: float) -> float:
    """Band-limited soft sawtooth (first 3 harmonics to avoid harshness)."""
    return (
        0.62 * math.sin(phase)
        + 0.26 * math.sin(2.0 * phase)
        + 0.12 * math.sin(3.0 * phase)
    )


def _make_sound(samples_lr: array) -> pygame.mixer.Sound:
    return pygame.mixer.Sound(buffer=samples_lr)


def _build_bgm_loop() -> pygame.mixer.Sound:
    """
    Synthesizes an 8-second tactical synthwave loop (4 bars at 120 BPM, 16 beats).
    A minor progression: Am -> F -> C -> G (sci-fi / genetic lab atmosphere).
    """
    bpm = 120.0
    beat_dur = 60.0 / bpm
    total_beats = 16
    duration = total_beats * beat_dur
    n_samples = int(duration * SAMPLE_RATE)

    # 4 bars: (bass_midi, [chord_midis], [8_eighth_note_arp_midis])
    bars = [
        (45, (57, 60, 64), (69, 72, 76, 72, 79, 76, 72, 69)),  # Am
        (41, (53, 57, 60), (65, 69, 72, 69, 76, 72, 69, 65)),  # Fmaj7
        (48, (55, 60, 64), (67, 72, 76, 79, 76, 72, 67, 64)),  # C
        (43, (55, 59, 62), (67, 71, 74, 71, 76, 74, 71, 67)),  # G
    ]

    two_pi_over_sr = math.tau / SAMPLE_RATE
    bar_freqs = []
    for bass_m, chord_ms, arp_ms in bars:
        bar_freqs.append(
            (
                _midi_to_hz(bass_m) * two_pi_over_sr,
                [_midi_to_hz(m) * two_pi_over_sr for m in chord_ms],
                [_midi_to_hz(m) * two_pi_over_sr for m in arp_ms],
            )
        )

    samples_per_bar = n_samples // 4
    samples_per_beat = n_samples // total_beats
    samples_per_eighth = samples_per_beat // 2

    buf = array("h", [0] * (n_samples * 2))
    rng = random.Random(101)
    sin = math.sin
    exp = math.exp

    bass_phase = 0.0
    arp_phase = 0.0
    pad_phases_l = [0.0, 0.0, 0.0]
    pad_phases_r = [0.0, 0.0, 0.0]

    for i in range(n_samples):
        bar_idx = min(3, i // samples_per_bar)
        bass_w, chord_ws, arp_ws = bar_freqs[bar_idx]

        in_beat = i % samples_per_beat
        beat_t = in_beat / SAMPLE_RATE
        in_eighth = i % samples_per_eighth
        eighth_t = in_eighth / SAMPLE_RATE
        eighth_idx = (i // samples_per_eighth) % 8

        # 1. Soft kick on every beat
        kick = 0.0
        if beat_t < 0.14:
            f_inst = 44.0 + 81.0 * exp(-beat_t * 32.0)
            kick_env = exp(-beat_t * 22.0)
            kick = sin(math.tau * f_inst * beat_t) * kick_env * 0.26

        # 2. Delicate hi-hat on off-beats
        hat = 0.0
        if eighth_idx % 2 == 1 and eighth_t < 0.045:
            hat = (rng.random() * 2.0 - 1.0) * exp(-eighth_t * 85.0) * 0.045

        # 3. Pulsing synthwave bass in eighth notes with kick sidechain
        sidechain = min(1.0, beat_t * 9.0)
        bass_env = exp(-eighth_t * 7.5) * sidechain
        bw = bass_w * (2.0 if (eighth_idx in (3, 7)) else 1.0)
        bass_phase += bw
        bass = (_soft_saw(bass_phase) * 0.65 + sin(bass_phase) * 0.35) * bass_env * 0.21

        # 4. Smooth stereo harmonic pad (subtle L/R detune)
        pad_l = 0.0
        pad_r = 0.0
        pad_env = 0.55 + 0.45 * sidechain
        for k in range(3):
            w = chord_ws[k]
            pad_phases_l[k] += w * 0.9985
            pad_phases_r[k] += w * 1.0015
            pad_l += sin(pad_phases_l[k])
            pad_r += sin(pad_phases_r[k])
        pad_l = (pad_l / 3.0) * pad_env * 0.11
        pad_r = (pad_r / 3.0) * pad_env * 0.11

        # 5. Melodic crystalline arpeggio with gentle L/R panning
        arp_phase += arp_ws[eighth_idx]
        arp_env = exp(-eighth_t * 11.0)
        arp_sig = (_tri(arp_phase) * 0.6 + sin(arp_phase * 2.0) * 0.4) * arp_env * 0.11
        pan_l = 0.62 if (eighth_idx % 2 == 0) else 0.38
        pan_r = 1.0 - pan_l

        # Short edge crossfade for click-free looping
        edge = 1.0
        if i < 200:
            edge = i / 200.0
        elif i > n_samples - 200:
            edge = (n_samples - i) / 200.0

        left = (kick + hat + bass + pad_l + arp_sig * pan_l) * edge
        right = (kick + hat + bass + pad_r + arp_sig * pan_r) * edge

        buf[2 * i] = _clamp16(math.tanh(left * 1.15))
        buf[2 * i + 1] = _clamp16(math.tanh(right * 1.15))

    return _make_sound(buf)


def _build_sfx_sweep(
    duration: float,
    f_start: float,
    f_end: float,
    volume: float = 0.25,
    noise_mix: float = 0.0,
    wave: str = "sin",
) -> pygame.mixer.Sound:
    n = int(duration * SAMPLE_RATE)
    buf = array("h", [0] * (n * 2))
    rng = random.Random(int(f_start + f_end))
    phase = 0.0
    for i in range(n):
        t = i / max(1, n - 1)
        freq = f_start + (f_end - f_start) * t
        phase += math.tau * freq / SAMPLE_RATE
        env = ((1.0 - t) ** 1.6) * min(1.0, i / 40.0)
        if wave == "tri":
            sig = _tri(phase)
        elif wave == "saw":
            sig = _soft_saw(phase)
        else:
            sig = math.sin(phase)
        if noise_mix > 0.0:
            sig = sig * (1.0 - noise_mix) + (rng.random() * 2.0 - 1.0) * noise_mix
        val = _clamp16(sig * env * volume)
        buf[2 * i] = val
        buf[2 * i + 1] = val
    return _make_sound(buf)


def _build_sfx_chord(notes_midi: tuple[int, ...], duration: float = 0.42, volume: float = 0.22) -> pygame.mixer.Sound:
    n = int(duration * SAMPLE_RATE)
    buf = array("h", [0] * (n * 2))
    freqs = [_midi_to_hz(m) for m in notes_midi]
    for i in range(n):
        sec = i / SAMPLE_RATE
        t = i / max(1, n - 1)
        env = math.exp(-t * 4.2) * min(1.0, i / 120.0)
        sig = 0.0
        for idx, f in enumerate(freqs):
            onset = idx * 0.035
            if sec >= onset:
                sig += math.sin(math.tau * f * (sec - onset))
        val = _clamp16((sig / max(1, len(freqs))) * env * volume)
        buf[2 * i] = val
        buf[2 * i + 1] = val
    return _make_sound(buf)


class SoundManager:
    """Manages looping synthwave BGM, volume ducking, SFX playback, and mute state."""

    def __init__(self) -> None:
        self.enabled = False
        self.muted = False
        self._bgm_sound: Optional[pygame.mixer.Sound] = None
        self._bgm_channel: Optional[pygame.mixer.Channel] = None
        self._sfx: Dict[str, pygame.mixer.Sound] = {}
        self._bgm_base_vol = 0.36
        self._bgm_ducked = False
        self._init_audio()

    def _init_audio(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(16)
            self._bgm_sound = _build_bgm_loop()
            self._sfx = {
                "player_shoot": _build_sfx_sweep(0.085, 860.0, 290.0, volume=0.18, wave="tri"),
                "enemy_shoot": _build_sfx_sweep(0.08, 360.0, 170.0, volume=0.10, wave="saw"),
                "dash": _build_sfx_sweep(0.14, 240.0, 680.0, volume=0.20, noise_mix=0.45, wave="sin"),
                "hit_enemy": _build_sfx_sweep(0.07, 420.0, 140.0, volume=0.17, noise_mix=0.35, wave="tri"),
                "hit_player": _build_sfx_sweep(0.16, 170.0, 62.0, volume=0.30, noise_mix=0.25, wave="saw"),
                "enemy_kill": _build_sfx_sweep(0.18, 520.0, 110.0, volume=0.24, noise_mix=0.30, wave="saw"),
                "reload_start": _build_sfx_sweep(0.09, 520.0, 250.0, volume=0.18, noise_mix=0.32, wave="tri"),
                "reload_done": _build_sfx_chord((69, 76), duration=0.16, volume=0.20),
                "dry_fire": _build_sfx_sweep(0.04, 240.0, 110.0, volume=0.15, noise_mix=0.55, wave="tri"),
                "wall_hit": _build_sfx_sweep(0.055, 190.0, 85.0, volume=0.13, noise_mix=0.45, wave="tri"),
                "countdown_tick": _build_sfx_sweep(0.08, 520.0, 520.0, volume=0.16, wave="sin"),
                "countdown_go": _build_sfx_chord((69, 76, 81), duration=0.28, volume=0.22),
                "wave_clear": _build_sfx_chord((57, 64, 69, 76), duration=0.55, volume=0.24),
                "evo_done": _build_sfx_chord((60, 67, 72, 79), duration=0.50, volume=0.22),
                "game_over": _build_sfx_chord((64, 60, 57, 52), duration=0.65, volume=0.26),
            }
            self.enabled = True
        except pygame.error:
            self.enabled = False

    def start_music(self) -> None:
        if not self.enabled or self._bgm_sound is None:
            return
        try:
            self._bgm_channel = pygame.mixer.Channel(0)
            self._bgm_channel.set_volume(0.0 if self.muted else self._bgm_base_vol)
            self._bgm_channel.play(self._bgm_sound, loops=-1)
        except pygame.error:
            pass

    def set_ducked(self, ducked: bool) -> None:
        """Gently lowers music volume during pause or inter-wave evolution."""
        if ducked == self._bgm_ducked:
            return
        self._bgm_ducked = ducked
        self._apply_bgm_volume()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        self._apply_bgm_volume()
        return self.muted

    def _apply_bgm_volume(self) -> None:
        if not self.enabled or self._bgm_channel is None:
            return
        if self.muted:
            self._bgm_channel.set_volume(0.0)
        else:
            vol = self._bgm_base_vol * (0.45 if self._bgm_ducked else 1.0)
            self._bgm_channel.set_volume(vol)

    def play(self, name: str) -> None:
        if not self.enabled or self.muted:
            return
        snd = self._sfx.get(name)
        if snd is not None:
            try:
                snd.play()
            except pygame.error:
                pass
