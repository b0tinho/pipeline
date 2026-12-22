"""
Rysunek trzech reprezentacji jednego nagrania: przebieg czasowy,
log-Mel-spektrogram i MFCC.

Narzędzie pomocnicze, nieużywane w uczeniu.

Użycie:
    python -m ser_pipeline.spectrogram_analysis sciezka.wav [--save wynik.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from .audio_processing import AudioProcessingConfig, load_audio, pad_or_truncate

# Liczba współczynników MFCC na rysunku (modele nie używają MFCC).
N_MFCC = 40


def generate_signal_representations(
    audio_path: str,
    save_path: Optional[str] = None,
    config: Optional[AudioProcessingConfig] = None,
) -> None:
    """Trzy panele dla jednego nagrania: przebieg czasowy, log-Mel, MFCC.

    Nagranie jest przetwarzane tak jak przed podaniem do modelu:
    resampling do `config.sample_rate`, przycięcie/dopełnienie do
    `config.duration_seconds`, `config.n_mels` pasm melowych i
    `N_MFCC` współczynników MFCC (te same parametry STFT).

    Args:
        audio_path: Ścieżka do pliku .wav.
        save_path: Jeśli podane, zapisuje wykres do pliku (PNG).
        config: Konfiguracja audio (domyślnie `AudioProcessingConfig()`).
    """
    config = config or AudioProcessingConfig()
    sr = config.sample_rate
    y = pad_or_truncate(load_audio(audio_path, sr), config.target_length_samples)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )

    fig = plt.figure(figsize=(10, 7.5))
    grid = fig.add_gridspec(
        3, 2, width_ratios=[1, 0.025], height_ratios=[0.7, 1, 1],
        wspace=0.04, hspace=0.3,
    )
    ax_wave = fig.add_subplot(grid[0, 0])
    ax_mel = fig.add_subplot(grid[1, 0], sharex=ax_wave)
    ax_mfcc = fig.add_subplot(grid[2, 0], sharex=ax_wave)

    # (a) przebieg czasowy
    t = np.arange(len(y)) / sr
    ax_wave.plot(t, y, color="#1f4e8c", lw=0.4)
    ax_wave.set_xlim(0, config.duration_seconds)
    lim = 1.05 * np.max(np.abs(y))
    ax_wave.set_ylim(-lim, lim)
    ax_wave.set_ylabel("Amplituda")
    ax_wave.set_title("a) przebieg czasowy", loc="left")

    # (b) log-Mel-spektrogram
    img_mel = librosa.display.specshow(
        mel_db, x_axis="time", y_axis="mel", sr=sr,
        hop_length=config.hop_length, fmax=sr / 2, cmap="magma", ax=ax_mel,
    )
    ax_mel.set_ylabel("Częstotliwość [Hz]")
    ax_mel.set_title(f"b) log-Mel-spektrogram ({config.n_mels} pasm)", loc="left")
    fig.colorbar(img_mel, cax=fig.add_subplot(grid[1, 1]), format="%+2.0f dB")

    # (c) MFCC -- wartości ze znakiem, więc skala rozbieżna symetryczna wokół 0
    vmax = np.percentile(np.abs(mfcc[1:]), 99)
    img_mfcc = librosa.display.specshow(
        mfcc, x_axis="time", sr=sr, hop_length=config.hop_length,
        cmap="coolwarm", vmin=-vmax, vmax=vmax, ax=ax_mfcc,
    )
    ax_mfcc.set_yticks(np.arange(0, N_MFCC, 10) + 0.5)
    ax_mfcc.set_yticklabels(np.arange(0, N_MFCC, 10))
    ax_mfcc.set_ylabel("Nr współczynnika")
    ax_mfcc.set_title(f"c) MFCC ({N_MFCC} współczynników)", loc="left")
    fig.colorbar(img_mfcc, cax=fig.add_subplot(grid[2, 1]))

    for ax in (ax_wave, ax_mel):
        ax.tick_params(labelbottom=False)
        ax.set_xlabel("")
    ax_mfcc.set_xlabel("Czas [s]")

    if save_path:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Wykres zapisany: {output}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Przebieg czasowy, log-Mel-spektrogram i MFCC nagrania"
    )
    parser.add_argument("audio_path", help="Ścieżka do pliku .wav")
    parser.add_argument(
        "--save", default=None, help="Ścieżka zapisu wykresu (PNG)"
    )
    args = parser.parse_args()
    generate_signal_representations(args.audio_path, save_path=args.save)
