"""
Przetwarzanie sygnału audio: wczytywanie plików, ujednolicanie długości
nagrań (padding / truncation) oraz wyznaczanie Mel-spektrogramu
(opcjonalnie z cechami delta i delta-delta).
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class AudioProcessingConfig:
    """Konfiguracja przetwarzania sygnału audio.

    Ta sama konfiguracja jest używana dla wszystkich korpusów w obrębie
    jednego uruchomienia, dzięki czemu eksperymenty są porównywalne.

    Attributes:
        sample_rate: Docelowa częstotliwość próbkowania (Hz).
        duration_seconds: Ustalona długość nagrania w sekundach, do
            której przycinane/dopełniane są wszystkie próbki.
        n_mels: Liczba pasm Mel.
        n_fft: Rozmiar okna FFT.
        hop_length: Przesunięcie okna analizy (w próbkach).
        use_deltas: Czy dodać cechy delta (pierwsza pochodna czasowa) i
            delta-delta (druga pochodna) jako dodatkowe kanały wejściowe.
            Gdy True, cechy mają 3 kanały: (statyka, delta, delta-delta)
            - patrz `num_channels`.
    """

    sample_rate: int = 16_000
    duration_seconds: float = 3.0
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 256
    use_deltas: bool = False

    @property
    def target_length_samples(self) -> int:
        """Docelowa liczba próbek odpowiadająca ustalonej długości nagrania."""
        return int(self.sample_rate * self.duration_seconds)

    @property
    def feature_dim(self) -> int:
        """Wymiar częstotliwościowy cech (liczba pasm Mel)."""
        return self.n_mels

    @property
    def num_channels(self) -> int:
        """Liczba kanałów wejściowych: 1 (statyka) lub 3 (statyka + delta + delta-delta)."""
        return 3 if self.use_deltas else 1


def load_audio(file_path: str, sample_rate: int) -> np.ndarray:
    """Wczytuje plik audio i resampluje go do zadanej częstotliwości.

    Args:
        file_path: Ścieżka do pliku audio.
        sample_rate: Docelowa częstotliwość próbkowania (Hz).

    Returns:
        Jednowymiarowa tablica próbek (mono) typu float32.
    """
    signal, _ = librosa.load(file_path, sr=sample_rate, mono=True)
    return signal.astype(np.float32)


def pad_or_truncate(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Ujednolica długość sygnału poprzez zerowy padding lub ucięcie.

    Krótsze nagrania są dopełniane ciszą (zerami) na końcu, dłuższe są
    przycinane do zadanej liczby próbek.

    Args:
        signal: Wejściowy sygnał 1D.
        target_length: Docelowa liczba próbek.

    Returns:
        Sygnał o długości dokładnie `target_length` próbek.
    """
    current_length = signal.shape[0]
    if current_length == target_length:
        return signal
    if current_length > target_length:
        return signal[:target_length]
    padding = np.zeros(target_length - current_length, dtype=signal.dtype)
    return np.concatenate([signal, padding])


def extract_features(signal: np.ndarray, config: AudioProcessingConfig) -> np.ndarray:
    """Wyznacza Mel-spektrogram w skali decybelowej (opcjonalnie z deltami).

    Args:
        signal: Sygnał audio 1D o ustalonej długości (patrz
            `pad_or_truncate`).
        config: Konfiguracja przetwarzania audio, decydująca m.in.
            o dodaniu cech delta (`config.use_deltas`).

    Returns:
        Tensor cech 3D o kształcie (num_channels, n_features, n_frames),
        gdzie num_channels = 1 (statyka) lub 3 (statyka + delta + delta-delta),
        zależnie od `config.use_deltas`.
    """
    mel_spec = librosa.feature.melspectrogram(
        y=signal,
        sr=config.sample_rate,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    base_features = librosa.power_to_db(mel_spec, ref=np.max)

    if config.use_deltas:
        delta = librosa.feature.delta(base_features)
        delta_delta = librosa.feature.delta(base_features, order=2)
        features = np.stack([base_features, delta, delta_delta], axis=0)
    else:
        features = base_features[np.newaxis, :, :]

    return features.astype(np.float32)
