# SER Pipeline - TESS / RAVDESS / SAVEE / CREMA-D

Modularny pipeline PyTorch do przetwarzania, uczenia i oceny modeli
rozpoznawania emocji z mowy (Speech Emotion Recognition, SER) na
podstawie Mel-spektrogramów. Kod powstał na potrzeby pracy inżynierskiej
*Wykorzystanie sztucznej inteligencji do analizy mowy ludzkiej*.

Pipeline pozwala uczyć i oceniać kilka architektur w jednakowych warunkach
(te same dane, podział, augmentacja i ustawienia uczenia), w tym model
uwzględniający płeć mówcy (gender-aware) i model kontrolny bez informacji
o płci.

Obsługiwane tryby:

- **pojedyncze korpusy** (domyślny) - każdy model jest uczony i oceniany
  osobno na każdym z wybranych korpusów, z jego własną listą klas
  (TESS, RAVDESS, SAVEE: 7 klas, CREMA-D: 6 klas),
- **zbiór połączony** (`--combined`) - wszystkie cztery korpusy łączone
  w jeden zbiór 6 klas (bez `Surprise`). Każdy korpus jest dzielony
  osobno, a dopiero potem odpowiadające sobie części są łączone, więc
  każdy korpus ma taki sam udział w części uczącej, walidacyjnej
  i testowej.

Warianty danych wejściowych:

- nagrania surowe (domyślnie),
- nagrania po VAD i preemfazie (`--preprocessed`, wymaga wcześniejszego
  uruchomienia `preprocess_data.py`),
- Mel-spektrogram z cechami dynamicznymi delta i delta-delta jako
  3 kanały wejściowe (`--deltas`).

## Struktura projektu

```
pipeline/
├── data/                        # surowe nagrania .wav (do pobrania samodzielnie)
│   ├── TESS/  RAVDESS/  SAVEE/  CREMA-D/
├── data_preprocessed/           # nagrania po VAD i preemfazie (generowane)
├── results/                     # wyniki uczenia (generowane)
├── ser_pipeline/
│   ├── data_parsing.py          # etykiety emocji i płci z nazw plików, wspólne nazwy klas
│   ├── preprocessing.py         # VAD i preemfaza (offline, przed uczeniem)
│   ├── audio_processing.py      # wczytanie nagrania, długość 3 s, Mel-spektrogram, delty
│   ├── augmentation.py          # szum biały, zmiana wysokości, zmiana tempa (tylko część ucząca)
│   ├── dataset.py               # podział 70/15/15, zbiór połączony, DataLoadery
│   ├── model.py                 # architektury sieci i rejestr modeli (MODEL_REGISTRY)
│   ├── engine.py                # pętla uczenia, wczesne zatrzymanie, ocena, raporty
│   ├── main.py                  # sterowanie eksperymentami, ziarna, katalogi wyników
│   └── spectrogram_analysis.py  # rysunek: przebieg czasowy, Mel-spektrogram, MFCC (pomocnicze)
├── run.py                       # uruchamianie eksperymentów z wiersza poleceń
├── preprocess_data.py           # uruchamianie VAD i preemfazy
├── aggregate_results.py         # średnia ± odchylenie standardowe z wielu ziaren
├── trening_*.bat                # skrypty wsadowe serii eksperymentów (Windows)
├── install.bat / install.sh     # instalacja środowiska
└── requirements.txt
```

## Instalacja

Wymagany Python 3.10+ (eksperymenty liczono na Pythonie 3.14).

```bash
install.bat      # Windows
./install.sh     # Linux
```

Skrypt tworzy środowisko wirtualne `venv/`, instaluje PyTorch 2.14.1
(z CUDA 12.6, jeśli wykryje kartę NVIDIA, w przeciwnym razie wersję CPU)
oraz pozostałe zależności z `requirements.txt`. Wersje bibliotek, od
których zależą wartości cech (librosa, numba, numpy), są przypięte,
ponieważ ich zmiana może zmienić wyniki.

Instalacja ręczna:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Przygotowanie danych

### Źródła i licencje

Repozytorium **nie zawiera nagrań**. Każdy zbiór trzeba pobrać
samodzielnie z oficjalnego źródła:

| Zbiór   | Źródło | Licencja | Cytowanie |
|---------|--------|----------|-----------|
| TESS    | [Borealis, DOI 10.5683/SP2/E8H2MF](https://doi.org/10.5683/SP2/E8H2MF) | CC BY-NC 4.0 | Pichora-Fuller M.K., Dupuis K., *Toronto emotional speech set (TESS)*, Borealis, 2020 |
| RAVDESS | [Zenodo, DOI 10.5281/zenodo.1188976](https://doi.org/10.5281/zenodo.1188976) (użyto plików mowy, `Audio_Speech_Actors_01-24`) | CC BY-NC-SA 4.0 | Livingstone S.R., Russo F.A., PLoS ONE 13(5): e0196391, 2018, [DOI 10.1371/journal.pone.0196391](https://doi.org/10.1371/journal.pone.0196391) |
| SAVEE   | [cvssp.org/savee](https://www.cvssp.org/savee/) - wymaga rejestracji | bezpłatnie do celów badawczych | Haq S., Jackson P.J.B., *Speaker-dependent audio-visual emotion recognition*, Proc. AVSP 2009, s. 53-58 |
| CREMA-D | [GitHub: CheyneyComputerScience/CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) - autorzy proszą o wypełnienie formularza użytkownika (link w ich README) | ODbL 1.0 (baza), DbCL 1.0 (zawartość) | Cao H. i in., IEEE Trans. Affective Computing 5(4): 377-390, 2014, [DOI 10.1109/TAFFC.2014.2336244](https://doi.org/10.1109/TAFFC.2014.2336244) |

Dane wykorzystano wyłącznie w celach naukowych i niekomercyjnych.
**Nie umieszczaj nagrań (surowych ani przetworzonych, np. z
`data_preprocessed/`) w repozytorium** - licencje lub warunki dostępu
(rejestracja SAVEE) nie pozwalają na ich dalsze udostępnianie w tej formie.
Katalogi `data/*/` i `data_preprocessed/` są w `.gitignore`.

### Układ katalogów i nazwy plików

Rozpakuj zbiory do `data/TESS`, `data/RAVDESS`, `data/SAVEE` i
`data/CREMA-D` (ścieżki w `ser_pipeline/main.py`, `RAW_DATA_ROOT`).
Układ podkatalogów nie ma znaczenia - pliki `.wav` są wyszukiwane
rekurencyjnie. Emocja i płeć mówcy są odczytywane z nazwy pliku:

| Zbiór   | Przykładowa nazwa pliku    | Emocja                         | Płeć |
|---------|----------------------------|--------------------------------|------|
| TESS    | `OAF_back_angry.wav`       | ostatni token po `_`           | zawsze K |
| RAVDESS | `03-01-06-01-02-01-12.wav` | 3. pole (indeks 2)             | parzystość numeru aktora (parzysty = K) |
| SAVEE   | `DC_a01.wav`               | litery po `_`, przed numerem   | zawsze M |
| CREMA-D | `1001_DFA_ANG_XX.wav`      | 3. pole (indeks 2)             | ID aktora wg `VideoDemographics.csv` (lista wpisana w kod) |

Szczególne przypadki (`ser_pipeline/data_parsing.py`):

- **TESS**: kod `ps` (pleasant surprise) jest mapowany na `Surprise`.
- **RAVDESS**: klasa `Calm` jest domyślnie łączona z `Neutral`
  (`merge_calm_into_neutral=True`).
- **SAVEE**: kody `a`, `sa` i `su` rozróżniane są wyrażeniem regularnym
  po pełnym prefiksie literowym.
- **CREMA-D**: nie zawiera klasy `Surprise` (6 klas).
- **Zbiór połączony**: klasa `Surprise` jest usuwana ze wszystkich
  korpusów; zostaje 6 klas: `Angry`, `Disgust`, `Fear`, `Happy`,
  `Neutral`, `Sad`.

### VAD i preemfaza (opcjonalnie)

```bash
python preprocess_data.py                  # wszystkie 4 zbiory -> data_preprocessed/
python preprocess_data.py --datasets SAVEE,TESS
python preprocess_data.py --top-db 25      # inny próg ciszy (domyślnie 20 dB)
python preprocess_data.py --clean          # najpierw usuń data_preprocessed/
```

## Uruchomienie

```bash
python run.py [opcje]
```

| Opcja | Znaczenie | Domyślnie |
|-------|-----------|-----------|
| `--models M1,M2` | wybrane modele (klucze z tabeli niżej) | wszystkie |
| `--datasets D1,D2` | wybrane korpusy (ignorowane z `--combined`) | wszystkie |
| `--combined` | zbiór połączony (6 klas) | wyłączone |
| `--preprocessed` | dane z `data_preprocessed/` (VAD + preemfaza) | wyłączone |
| `--deltas` | 3 kanały wejściowe: statyka + delta + delta-delta | wyłączone |
| `--epochs N` | maksymalna liczba epok | 50 |
| `--batch-size N` | rozmiar paczki | 32 |
| `--seed N` | ziarno uczenia (podział danych jest zawsze ten sam) | 42 |
| `--deterministic` | deterministyczne algorytmy CUDA (wolniej, ten sam seed = ten sam wynik) | wyłączone |
| `--patience N` | cierpliwość wczesnego zatrzymania | 7 |

**Uwaga:** wyniki w pracy uzyskano z ustawieniami
`--epochs 150 --patience 15 --deterministic` i ziarnami 1, 2, 3, a nie
z wartościami domyślnymi.

Przykłady:

```bash
python run.py --combined --models dscnn,lstm --epochs 150 --patience 15 --seed 1 --deterministic
python run.py --combined --preprocessed --models gender_aware_film --seed 2 --epochs 150 --patience 15 --deterministic
python run.py --datasets RAVDESS,CREMA-D --models gender_aware_film,gender_aware_att_nogender --seed 3 --epochs 150 --patience 15 --deterministic
```

Błąd w jednej kombinacji (korpus, model) nie przerywa pozostałych, a
korpus bez katalogu w `data/` jest pomijany z ostrzeżeniem.

### Skrypty wsadowe (eksperymenty z pracy)

Serie eksperymentów uruchamiano skryptami wsadowymi (Windows). Każdy
uczy modele z ziarnami 1-3 w trybie deterministycznym (limit 150 epok,
cierpliwość 15), zapisuje log do pliku `.log` i na końcu wywołuje
`aggregate_results.py`. Część serii liczono w kilku podejściach (przerwane
uruchomienie, osobno dokańczane modele); skrypty poniżej zawierają pełne
zestawy przebiegów. W trybie deterministycznym nie zmienia to wyników, bo
ziarno jest ustawiane od nowa przed każdym modelem.

| Skrypt | Eksperymenty | Rozdział pracy |
|--------|--------------|----------------|
| `trening_patience15.bat` | modele z literatury i model `gender_aware` na zbiorze połączonym, trzy warianty danych | 5.2 |
| `trening_gender_warianty.bat` | warianty modelu z płcią (ablacja) i model kontrolny na zbiorze połączonym | 5.3 |
| `trening_gender_film.bat` | model ulepszony i kontrolny na wariantach z VAD i z deltami | 5.2, 5.3 |
| `trening_per_dataset.bat` | 7 modeli na korpusach RAVDESS i CREMA-D | 5.4 |

## Wyniki

Wyniki trafiają do katalogu zależnego od trybu i wariantu danych:

```
results/<tryb><wariant>[_patience<N>]/[<KORPUS>/]<MODEL>/[seed_<N>/]
```

- `<tryb>`: `combined` albo `per_dataset` (wtedy dochodzi podkatalog
  `<KORPUS>/`),
- `<wariant>`: pusty (dane surowe), `_filtry` (`--preprocessed`),
  `_deltas` (`--deltas`) albo `_filtry_deltas`,
- `_patience<N>`: dopisywane, gdy cierpliwość jest inna niż domyślna (7),
- `seed_<N>/`: dopisywane, gdy ziarno jest inne niż domyślne (42).

Przykład: `results/combined_filtry_patience15/gender_aware_film/seed_2/`.

Pliki każdego przebiegu:

- `best_model.pt` - wagi z epoki o najmniejszej stracie walidacyjnej,
- `training_log.csv` - strata i dokładność w kolejnych epokach,
- `classification_report.json` - precision / recall / F1 dla każdej klasy
  (zbiór testowy),
- `confusion_matrix.png` - macierz pomyłek na zbiorze testowym,
- `gender_report.json` - dokładność emocji osobno dla nagrań kobiet
  i mężczyzn, a dla modeli z zadaniem płci także dokładność rozpoznawania
  płci,
- `label_mapping.json` - numery klas i nazwy emocji,
- `run_config.json` - ustawienia przebiegu (grupa wyników, ziarno, liczba
  epok, rozmiar paczki, współczynnik uczenia, cierpliwość).

Zestawienie wyników z wielu ziaren (średnia ± odchylenie standardowe):

```bash
python aggregate_results.py                     # katalog results/
python aggregate_results.py --seeds 1,2,3       # tylko wybrane ziarna
python aggregate_results.py --csv summary.csv   # zapis do CSV
```

## Architektury modeli

Wszystkie modele znajdują się w `ser_pipeline/model.py`. Wejście ma
postać `(batch, kanały, pasma_mel, ramki)`, a wyjście to logity emocji
`(batch, num_classes)`. Liczba klas i wymiar wejścia są wyliczane
z bieżącego zbioru i ustawień, więc modele są wymienne w pętli uczenia.

| Klucz w `MODEL_REGISTRY` | Nazwa w pracy | Opis |
|--------------------------|---------------|------|
| `dscnn` | DSCNN | Deep Stride CNN (Wani i in., 2020) - warstwy splotowe z krokiem 2 zamiast poolingu |
| `headfusion_acnn` | ACNN | sieć splotowa z mechanizmem uwagi *head fusion* (Xu i in., 2020) |
| `lstm` | LSTM | jednowarstwowy LSTM z klasyfikatorem gęstym (Kumbhar i in., 2019) |
| `hierarchical_crnn` | hierarchiczny CRNN | CRNN z uwagą, uczony wielozadaniowo: grupa emocji + emocja |
| `gender_aware` | model wyjściowy | CNN-LSTM z głowicą płci; ostatni krok LSTM, cechy płci doklejane do cech emocji |
| `gender_aware_detach` | - (ablacja) | jak `gender_aware`, z odciętym gradientem emocji od głowicy płci |
| `gender_aware_att` | - (ablacja) | jak `gender_aware_detach`, z warstwą uwagi zamiast ostatniego kroku LSTM |
| `gender_aware_film` | model ulepszony | jak `gender_aware_att`, z fuzją FiLM (płeć skaluje i przesuwa cechy emocji) |
| `gender_aware_att_nogender` | model kontrolny | ta sama budowa co model ulepszony, ale bez zadania płci i bez fuzji |

Pierwsze cztery architektury zaadaptowano z literatury do wspólnego
wejścia: stałe liczby klas i rozmiary wejścia zastąpiono parametrami
(`num_classes`, `input_freq_dim`) albo globalnym adaptacyjnym poolingiem.
Szczegóły są w docstringach `model.py`.

### Uczenie wielozadaniowe

Modele z metodą `forward_multitask()` (`hierarchical_crnn` i modele
`gender_aware*` z zadaniem płci) zwracają parę
`(logity_zadania_pomocniczego, logity_emocji)` i są uczone łączną stratą:

```
L = multitask_alpha * L_pomocnicze + (1 - multitask_alpha) * L_emocje
```

z `multitask_alpha = 0.2` (`TrainingConfig.multitask_alpha`). Zadaniem
pomocniczym jest:

- dla `hierarchical_crnn` - grupa emocji (`data_parsing.COARSE_EMOTION_MAP`):
  Negative (Angry, Disgust, Fear, Sad), Positive (Happy, Surprise),
  Neutral (Neutral, Calm),
- dla modeli `gender_aware*` - płeć mówcy.

Pozostałe modele są uczone zwykłą stratą `CrossEntropyLoss`. Ocena na
zbiorze testowym zawsze dotyczy emocji.

## Konfiguracja

Parametry ustawia się w klasach konfiguracyjnych (`ser_pipeline/`):

- `AudioProcessingConfig` (`audio_processing.py`) - 16 kHz mono, długość
  wejścia 3 s, okno FFT 1024 (okno Hanna), przesunięcie 256, 128 pasm
  melowych do 8 kHz,
- `PreprocessingConfig` (`preprocessing.py`) - próg VAD 20 dB, współczynnik
  preemfazy 0,97,
- `AugmentationConfig` (`augmentation.py`) - z prawdopodobieństwem 0,5
  jedna z metod: szum biały (amplituda 0,005), zmiana wysokości
  (±2 półtony), zmiana tempa (0,9-1,1); tylko część ucząca,
- `TrainingConfig` (`engine.py`) - Adam (lr 1e-3, weight decay 1e-5),
  liczba epok, cierpliwość wczesnego zatrzymania (kryterium: strata
  walidacyjna), `multitask_alpha`.

## Narzędzie pomocnicze

`ser_pipeline/spectrogram_analysis.py` rysuje przebieg czasowy,
log-Mel-spektrogram i MFCC jednego nagrania:

```bash
python -m ser_pipeline.spectrogram_analysis sciezka.wav --save wynik.png
```
