# Notatki projektowe - Pipeline SER (Speech Emotion Recognition)

Notatki techniczne z przebiegu prac: końcowa procedura, wyniki, decyzje
projektowe i rozwiązane problemy. Opis instalacji, uruchamiania, opcji
i struktury katalogów jest w [README.md](README.md).

## Cel i stan projektu

Pipeline PyTorch do rozpoznawania emocji z mowy na korpusach TESS,
RAVDESS, SAVEE i CREMA-D, przygotowany do pracy inżynierskiej. Cel:
porównać kilka architektur z literatury w jednakowych warunkach i
sprawdzić, czy jawne wykorzystanie płci mówcy poprawia rozpoznawanie
emocji.

**Stan (2026-12-07): eksperymenty zakończone**, wyniki opisane w pracy.
Wyniki końcowe pochodzą wyłącznie z procedury opisanej niżej (patience 15,
limit 150 epok, ziarna 1-3, tryb deterministyczny). Wcześniejsze przebiegi
(patience 7, limity 50/100 epok, pojedyncze przebiegi z ziarnem 42) są
nieaktualne i nie są używane.

Kopie wyników z maszyny zdalnej leżą lokalnie (poza repozytorium):
`wyniki_seedy/combined*_patience15/` i
`wyniki_nowe/{combined*,per_dataset}_patience15/`.

## Procedura końcowa

- Zbiór połączony: 6 klas (bez `Surprise`), każdy korpus dzielony osobno
  70/15/15 (stratyfikacja po emocji, `SPLIT_SEED=42`), potem łączenie
  części. Test: 1728 nagrań.
- Pojedyncze korpusy: tylko RAVDESS (7 klas, test 216) i CREMA-D (6 klas,
  test 1117). TESS i SAVEE pominięte: TESS ma 2 mówczynie (wyciek mówcy,
  wyniki ok. 99%), SAVEE ma 72 nagrania testowe (1 nagranie = 1,4 p.p.),
  w obu jest tylko jedna płeć.
- Uczenie: Adam (lr 1e-3, weight decay 1e-5), paczka 32, limit 150 epok,
  wczesne zatrzymanie po stracie walidacyjnej z cierpliwością 15,
  `multitask_alpha=0.2`, ziarna 1, 2, 3, `--deterministic`.
- Skrypty: `trening_patience15.bat` (+ `_dokoncz`), `trening_gender_warianty.bat`,
  `trening_gender_film.bat`, `trening_per_dataset.bat` (opis w README).

## Modele

| Klucz | Nazwa w pracy | Parametry (6 kl., 128 mel, 1 kanał) |
|---|---|---|
| `dscnn` | DSCNN | 2,20 M |
| `headfusion_acnn` | ACNN | 0,17 M |
| `lstm` | LSTM | 0,14 M (0,27 M przy 3 kanałach) |
| `hierarchical_crnn` | hierarchiczny CRNN | 13,00 M |
| `gender_aware` | model wyjściowy | 1,15 M |
| `gender_aware_detach` | (ablacja) | 1,15 M |
| `gender_aware_att` | (ablacja) | 1,17 M |
| `gender_aware_film` | model ulepszony | 1,17 M |
| `gender_aware_att_nogender` | model kontrolny | 1,16 M |

Warianty `gender_aware_*` (narastająco):

- `_detach` - prawdopodobieństwa płci odcięte od gradientu straty emocji,
- `_att` - dodatkowo `AttentionLayer` zamiast ostatniego kroku LSTM,
- `_film` - dodatkowo fuzja FiLM (płeć → γ, β po 128 wartości,
  `cechy·(1+γ)+β`, zerowa inicjalizacja),
- `_att_nogender` - ta sama budowa co `_att`, ale bez `gender_head`
  i `forward_multitask`, więc uczony zwykłą stratą emocji.

Model wyjściowy miał trzy słabości: (a) brał ostatni krok LSTM, a nagrania
są dopełniane ciszą na końcu, więc przy krótszych plikach ostatnie kroki
to cisza; (b) fuzja przez doklejenie 2 prawdopodobieństw płci do 128 cech
była prawie pusta; (c) gradient straty emocji przepływał przez
prawdopodobieństwa płci do głowicy płci, więc mogły one przestać
oznaczać płeć.

## Wyniki końcowe (dokładność testowa [%], średnia ± odch. std. z 3 ziaren)

**Zbiór połączony:**

| Model | surowe | VAD + preemfaza | delty |
|---|---|---|---|
| ulepszony (`_film`) | **70,5 ± 0,8** | **69,9 ± 0,1** | **70,2 ± 0,7** |
| kontrolny (`_att_nogender`) | 70,3 ± 1,3 | 69,2 ± 1,0 | 69,4 ± 1,1 |
| hierarchiczny CRNN | 70,0 ± 2,8 | 68,3 ± 0,9 | 69,4 ± 1,4 |
| DSCNN | 67,9 ± 0,4 | 67,0 ± 0,6 | 66,1 ± 2,2 |
| ACNN | 66,2 ± 0,8 | 65,0 ± 0,8 | 66,7 ± 0,6 |
| wyjściowy (`gender_aware`) | 65,9 ± 1,7 | 63,0 ± 5,3 | 66,1 ± 1,9 |
| LSTM | 61,7 ± 1,3 | 61,1 ± 1,1 | 57,1 ± 1,1 |

**Ablacja modelu z płcią** (zbiór połączony, surowe): `gender_aware`
65,9 ± 1,7, `_detach` 66,8 ± 0,6, `_att` 70,5 ± 1,5, `_film` 70,5 ± 0,8,
`_att_nogender` 70,3 ± 1,3. Głowica płci 97-99% we wszystkich wariantach.

**Pojedyncze korpusy** (surowe):

| Model | RAVDESS | CREMA-D |
|---|---|---|
| ulepszony | **77,9 ± 2,8** | **62,8 ± 1,7** |
| kontrolny | 77,2 ± 1,1 | 61,2 ± 2,0 |
| DSCNN | 66,2 ± 1,4 | 60,8 ± 1,9 |
| ACNN | 62,0 ± 2,0 | 58,8 ± 0,8 |
| wyjściowy | 61,0 ± 1,9 | 44,7 ± 3,8 |
| LSTM | 56,2 ± 3,0 | 50,3 ± 5,2 |
| hierarchiczny CRNN | 49,4 ± 9,0 | 60,8 ± 2,6 |

## Wnioski

1. Cały zysk modelu ulepszonego nad wyjściowym (+4,6 p.p.) daje warstwa
   uwagi zamiast ostatniego kroku LSTM. Fuzja płci (doklejenie ani FiLM)
   nie daje mierzalnej poprawy względem modelu kontrolnego: 0,2-1,6 p.p.,
   w granicach rozrzutu między ziarnami.
2. Odcięcie gradientu (`detach`) stabilizuje uczenie głowicy płci.
3. VAD, preemfaza i delty nie poprawiają wyraźnie żadnego modelu.
4. Różnica dokładności kobiety − mężczyźni na zbiorze połączonym
   (+15-17 p.p.) wynika ze składu zbioru (TESS: same kobiety, łatwy;
   SAVEE: sami mężczyźni, trudny). W obrębie jednego korpusu jest
   niewielka albo odwrotna: CREMA-D +1…+6 p.p., RAVDESS −2…−11 p.p.
5. `gender_aware` na CREMA-D: głowica płci na poziomie losowym w 2 z 3
   ziaren; w ziarnie 1 głowica działała (95,7%), a emocje i tak tylko
   40,8% - przyczyna niezbadana.
6. Strata walidacyjna modeli wielozadaniowych zawiera stratę zadania
   pomocniczego, więc między modelami porównywać dokładność, nie stratę.

## Konwencje i decyzje projektowe

- `SpeechEmotionDataset` zwraca zawsze 4 elementy:
  `(features, fine_label, coarse_label, gender_label)`.
- Typ zadania pomocniczego `engine.py` rozpoznaje po liczbie wyjść
  `gender_head` (2 = płeć, inaczej grupa emocji z `COARSE_EMOTION_MAP`).
- Podział danych zawsze z `SPLIT_SEED=42`, niezależnie od `--seed`.
  Nie zmieniać - inaczej wyniki przestaną być porównywalne.
- Kolejność przetwarzania: VAD → preemfaza → augmentacja → dopełnienie
  do 3 s → Mel-spektrogram.
- `gender_report.json` zapisywany dla każdego modelu (sekcja
  `emotion_by_gender`); ocena głowicy płci tylko dla modeli z `gender_head`.
- Płeć z nazw plików: TESS - same kobiety (OAF/YAF), RAVDESS - parzysty
  numer aktora = K, SAVEE - sami mężczyźni, CREMA-D - lista ID aktorek
  z oficjalnego `VideoDemographics.csv` (48 M / 43 K).

## Rozwiązane problemy

1. **Błędne etykiety płci** (2026-11-15): RAVDESS (1-12 = K zamiast
   parzysty = K), SAVEE (JE/JK jako K), CREMA-D (reguła parzystości zamiast
   listy aktorek). Poprawione w `data_parsing.py`; dotyczyło tylko modeli
   używających płci.
2. **Niepowtarzalne wyniki przy stałym ziarnie** (2026-11-20): przyczyny -
   `cudnn.benchmark=True` i wspólny train loader z `persistent_workers`
   dla wszystkich modeli. Rozwiązanie: ziarno ustawiane przed każdym
   eksperymentem, osobny loader z `torch.Generator` dla każdego modelu,
   rozdzielenie `SPLIT_SEED` od `--seed`, opcja `--deterministic`.
   Sprawdzone: ten sam seed daje identyczne logi, raporty i wagi.
3. **Przedwczesne wczesne zatrzymanie** (2026-11-22): przy patience 7
   modele wielozadaniowe (hier, gender_aware) w części przebiegów
   zatrzymywały się w pierwszych 10-30 epokach, zanim zaczęły się uczyć
   (val_loss mocno skacze na początku). Patience 15 usunęło wszystkie
   takie przypadki - stąd procedura końcowa.
4. **Wpływ podziału danych**: zmiana części testowej zmieniała wynik tego
   samego modelu o 5-7,6 p.p. - dlatego podział jest stały.
5. **Nieprzypięte wersje**: `librosa>=0.10` dało na maszynie zdalnej 1.0.1.
   Przypięto `torch==2.14.1`, `librosa==1.0.1`, `numba==0.68.1`,
   `numpy==2.5.5`.
6. **Ostrzeżenie numba `invalid value encountered in cast`** (librosa
   1.0.1, pitch shift / time stretch): niegroźne, wynik augmentacji
   poprawny (korelacja z librosa 0.11 = 0,9999996).
7. Drobne: nietypowy plik TESS `OA_bite_neutral.wav` (płeć z nazwy
   folderu), LSTM bez obsługi 3 kanałów (dodano `input_channels`),
   niedziałające `--epochs`/`--batch-size` w `run.py`, błąd `ensurepip`
   w `setup.bat` (fallback `--without-pip` + `get-pip.py`).

## Możliwe dalsze prace

1. Ocena na nowych mówcach (leave-one-speaker-out) - obecny podział jest
   zależny od mówcy.
2. Zapisywanie wyników osobno dla każdego korpusu w trybie zbioru
   połączonego.
3. Więcej ziaren, aby rozstrzygnąć różnice rzędu 1 p.p.
4. Strojenie `multitask_alpha`, model z prawdziwą płcią zamiast
   przewidywanej (górna granica zysku), dwukierunkowy LSTM.
5. Modele samonadzorowane (np. wav2vec 2.0) i nagrania mowy naturalnej.
6. Przypięcie pozostałych pakietów (soundfile, scikit-learn, pandas,
   matplotlib) według `pip freeze` z maszyny zdalnej.
