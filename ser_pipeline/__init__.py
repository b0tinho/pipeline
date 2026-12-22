"""
ser_pipeline
============

Modularny pipeline do przetwarzania danych, uczenia i oceny modeli
rozpoznawania emocji z mowy (Speech Emotion Recognition, SER) na
korpusach TESS, RAVDESS, SAVEE i CREMA-D.

Dwa tryby pracy (patrz `main.py`):
    - pojedyncze korpusy: każdy model uczony osobno na każdym korpusie,
    - zbiór połączony: jeden zbiór 6 klas ze wszystkich czterech korpusów.
"""
