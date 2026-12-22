@echo off
rem Zbior polaczony: 4 modele z literatury i model gender_aware, trzy
rem warianty danych (surowe, delty, VAD + preemfaza), seedy 1-3.
rem Patience 15, limit 150 epok, tryb deterministyczny.
rem Wyniki: results\combined_patience15, results\combined_deltas_patience15,
rem         results\combined_filtry_patience15 (podfoldery <MODEL>\seed_<N>).

set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set LOG=trening_patience15.log
set OPTS=--epochs 150 --deterministic --patience 15
set MODELS=dscnn,headfusion_acnn,lstm,hierarchical_crnn,gender_aware

for %%s in (1 2 3) do (
    python run.py --combined                --models %MODELS% --seed %%s %OPTS% >> %LOG% 2>&1
    python run.py --combined --deltas       --models %MODELS% --seed %%s %OPTS% >> %LOG% 2>&1
    python run.py --combined --preprocessed --models %MODELS% --seed %%s %OPTS% >> %LOG% 2>&1
)

python aggregate_results.py results >> %LOG% 2>&1
echo Gotowe >> %LOG%
