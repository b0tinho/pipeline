@echo off
rem Model ulepszony (gender_aware_film) i kontrolny bez plci
rem (gender_aware_att_nogender) na wariantach z filtrami i z deltami,
rem seedy 1-3. Dane surowe dla tych modeli liczy trening_gender_warianty.bat.
rem Patience 15, limit 150 epok, tryb deterministyczny.
rem   filtry -> results\combined_filtry_patience15\<MODEL>\seed_<N>
rem   deltas -> results\combined_deltas_patience15\<MODEL>\seed_<N>

set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set LOG=trening_gender_film.log
set OPTS=--epochs 150 --deterministic --patience 15
set MODELS=gender_aware_film,gender_aware_att_nogender

for %%s in (1 2 3) do (
    python run.py --combined --preprocessed --models %MODELS% --seed %%s %OPTS% >> %LOG% 2>&1
    python run.py --combined --deltas       --models %MODELS% --seed %%s %OPTS% >> %LOG% 2>&1
)

python aggregate_results.py results >> %LOG% 2>&1
echo Gotowe >> %LOG%
