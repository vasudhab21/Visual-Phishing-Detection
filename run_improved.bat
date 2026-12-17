@echo off
REM Improved run on the cleaned full Phishpedia set (data\phishpedia_clean\manifest.csv must exist;
REM if not, run:  python scripts/rp_clean.py --root "D:/phishpedia_full" --out data/phishpedia_clean )
REM Run from the project folder:  run_improved.bat

set M=data/phishpedia_clean/manifest.csv
set SPLIT=--brands 24 --unseen 5 --ref 8 --q-train 8 --q-cal 6 --q-test 8

echo === 1/3  check the logo boxes (open logo_check.png afterwards) ===
python scripts/rp_check_logos.py --manifest %M% || goto :err

echo === 2/3  improved model, DINOv2, seed 0 (about 1-2 hours on a laptop CPU) ===
python scripts/rp_run.py --source manifest --manifest %M% --encoder dinov2 %SPLIT% --seeds 0 --out artifacts/rp_improved_s0 || goto :err

echo === 3/3  same, 3 seeds for the final numbers (several hours on CPU; Colab GPU recommended) ===
python scripts/rp_run.py --source manifest --manifest %M% --encoder dinov2 %SPLIT% --seeds 0 1 2 --out artifacts/rp_improved || goto :err

echo Done. Open artifacts\rp_improved\results.md
goto :eof
:err
echo A step failed - copy the last lines above and send them.
exit /b 1