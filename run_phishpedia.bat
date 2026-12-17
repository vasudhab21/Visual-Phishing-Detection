@echo off
REM Region-level phishing brand identification on the local Phishpedia folder.
REM Run from the project folder:  run_phishpedia.bat
REM Change DATA if your screenshots live somewhere else.
set DATA=D:/phishpedia

echo === 1/3  cleaning: quality check + duplicate groups ===
python scripts/rp_clean.py --root "%DATA%" --out data/phishpedia_clean || goto :err

echo === 2/3  quick check (handcrafted encoder, 1 seed) ===
python scripts/rp_run.py --source manifest --manifest data/phishpedia_clean/manifest.csv ^
  --encoder handcrafted --brands 12 --unseen 4 --ref 5 --q-train 4 --q-cal 2 --q-test 4 ^
  --seeds 0 --no-ocr --out artifacts/rp_phishpedia_check || goto :err

echo === 3/3  main run (DINOv2, 3 seeds) ===
python scripts/rp_run.py --source manifest --manifest data/phishpedia_clean/manifest.csv ^
  --encoder dinov2 --brands 12 --unseen 4 --ref 5 --q-train 4 --q-cal 2 --q-test 4 ^
  --seeds 0 1 2 --no-ocr --out artifacts/rp_phishpedia || goto :err

echo Done. Open artifacts\rp_phishpedia\results.md
goto :eof
:err
echo A step failed - copy the last lines above and send them.
exit /b 1
