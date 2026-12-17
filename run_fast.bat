@echo off
REM Fast logo-first pipeline on the cleaned Phishpedia set. Run from the project folder.
REM Needs data\phishpedia_clean\manifest.csv (made by scripts\rp_clean.py). About 15-30 min on a laptop CPU.
python scripts/rp_fast.py --manifest data/phishpedia_clean/manifest.csv --out artifacts/fast || goto :err
echo Done. Open artifacts\fast\results.md and the fig_*.png files next to it.
goto :eof
:err
echo A step failed - copy the last lines above and send them.
exit /b 1