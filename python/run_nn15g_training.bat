@echo off
rem Branch abdirxgeorgos: train the 15-gamma network nn15g on the 25 Nov plant (about 1 h), export it to MATLAB.
rem   Data: our 18 rule-based runs (data_cache; identical on the 25 Nov plant: Prashant changed only the NMPC path)
rem         + Giorgos's 9 step-signal runs (data_cache\GSIG*_minus*C.pt, from branch jargos).
rem   Recipe: v1/v3 settings (cabin weighted: cabin air x4, interior x2), starting from the gamma12 network
rem   (models\nn15g\history\gamma12_step1_suction_density.pt), not warm-started from v1/v2/v3.
rem   Test during training: WLTC rule-based runs at -1, -3, -8, -11 C on the same plant.
rem Output: python\models\nn15g\gamma15_fixed_com.(pt|mat)   Log: python\results\nn15g\training_log.txt
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" ssy226
set GAMMA_DATA=rule+sig
set GAMMA_MODEL_SUBDIR=nn15g
set GAMMA_STATE_W=8:4,7:2
set GAMMA_SIG_REPEAT=1
if not exist results\nn15g mkdir results\nn15g
set LOG=%~dp0results\nn15g\training_log.txt
echo [%date% %time%] started > "%LOG%"
echo [%date% %time%] 1/3 check the training data: rule-based caches + Giorgos step runs, no closed-loop runs >> "%LOG%"
python -u -c "import gamma_net as g; ks=list(g.TRAIN_KEYS)+list(g.TEST_KEYS); miss=[k for k in ks if not g.cache_file(k).exists()]; cl=[k for k in ks if str(k).startswith('C')]; assert not miss, miss; assert not cl, cl; print('OK', len(g.TRAIN_KEYS), 'training runs, test', g.TEST_KEYS)" >> "%LOG%" 2>&1 || goto :fail
python -u -c "import gamma_net as g; print('training runs:', len(g.TRAIN_KEYS), g.TRAIN_KEYS); print('test runs:', g.TEST_KEYS)" >> "%LOG%" 2>&1 || goto :fail
echo [%date% %time%] 2/3 train_gamma15_step2_fixed_com.py 80 60 >> "%LOG%"
python -u train_gamma15_step2_fixed_com.py 80 60 >> "%LOG%" 2>&1 || goto :fail
echo [%date% %time%] 3/3 export_networks_to_matlab.py >> "%LOG%"
python -u export_networks_to_matlab.py >> "%LOG%" 2>&1 || goto :fail
echo [%date% %time%] ALL DONE >> "%LOG%"
exit /b 0
:fail
echo [%date% %time%] FAILED (see above) >> "%LOG%"
exit /b 1
