@echo off
rem TICK 3.5.0 services on their own data folder (TICK 3.6 upgraded the main TAS database, 3.5 can't open it).
rem Needed while tickgym 1.2 doesn't support TICK 3.6. Close TICK Manager's services first.
set D=%LOCALAPPDATA%\TickTASTool\data-tick35
set V=%LOCALAPPDATA%\TICK\versions\3.5.0
set TickDataService__ListenUrl=http://127.0.0.1:46321
set TickDataService__DatabasePath=%D%\tas-data.db
set TickDataService__ApiKey=tmai-local-%RANDOM%%RANDOM%%RANDOM%
set TickDataService__OptimizerOrigin=http://127.0.0.1:46323
set TickDataService__UserConfigPath=%D%\config.yaml
set TickOptimizer__ListenUrl=http://127.0.0.1:46323
set TickOptimizer__ApiKey=%TickDataService__ApiKey%
set TickOptimizer__DataServiceOrigin=http://127.0.0.1:46321
start "TICK 3.5 data service" /min /d "%V%\data-service" "%V%\data-service\TickDataService.exe"
timeout /t 4 >nul
start "TICK 3.5 optimizer" /min /d "%V%\optimizer" "%V%\optimizer\TickOptimizer.exe"
