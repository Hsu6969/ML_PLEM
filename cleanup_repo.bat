@echo off
chcp 65001 >nul
REM 整理 D:\ML_PLEM：刪除舊版與測試用程式 (2026-12-11 確認的清單)
cd /d D:\ML_PLEM
echo 刪除舊版與測試用程式...
git rm -q --ignore-unmatch "merge_bbox.py"
if exist "merge_bbox.py" del /q "merge_bbox.py"
git rm -q --ignore-unmatch "merge_bbox_v2.py"
if exist "merge_bbox_v2.py" del /q "merge_bbox_v2.py"
git rm -q --ignore-unmatch "merge_bbox_v3.py"
if exist "merge_bbox_v3.py" del /q "merge_bbox_v3.py"
git rm -q --ignore-unmatch "build_reid_dataset.py"
if exist "build_reid_dataset.py" del /q "build_reid_dataset.py"
git rm -q --ignore-unmatch "evaluate_all_methods_3groups_v2.py"
if exist "evaluate_all_methods_3groups_v2.py" del /q "evaluate_all_methods_3groups_v2.py"
git rm -q --ignore-unmatch "train_reid_classifier.py"
if exist "train_reid_classifier.py" del /q "train_reid_classifier.py"
git rm -q --ignore-unmatch "batch_rebuild_reid.py"
if exist "batch_rebuild_reid.py" del /q "batch_rebuild_reid.py"
git rm -q --ignore-unmatch "test.py"
if exist "test.py" del /q "test.py"
git rm -q --ignore-unmatch "test2.py"
if exist "test2.py" del /q "test2.py"
git rm -q --ignore-unmatch "test3.py"
if exist "test3.py" del /q "test3.py"
git rm -q --ignore-unmatch "check_dataset_health.py"
if exist "check_dataset_health.py" del /q "check_dataset_health.py"
git rm -q --ignore-unmatch "compare_runs.py"
if exist "compare_runs.py" del /q "compare_runs.py"
git rm -q --ignore-unmatch "diagnose_scenario.py"
if exist "diagnose_scenario.py" del /q "diagnose_scenario.py"
git rm -q --ignore-unmatch "evaluate_hard_subset.py"
if exist "evaluate_hard_subset.py" del /q "evaluate_hard_subset.py"
git rm -q --ignore-unmatch "find_ml_wins_cases.py"
if exist "find_ml_wins_cases.py" del /q "find_ml_wins_cases.py"
echo 刪除 __pycache__、preview、_backup_20261119...
git rm -r -q --cached --ignore-unmatch __pycache__ model/__pycache__
if exist __pycache__ rmdir /s /q __pycache__
if exist model\__pycache__ rmdir /s /q model\__pycache__
if exist preview rmdir /s /q preview
if exist _backup_20261119 rmdir /s /q _backup_20261119
echo.
echo 完成。請用 git status 檢查變更。
git status --short
pause
