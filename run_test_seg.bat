@echo off
REM Windows 批处理脚本 - 分割任务测试

echo ==========================================
echo SAMPromptAD 分割任务测试
echo ==========================================

python test_seg.py ^
    --dataset STWAD ^
    --class_name gangguan ^
    --root-dir ./result-centercore-sam-last ^
    --use-cpu 1 ^
    --vis True ^
    --cal-pro False ^
    --k-shot 1 ^
    --seed 111

echo.
echo 测试完成！
echo 结果保存在: result-centercore-sam-last\STWAD\gangguan\seg\
pause
