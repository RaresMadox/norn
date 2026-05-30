@echo off
cd /d E:\Programming\ClaudeProjects\norn

.\out\build-ready\Debug\norn.exe ^
--model ^
.\models\model.onnx ^
--apply-overlay ^
--explicit-threshold ^
0.000001 ^
--region-model ^
.\models\320n.onnx ^
--region-output-format ^
yolov8 ^
--region-input-size ^
320 ^
--region-labels ^
suggestive,suggestive,explicit,explicit,explicit,explicit,explicit,suggestive,suggestive,suggestive,suggestive,suggestive,suggestive,suggestive,explicit,suggestive,suggestive,suggestive ^
--region-explicit-threshold ^
0.25 ^
--region-box-padding ^
0.04 ^
--region-merge-iou ^
0.70 ^
--regional-fallback ^
hide-nothing ^
--always-run-regional-detector
