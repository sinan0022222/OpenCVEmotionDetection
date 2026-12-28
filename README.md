# OpenCV-Emotion-Detection
课程设计：基于OpenCV与C++的实时人脸情绪识别系统

## 项目简介
本项目使用C++与OpenCV4.8.0开发，调用摄像头实时识别人脸，支持多人脸跟踪，识别7种情绪：Angry, Disgust, Fear, Happy, Sad, Surprised, Neutral。
使用ONNX情绪识别模型，加入IOU人脸跟踪、情绪平滑滤波，减少识别闪烁。

## 开发环境
- 编程语言：C++
- OpenCV版本：4.8.0
- 编译环境：Visual Studio
- 模型：ONNX情绪识别模型 + Haar人脸检测器

## 文件说明
- main.cpp：主程序源代码
- emotion.onnx：情绪识别模型
- haarcascade_frontalface_default.xml：人脸检测分类器

## 运行方法
1. 在Visual Studio配置好OpenCV4.8.0环境
2. 将模型文件、xml文件放在程序可执行文件同目录
3. 编译运行，打开电脑摄像头，实时识别人脸情绪
注意：源码内为作者本机绝对路径，部署时请修改 `modelPath`、`faceXml` 为你本机的文件实际路径。
