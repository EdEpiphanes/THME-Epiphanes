@echo off
rem Rebuilds src/inference/gpu/kernels/quants.ptx (needs Visual Studio 2022 build tools and CUDA 13).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe" -ptx -arch=compute_89 -O3 "%~dp0..\src\inference\gpu\kernels\quants.cu" -o "%~dp0..\src\inference\gpu\kernels\quants.ptx"
