# run_video_inference

Lightweight C++ project for running video / pose inference using ONNX/ONNX Runtime and OpenCV, built with CMake + Ninja and vcpkg.

## TODO:
- [x] Implement Posetracker for noise removal (noise can't remove much)
   - [ ] create and label own dataset on CVAT
   - [ ] train on own data for model strengthening.
- [ ] Counting and Repetition tracking
- [ ] Quantitative Analysis System

## Repository layout
- [CMakeLists.txt](CMakeLists.txt) — top-level CMake file
- [vcpkg.json](vcpkg.json) — vcpkg manifest for dependencies
- src/ — C++ sources (e.g. [src/video_inference.cpp](src/video_inference.cpp), [src/pose/pose_estimator.cpp](src/pose/pose_estimator.cpp))
- include/ — public headers (e.g. [include/data_types.hpp](include/data_types.hpp), [include/utils.hpp](include/utils.hpp))
- scripts/ — convenience Python scripts (e.g. [scripts/predict.py](scripts/predict.py))
- build/ — out-of-source build directory (ignored by git)

## Prerequisites
- macOS (arm64) or compatible environment
- CMake >= 3.20
- Ninja
- vcpkg (recommended) — see [vcpkg.json](vcpkg.json)
- python 3.12.
- onnx runtime (vcpkg doesn't have onnxruntime)

## Quick build (recommended)
1. Create a venv to install python dependencies to pull yolo pose estimation model and convert it to onnx format.
2. Ensure vcpkg is installed and available. If using vcpkg in a custom path, point CMake to its toolchain file.
3. From repository root:
   ```sh
   cmake -S . -B build -G Ninja \
     -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake \
     -DVCPKG_TARGET_TRIPLET=arm64-osx \
     -DCMAKE_BUILD_TYPE=RelWithDebInfo
   cmake --build build --target run_video_inference