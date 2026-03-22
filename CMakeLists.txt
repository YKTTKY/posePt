cmake_minimum_required(VERSION 3.10)  
  
project(run_track) 

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
  
set(ONNXRUNTIME_ROOT "/Users/htang/workspace/github/onnxruntime" CACHE PATH "Path to ONNX Runtime source directory")    
set(ONNXRUNTIME_BUILD_DIR "${ONNXRUNTIME_ROOT}/build/MacOS/Release" CACHE PATH "Path to ONNX Runtime build directory")    
  
add_library(onnxruntime SHARED IMPORTED)    
set_target_properties(onnxruntime PROPERTIES    
    IMPORTED_LOCATION "${ONNXRUNTIME_BUILD_DIR}/libonnxruntime.dylib"    
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_ROOT}/include;${ONNXRUNTIME_ROOT}/include/onnxruntime;${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        
)    

find_package(OpenCV REQUIRED)
set(SOURCES
    src/track_pose.cpp
    src/pose/pose_estimator.cpp
    src/pose/pose_tracker.cpp
    src/kalman/kalman_filter.cpp
    src/annotator/angle_graph.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})  
  
target_include_directories(${PROJECT_NAME} PRIVATE 
"${CMAKE_CURRENT_SOURCE_DIR}/src"   # so #include "pose/pose_estimator.h" works
"${CMAKE_CURRENT_SOURCE_DIR}/include" 
"${CMAKE_CURRENT_SOURCE_DIR}/include/kalman" # support kalman headers
"${CMAKE_CURRENT_SOURCE_DIR}/include/pose"
"${CMAKE_CURRENT_SOURCE_DIR}/include/annotator"
"${CMAKE_CURRENT_SOURCE_DIR}/include/analyzer"
)  
target_link_libraries(${PROJECT_NAME} PRIVATE 
    onnxruntime 
    ${OpenCV_LIBS}
)