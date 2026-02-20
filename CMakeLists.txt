cmake_minimum_required(VERSION 3.16)
project(EdgeMLDemo)

set(CMAKE_CXX_STANDARD 17)

# Подключаем TFLite
add_subdirectory(
    tensorflow/tensorflow/lite
    ${CMAKE_CURRENT_BINARY_DIR}/tflite
    EXCLUDE_FROM_ALL
)

add_executable(edge_ml main.cpp)

target_link_libraries(edge_ml tensorflow-lite)

target_include_directories(edge_ml PRIVATE
    tensorflow
)
