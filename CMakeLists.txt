cmake_minimum_required(VERSION 3.20)

project(MatrixGPU LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable Objective-C++
enable_language(OBJCXX)

set(SOURCES
    src/main.cpp
    src/metal_backend.mm
)

add_executable(matrix_gpu ${SOURCES})
target_include_directories(matrix_gpu PRIVATE src)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
target_link_libraries(matrix_gpu PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})

#
# Compile Metal shader directly to .metallib
#

set(METAL_SHADER ${CMAKE_SOURCE_DIR}/src/matmul.metal)

set(METALLIB ${CMAKE_BINARY_DIR}/default.metallib)

add_custom_command(
    OUTPUT ${METALLIB}
    COMMAND xcrun -sdk macosx metal
            ${METAL_SHADER}
            -o ${METALLIB}
    DEPENDS ${METAL_SHADER}
    COMMENT "Compiling Metal shader"
)

add_custom_target(
    shaders
    ALL
    DEPENDS ${METALLIB}
)

add_dependencies(matrix_gpu shaders)

add_custom_command(
    TARGET matrix_gpu 
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${METALLIB}
    $<TARGET_FILE_DIR:matrix_gpu>
)

