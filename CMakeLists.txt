
cmake_minimum_required(VERSION 3.18)

project(torch_opengl LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --------------------------------------------------
# PyTorch
# --------------------------------------------------

find_package(Torch REQUIRED)

# --------------------------------------------------
# GLFW
# --------------------------------------------------

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(glfw)

# --------------------------------------------------
# GLAD 2 - OpenGL 4.3 Core
# --------------------------------------------------

FetchContent_Declare(
    glad
    GIT_REPOSITORY https://github.com/Dav1dde/glad.git
    GIT_TAG        v2.0.8
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  cmake
)

FetchContent_MakeAvailable(glad)

glad_add_library(
    glad_gl_core_43
    STATIC
    REPRODUCIBLE
    LOADER
    API gl:core=4.3
    EXTENSIONS NONE
)

# --------------------------------------------------
# PyTorch extension
# --------------------------------------------------

add_library(_C SHARED
    csrc/helpers/file.cpp

    csrc/operators/add.cpp
    csrc/operators/copy.cpp
    csrc/operators/empty.cpp
    csrc/operators/empty_strided.cpp
    csrc/operators/uniform.cpp
    csrc/operators/view.cpp
    csrc/operators/index_select.cpp
    csrc/operators/batch_norm.cpp

    csrc/allocator.cpp
    csrc/engine.cpp
    csrc/init.cpp
    csrc/shader.cpp
)

target_compile_definitions(_C PRIVATE
    SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/csrc/shaders"
)

target_include_directories(_C PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(_C PRIVATE
    ${TORCH_LIBRARIES}
    glad_gl_core_43
    glfw
)

separate_arguments(
    TORCH_CXX_FLAGS_LIST
    NATIVE_COMMAND
    "${TORCH_CXX_FLAGS}"
)

target_compile_options(_C PRIVATE
    ${TORCH_CXX_FLAGS_LIST}
)

set_target_properties(_C PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_C"
    POSITION_INDEPENDENT_CODE ON
)

# Windows needs a .pyd extension.
if(WIN32)
    set_target_properties(_C PROPERTIES
        SUFFIX ".pyd"
    )
endif()

# --------------------------------------------------
# Output directories supplied by setup.py
# --------------------------------------------------

set_target_properties(_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY
        "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"

    RUNTIME_OUTPUT_DIRECTORY
        "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"

    LIBRARY_OUTPUT_DIRECTORY_RELEASE
        "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"

    RUNTIME_OUTPUT_DIRECTORY_RELEASE
        "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"

    LIBRARY_OUTPUT_DIRECTORY_DEBUG
        "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"

    RUNTIME_OUTPUT_DIRECTORY_DEBUG
        "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
)
