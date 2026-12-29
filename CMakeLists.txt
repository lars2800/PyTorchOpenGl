cmake_minimum_required(VERSION 3.18)

project(custom_backend LANGUAGES CXX)

find_package(Torch REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(_C SHARED
    csrc/backend.cpp
    csrc/allocator.cpp
    csrc/operators/add.cpp
)

target_include_directories(_C PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(_C PRIVATE
    ${TORCH_LIBRARIES}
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

# Output directories supplied by setup.py.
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
