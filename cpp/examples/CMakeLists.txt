# Goldy C++ Examples

include(FetchContent)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

add_executable(triangle triangle.cpp)
target_link_libraries(triangle PRIVATE goldy::goldy glfw)

add_executable(triangle_headless triangle_headless.cpp)
target_link_libraries(triangle_headless PRIVATE goldy::goldy)

add_executable(compute_simple compute_simple.cpp)
target_link_libraries(compute_simple PRIVATE goldy::goldy)

add_executable(game_of_life game_of_life.cpp)
target_link_libraries(game_of_life PRIVATE goldy::goldy glfw)

if(APPLE)
    set_source_files_properties(triangle.cpp PROPERTIES LANGUAGE OBJCXX)
    set_source_files_properties(game_of_life.cpp PROPERTIES LANGUAGE OBJCXX)
    target_link_libraries(triangle PRIVATE "-framework Cocoa" "-framework QuartzCore")
    target_link_libraries(game_of_life PRIVATE "-framework Cocoa" "-framework QuartzCore")
endif()

set(GOLDY_EXAMPLES triangle triangle_headless compute_simple game_of_life)

# Platform-specific shared library handling for all examples
if(GOLDY_FFI_LIB)
    set(GOLDY_EXAMPLES_RUNTIME_LIBS ${SLANG_LIBS})
    foreach(example IN LISTS GOLDY_EXAMPLES)
        if(APPLE)
            set_target_properties(${example} PROPERTIES
                BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/../../target/release;${CMAKE_CURRENT_SOURCE_DIR}/../../target/debug"
                INSTALL_RPATH "@executable_path/../lib;@executable_path"
            )
        elseif(NOT WIN32)
            set_target_properties(${example} PROPERTIES
                BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/../../target/release;${CMAKE_CURRENT_SOURCE_DIR}/../../target/debug"
                INSTALL_RPATH "$ORIGIN/../lib:$ORIGIN"
            )
        endif()
    endforeach()
    if(WIN32)
        if(GOLDY_FFI_DLL)
            list(PREPEND GOLDY_EXAMPLES_RUNTIME_LIBS "${GOLDY_FFI_DLL}")
        endif()
    else()
        list(PREPEND GOLDY_EXAMPLES_RUNTIME_LIBS "${GOLDY_FFI_LIB}")
    endif()

    # The examples share one output directory, so the libraries are copied
    # there once. `cmake -E copy_if_different` unlinks and recreates its
    # destination, so concurrent copies of the same file (one per example
    # under a parallel build) can fail.
    get_property(GOLDY_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(GOLDY_MULTI_CONFIG)
        set(GOLDY_EXAMPLES_DIR "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
    else()
        set(GOLDY_EXAMPLES_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    set_target_properties(${GOLDY_EXAMPLES} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${GOLDY_EXAMPLES_DIR}"
    )

    if(GOLDY_EXAMPLES_RUNTIME_LIBS)
        add_custom_target(goldy_examples_runtime
            COMMAND ${CMAKE_COMMAND} -E make_directory "${GOLDY_EXAMPLES_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${GOLDY_EXAMPLES_RUNTIME_LIBS}
                "${GOLDY_EXAMPLES_DIR}"
            COMMENT "Copying goldy_ffi and Slang libraries to the examples directory"
            VERBATIM
        )
        if(TARGET goldy_ffi_build)
            add_dependencies(goldy_examples_runtime goldy_ffi_build)
        endif()
        foreach(example IN LISTS GOLDY_EXAMPLES)
            add_dependencies(${example} goldy_examples_runtime)
        endforeach()
    endif()
endif()
