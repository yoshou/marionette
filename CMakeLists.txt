cmake_minimum_required(VERSION 3.10)

project(marionette C CXX)

set(CMAKE_CXX_STANDARD 17)

option(MARIONETTE_ENABLE_TORCH "Enable LibTorch backward AD targets" OFF)
option(MARIONETTE_ENABLE_PROFILING "Enable gprof (-pg) instrumentation" OFF)

include_directories(
    ./src
)

include(third-party/CMakeLists.txt)
include(src/CMakeLists.txt)
include(app/CMakeLists.txt)
include(model_converter/CMakeLists.txt)
include(viewer/CMakeLists.txt)
include(protos/CMakeLists.txt)
include(fonts/CMakeLists.txt)
include(test/CMakeLists.txt)

if(WIN32)
else()
    set(CMAKE_C_FLAGS " -Wall -Wextra -Wno-unused-parameter")
    set(CMAKE_C_FLAGS_DEBUG "-O0 -g")
    set(CMAKE_C_FLAGS_RELEASE "-O2")

    set(MARIONETTE_PROF_FLAG "")
    if(MARIONETTE_ENABLE_PROFILING)
        set(MARIONETTE_PROF_FLAG "-pg")
    endif()
    set(CMAKE_CXX_FLAGS "${MARIONETTE_PROF_FLAG} -Wall -Wextra -Wno-unused-parameter -mavx -march=native")
    set(CMAKE_CXX_FLAGS_DEBUG "${MARIONETTE_PROF_FLAG} -O0 -g -mavx -march=native")
    set(CMAKE_CXX_FLAGS_RELEASE "${MARIONETTE_PROF_FLAG} -O2 -g -mavx -march=native")
endif()
