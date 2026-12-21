cmake_minimum_required(VERSION 3.10)

if(NOT WIN32 AND MARIONETTE_ENABLE_PROFILING)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -pg")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -pg")
endif()

include_directories(
    SYSTEM ${PCL_INCLUDE_DIRS}
    SYSTEM ${CERES_INCLUDE_DIRS}
)

add_executable(ir_viewer
    ${CMAKE_CURRENT_LIST_DIR}/viewer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/viewer_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shader_utils.cpp
)

target_compile_definitions(ir_viewer
    PUBLIC
    GLOG_NO_ABBREVIATED_SEVERITIES
    GOOGLE_GLOG_DLL_DECL=
    _MBCS
    GLM_ENABLE_EXPERIMENTAL
)

add_dependencies(ir_viewer
    marionette
    stargazer_sensor_grpc_proto
)

target_include_directories(ir_viewer
    SYSTEM PRIVATE
    ${TINYGLTF_INCLUDE_DIRS}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(ir_viewer
    ceres
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp
    ${PCL_LIBRARIES}
    glfw
    marionette
    stargazer_sensor_grpc_proto
    glad::glad
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    $<$<NOT:$<BOOL:${WIN32}>>:protobuf::libprotobuf>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++_reflection>
    nlohmann_json::nlohmann_json
)

target_compile_options(ir_viewer
    PRIVATE
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -Wno-unused-parameter>
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
    $<$<AND:$<CONFIG:DEBUG>,$<CXX_COMPILER_ID:MSVC>>:/Zi /Od>)

if(WIN32)
    add_custom_command(TARGET ir_viewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/third-party/vcpkg_installed/x64-windows/bin"
        "$<TARGET_FILE_DIR:ir_viewer>"
    )
    set_target_properties(ir_viewer PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

target_sources(ir_viewer
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/viewer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.hpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.hpp
)

add_executable(log_viewer_app
    ${CMAKE_CURRENT_LIST_DIR}/viewer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/log_viewer_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shader_utils.cpp
)

target_include_directories(log_viewer_app
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(log_viewer_app
    PUBLIC
    GLOG_NO_ABBREVIATED_SEVERITIES
    GOOGLE_GLOG_DLL_DECL=
    _MBCS
)

add_dependencies(log_viewer_app
    marionette
    stargazer_sensor_grpc_proto
)

target_link_libraries(log_viewer_app
    ceres
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp
    ${PCL_LIBRARIES}
    glfw
    marionette
    stargazer_sensor_grpc_proto
    glad::glad
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    $<$<NOT:$<BOOL:${WIN32}>>:protobuf::libprotobuf>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++_reflection>
)

target_compile_options(log_viewer_app
    PRIVATE
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -Wno-unused-parameter>
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
    $<$<AND:$<CONFIG:DEBUG>,$<CXX_COMPILER_ID:MSVC>>:/Zi /Od>)

target_sources(log_viewer_app
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/viewer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.hpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.hpp
)

add_executable(imu_viewer_app
    ${CMAKE_CURRENT_LIST_DIR}/viewer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/imu_viewer_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shader_utils.cpp
)

target_include_directories(imu_viewer_app
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(imu_viewer_app
    PUBLIC
    GLOG_NO_ABBREVIATED_SEVERITIES
    GOOGLE_GLOG_DLL_DECL=
    _MBCS
)

add_dependencies(imu_viewer_app
    marionette
    stargazer_sensor_grpc_proto
)

target_link_libraries(imu_viewer_app
    ceres
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp
    ${PCL_LIBRARIES}
    glfw
    marionette
    stargazer_sensor_grpc_proto
    glad::glad
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    $<$<NOT:$<BOOL:${WIN32}>>:protobuf::libprotobuf>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++_reflection>
)

if(WIN32)
    add_custom_command(TARGET log_viewer_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/third-party/vcpkg_installed/x64-windows/bin"
        "$<TARGET_FILE_DIR:log_viewer_app>"
    )
    set_target_properties(log_viewer_app PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

target_compile_options(imu_viewer_app
    PRIVATE
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -Wno-unused-parameter>
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
    $<$<AND:$<CONFIG:DEBUG>,$<CXX_COMPILER_ID:MSVC>>:/Zi /Od>)

if(WIN32)
    add_custom_command(TARGET imu_viewer_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/third-party/vcpkg_installed/x64-windows/bin"
        "$<TARGET_FILE_DIR:imu_viewer_app>"
    )
    set_target_properties(imu_viewer_app PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

target_sources(imu_viewer_app
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/viewer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/drawer2d.hpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/widget_drawer.hpp
)

# imu_server_app - GUI application for capturing and visualizing IMU data from IMU hardware
add_executable(imu_server_app
    ${CMAKE_CURRENT_LIST_DIR}/viewer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/box_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/imu_server_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shader_utils.cpp
)

target_include_directories(imu_server_app
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(imu_server_app
    PUBLIC
    GLOG_NO_ABBREVIATED_SEVERITIES
    GOOGLE_GLOG_DLL_DECL=
    _MBCS
    GLM_ENABLE_EXPERIMENTAL
)

add_dependencies(imu_server_app
    stargazer_sensor_grpc_proto
)

target_link_libraries(imu_server_app
    stargazer_sensor_grpc_proto
    marionette
    glfw
    glad::glad
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    $<$<NOT:$<BOOL:${WIN32}>>:protobuf::libprotobuf>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++_reflection>
    $<$<BOOL:${WIN32}>:protobuf::libprotobuf>
    $<$<BOOL:${WIN32}>:gRPC::grpc++_unsecure>
    $<$<BOOL:${WIN32}>:gRPC::grpc++>
    nlohmann_json::nlohmann_json
)

target_compile_options(imu_server_app
    PRIVATE
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -Wno-unused-parameter>
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
    $<$<AND:$<CONFIG:DEBUG>,$<CXX_COMPILER_ID:MSVC>>:/Zi /Od>)

if(WIN32)
    add_custom_command(TARGET imu_server_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/third-party/vcpkg_installed/x64-windows/bin"
        "$<TARGET_FILE_DIR:imu_server_app>"
    )
    set_target_properties(imu_server_app PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

target_sources(imu_server_app
    PRIVATE
)

add_executable(pose_viewer
    ${CMAKE_CURRENT_LIST_DIR}/viewer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/pose_viewer_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shader_utils.cpp
)

target_compile_definitions(pose_viewer
    PUBLIC
    GLOG_NO_ABBREVIATED_SEVERITIES
    GOOGLE_GLOG_DLL_DECL=
    _MBCS
    GLM_ENABLE_EXPERIMENTAL
)

add_dependencies(pose_viewer
    marionette
    stargazer_sensor_grpc_proto
)

target_include_directories(pose_viewer
    SYSTEM PRIVATE
    ${TINYGLTF_INCLUDE_DIRS}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(pose_viewer
    ceres
    glfw
    marionette
    stargazer_sensor_grpc_proto
    glad::glad
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
    $<$<NOT:$<BOOL:${WIN32}>>:protobuf::libprotobuf>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++>
    $<$<NOT:$<BOOL:${WIN32}>>:gRPC::grpc++_reflection>
    nlohmann_json::nlohmann_json
)

target_compile_options(pose_viewer
    PRIVATE
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -Wno-unused-parameter>
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
    $<$<AND:$<CONFIG:DEBUG>,$<CXX_COMPILER_ID:MSVC>>:/Zi /Od>)

target_sources(pose_viewer
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/viewer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sphere_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/grid_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/model_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/bone_drawer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/axis_drawer.hpp
)
