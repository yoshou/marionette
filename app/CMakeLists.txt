add_executable(marionette_pose_cli
    ${CMAKE_CURRENT_LIST_DIR}/pose_cli_app.cpp
)

target_link_libraries(marionette_pose_cli
    PRIVATE
    marionette
    stargazer_sensor_grpc_proto
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
)

target_compile_options(marionette_pose_cli
    PRIVATE
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
)

add_executable(marionette_ir_cli
    ${CMAKE_CURRENT_LIST_DIR}/ir_cli_app.cpp
)

target_include_directories(marionette_ir_cli
    SYSTEM PRIVATE
    ${PCL_INCLUDE_DIRS}
    ${CERES_INCLUDE_DIRS}
)

target_link_libraries(marionette_ir_cli
    PRIVATE
    marionette
    stargazer_sensor_grpc_proto
    ceres
    ${OpenCV_LIBS}
    ${PCL_LIBRARIES}
    nlohmann_json::nlohmann_json
    $<$<NOT:$<BOOL:${WIN32}>>:pthread>
)

target_compile_options(marionette_ir_cli
    PRIVATE
    $<$<CONFIG:RELEASE>:-O2>
    $<$<AND:$<CONFIG:DEBUG>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-g -O0>
)
