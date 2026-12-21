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
