cmake_minimum_required(VERSION 3.20)
project(gomoku_training LANGUAGES CXX)

option(GOMOKU_BUILD_PYTHON "Build training and Python solver extensions" ON)
option(GOMOKU_SANITIZE "Instrument the tactical core and its tests with ASan and UBSan" OFF)

add_library(gomoku_core SHARED
    csrc/gomoku_tactics.cpp
    csrc/tactics_board.cpp
    csrc/tactics_pruning.cpp
    csrc/tactics_dfpn.cpp
    csrc/gomoku_rules.cpp
    csrc/native_search.cpp)
target_compile_features(gomoku_core PUBLIC cxx_std_23)
target_include_directories(gomoku_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
set_target_properties(gomoku_core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

find_package(Threads REQUIRED)
set(GOMOKU_ONNX_ROOT "" CACHE PATH "Optional ONNX Runtime C/C++ SDK")
target_link_libraries(gomoku_core PRIVATE Threads::Threads)
add_executable(pbrain-gomoku-tactics csrc/tactical_cli.cpp)
target_link_libraries(pbrain-gomoku-tactics PRIVATE gomoku_core)
set_target_properties(pbrain-gomoku-tactics PROPERTIES INSTALL_RPATH "$ORIGIN/../engine")
if(GOMOKU_ONNX_ROOT)
    find_path(GOMOKU_ORT_HEADERS onnxruntime_cxx_api.h PATHS "${GOMOKU_ONNX_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(GOMOKU_ORT_LIBRARY onnxruntime PATHS "${GOMOKU_ONNX_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    target_include_directories(gomoku_core SYSTEM PRIVATE "${GOMOKU_ORT_HEADERS}")
    target_link_libraries(gomoku_core PRIVATE "${GOMOKU_ORT_LIBRARY}")
    target_compile_definitions(gomoku_core PRIVATE GOMOKU_WITH_ONNX=1)
    set_property(TARGET gomoku_core APPEND PROPERTY INSTALL_RPATH "${GOMOKU_ONNX_ROOT}/lib")
endif()
install(TARGETS pbrain-gomoku-tactics RUNTIME DESTINATION bin)
install(TARGETS gomoku_core LIBRARY DESTINATION engine RUNTIME DESTINATION bin)

if(GOMOKU_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent); print(int(torch.compiled_with_cxx11_abi()))"
        OUTPUT_VARIABLE torch_info OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    string(REPLACE "\n" ";" torch_info "${torch_info}")
    list(GET torch_info 0 torch_root)
    list(GET torch_info 1 torch_abi)
    target_compile_definitions(gomoku_core PUBLIC _GLIBCXX_USE_CXX11_ABI=${torch_abi})

    Python_add_library(genius_tss_ext MODULE WITH_SOABI csrc/tactics_pybind.cpp)
    target_include_directories(genius_tss_ext SYSTEM PRIVATE "${torch_root}/include")
    target_link_libraries(genius_tss_ext PRIVATE gomoku_core)

    Python_add_library(mcgs_fast_ext MODULE WITH_SOABI csrc/mcgs_fast.cpp)
    target_include_directories(mcgs_fast_ext SYSTEM PRIVATE "${torch_root}/include"
        "${torch_root}/include/torch/csrc/api/include")
    target_link_libraries(mcgs_fast_ext PRIVATE gomoku_core)
    foreach(lib torch torch_cpu torch_python c10)
        find_library(GOMOKU_${lib} NAMES ${lib} PATHS "${torch_root}/lib" REQUIRED NO_DEFAULT_PATH)
        target_link_libraries(mcgs_fast_ext PRIVATE "${GOMOKU_${lib}}")
    endforeach()
    set_target_properties(genius_tss_ext mcgs_fast_ext PROPERTIES INSTALL_RPATH "$ORIGIN;${torch_root}/lib")
    install(TARGETS genius_tss_ext mcgs_fast_ext LIBRARY DESTINATION engine RUNTIME DESTINATION engine)
endif()

include(CTest)
set(native_test_targets)
if(BUILD_TESTING)
    foreach(target IN ITEMS tactical_oracle rules_oracle native_shard_diversity search_score_parity winning_continuation_terminal native_shortcut_actions)
        add_executable(${target} tests/${target}.cpp)
        target_link_libraries(${target} PRIVATE gomoku_core)
        add_test(NAME ${target} COMMAND ${target})
        list(APPEND native_test_targets ${target})
    endforeach()

    add_executable(exhaustive_tactics_audit tests/exhaustive_tactics_audit.cpp)
    target_link_libraries(exhaustive_tactics_audit PRIVATE gomoku_core)
    list(APPEND native_test_targets exhaustive_tactics_audit)
    foreach(shape RANGE 0 5)
        add_test(NAME exhaustive_tactics_${shape} COMMAND exhaustive_tactics_audit ${shape})
    endforeach()

    # This test intentionally accesses private implementation state and
    # uses the GNU standard-library umbrella header before doing so.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        foreach(target IN ITEMS dfpn_identity_collision dfpn_group_collision)
            add_executable(${target} tests/${target}.cpp)
            target_link_libraries(${target} PRIVATE gomoku_core)
            add_test(NAME ${target} COMMAND ${target})
            list(APPEND native_test_targets ${target})
        endforeach()
    endif()
endif()

if(GOMOKU_SANITIZE)
    set(sanitized_targets gomoku_core pbrain-gomoku-tactics)
    if(GOMOKU_BUILD_PYTHON)
        list(APPEND sanitized_targets genius_tss_ext mcgs_fast_ext)
    endif()
    list(APPEND sanitized_targets ${native_test_targets})
    foreach(target IN LISTS sanitized_targets)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()
