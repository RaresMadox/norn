cmake_minimum_required(VERSION 3.20)

project(norn_content_shield LANGUAGES CXX)

set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime DirectML package root containing include/ and lib/")
set(DIRECTML_ROOT "" CACHE PATH "Optional DirectML package root containing include/ and lib/native/")
set(NORN_BUILD_REAL_INFERENCE "AUTO" CACHE STRING "Build ONNX Runtime backed norn and norn_evaluate targets: AUTO, ON, or OFF")
set_property(CACHE NORN_BUILD_REAL_INFERENCE PROPERTY STRINGS AUTO ON OFF)

if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "Path to ONNX Runtime package root containing include/ and lib/" FORCE)
endif()

if(NOT ONNXRUNTIME_ROOT)
    file(GLOB norn_onnxruntime_packages
        LIST_DIRECTORIES true
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Microsoft.ML.OnnxRuntime.DirectML.*")
    if(norn_onnxruntime_packages)
        list(SORT norn_onnxruntime_packages)
        list(REVERSE norn_onnxruntime_packages)
        list(GET norn_onnxruntime_packages 0 norn_detected_onnxruntime_root)
        set(ONNXRUNTIME_ROOT "${norn_detected_onnxruntime_root}" CACHE PATH "Path to ONNX Runtime package root containing include/ and lib/" FORCE)
    endif()
endif()

if(NOT DIRECTML_ROOT)
    file(GLOB norn_directml_packages
        LIST_DIRECTORIES true
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Microsoft.AI.DirectML.*")
    if(norn_directml_packages)
        list(SORT norn_directml_packages)
        list(REVERSE norn_directml_packages)
        list(GET norn_directml_packages 0 norn_detected_directml_root)
        set(DIRECTML_ROOT "${norn_detected_directml_root}" CACHE PATH "Optional DirectML package root containing include/ and lib/native/" FORCE)
    endif()
endif()

set(NORN_ORT_INCLUDE_DIR "")
set(NORN_ORT_LIB_FILE "")
set(NORN_ORT_RUNTIME_DIR "")

if(ONNXRUNTIME_ROOT)
    if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
        set(NORN_ORT_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
    elseif(EXISTS "${ONNXRUNTIME_ROOT}/build/native/include/onnxruntime_cxx_api.h")
        set(NORN_ORT_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/build/native/include")
    endif()

    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
        set(NORN_ORT_LIB_FILE "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
        set(NORN_ORT_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/lib")
    elseif(EXISTS "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native/onnxruntime.lib")
        set(NORN_ORT_LIB_FILE "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native/onnxruntime.lib")
        set(NORN_ORT_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native")
    endif()
endif()

set(NORN_ONNXRUNTIME_READY TRUE)
set(NORN_ONNXRUNTIME_STATUS "ONNX Runtime DirectML package found")
if(NOT ONNXRUNTIME_ROOT)
    set(NORN_ONNXRUNTIME_READY FALSE)
    set(NORN_ONNXRUNTIME_STATUS "ONNXRUNTIME_ROOT is not set")
elseif(NOT NORN_ORT_INCLUDE_DIR)
    set(NORN_ONNXRUNTIME_READY FALSE)
    set(NORN_ONNXRUNTIME_STATUS "Missing onnxruntime_cxx_api.h under ${ONNXRUNTIME_ROOT}/include or ${ONNXRUNTIME_ROOT}/build/native/include")
elseif(NOT EXISTS "${NORN_ORT_INCLUDE_DIR}/dml_provider_factory.h")
    set(NORN_ONNXRUNTIME_READY FALSE)
    set(NORN_ONNXRUNTIME_STATUS "Missing ${NORN_ORT_INCLUDE_DIR}/dml_provider_factory.h")
elseif(NOT NORN_ORT_LIB_FILE)
    set(NORN_ONNXRUNTIME_READY FALSE)
    set(NORN_ONNXRUNTIME_STATUS "Missing onnxruntime.lib under ${ONNXRUNTIME_ROOT}/lib or ${ONNXRUNTIME_ROOT}/runtimes/win-x64/native")
endif()

if(NORN_BUILD_REAL_INFERENCE STREQUAL "ON" AND NOT NORN_ONNXRUNTIME_READY)
    message(FATAL_ERROR
        "Real inference targets require ONNX Runtime DirectML. ${NORN_ONNXRUNTIME_STATUS}.\n"
        "Configure with -DONNXRUNTIME_ROOT=C:/path/to/Microsoft.ML.OnnxRuntime.DirectML.x.y.z "
        "or place the NuGet package under third_party/.")
endif()

set(NORN_ENABLE_REAL_INFERENCE FALSE)
if(NORN_ONNXRUNTIME_READY AND NOT NORN_BUILD_REAL_INFERENCE STREQUAL "OFF")
    set(NORN_ENABLE_REAL_INFERENCE TRUE)
elseif(NORN_BUILD_REAL_INFERENCE STREQUAL "AUTO")
    message(WARNING
        "Building norn without real ONNX inference and skipping norn_evaluate: ${NORN_ONNXRUNTIME_STATUS}.\n"
        "The foreground, overlay, DXGI, and non-inference norn targets will still be generated.\n"
        "To build real inference, install Microsoft.ML.OnnxRuntime.DirectML under third_party/ "
        "or rerun CMake with -DONNXRUNTIME_ROOT=C:/path/to/Microsoft.ML.OnnxRuntime.DirectML.x.y.z.")
endif()

function(configure_common_target target_name)
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(${target_name} PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _WIN32_WINNT=0x0A00
        UNICODE
        _UNICODE
    )
endfunction()

function(configure_onnxruntime_target target_name)
    if(NOT NORN_ONNXRUNTIME_READY)
        message(FATAL_ERROR "ONNX Runtime is required for ${target_name}: ${NORN_ONNXRUNTIME_STATUS}")
    endif()

    target_include_directories(${target_name} PRIVATE ${NORN_ORT_INCLUDE_DIR})
    target_compile_definitions(${target_name} PRIVATE NORN_HAS_ONNXRUNTIME=1)
    target_link_libraries(${target_name} PRIVATE "${NORN_ORT_LIB_FILE}")

    if(EXISTS "${NORN_ORT_RUNTIME_DIR}/onnxruntime.dll")
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${NORN_ORT_RUNTIME_DIR}/onnxruntime.dll"
                "$<TARGET_FILE_DIR:${target_name}>/onnxruntime.dll")
    endif()

    if(EXISTS "${NORN_ORT_RUNTIME_DIR}/onnxruntime_providers_shared.dll")
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${NORN_ORT_RUNTIME_DIR}/onnxruntime_providers_shared.dll"
                "$<TARGET_FILE_DIR:${target_name}>/onnxruntime_providers_shared.dll")
    endif()

    if(DIRECTML_ROOT)
        target_include_directories(${target_name} PRIVATE ${DIRECTML_ROOT}/include)
        if(EXISTS "${DIRECTML_ROOT}/bin/x64-win/DirectML.dll")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${DIRECTML_ROOT}/bin/x64-win/DirectML.dll"
                    "$<TARGET_FILE_DIR:${target_name}>/DirectML.dll")
        elseif(EXISTS "${DIRECTML_ROOT}/lib/native/DirectML.dll")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${DIRECTML_ROOT}/lib/native/DirectML.dll"
                    "$<TARGET_FILE_DIR:${target_name}>/DirectML.dll")
        endif()
    elseif(EXISTS "${ONNXRUNTIME_ROOT}/lib/DirectML.dll")
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_ROOT}/lib/DirectML.dll"
                "$<TARGET_FILE_DIR:${target_name}>/DirectML.dll")
    endif()
endfunction()

add_executable(norn
    app.manifest
    src/AppMonitor.cpp
    src/ContentClassifier.cpp
    src/CropRegion.cpp
    src/DxgiScreenCapturer.cpp
    src/FrameDifferencer.cpp
    src/ImagePreprocessor.cpp
    src/MonitoringController.cpp
    src/OverlayWindow.cpp
    src/RegionDetection.cpp
    src/SelectiveOverlayWindow.cpp
    src/main.cpp
)

configure_common_target(norn)

if(NORN_ENABLE_REAL_INFERENCE)
    configure_onnxruntime_target(norn)
endif()

target_link_libraries(norn PRIVATE
    user32
    d3d11
    dxgi
)

target_link_options(norn PRIVATE
    "/MANIFEST:EMBED"
    "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/app.manifest"
)

add_executable(norn_app_monitor_console
    src/AppMonitor.cpp
    src/AppMonitorConsole.cpp
)
configure_common_target(norn_app_monitor_console)
target_link_libraries(norn_app_monitor_console PRIVATE user32)

add_executable(norn_overlay_console
    src/AppMonitor.cpp
    src/OverlayWindow.cpp
    src/OverlayConsole.cpp
)
configure_common_target(norn_overlay_console)
target_link_libraries(norn_overlay_console PRIVATE user32)

add_executable(norn_dxgi_capture_console
    src/AppMonitor.cpp
    src/CropRegion.cpp
    src/DxgiScreenCapturer.cpp
    src/DxgiCaptureConsole.cpp
)
configure_common_target(norn_dxgi_capture_console)
target_link_libraries(norn_dxgi_capture_console PRIVATE user32 d3d11 dxgi)

if(NORN_ENABLE_REAL_INFERENCE)
    add_executable(norn_evaluate
        src/ContentClassifier.cpp
        src/ImagePreprocessor.cpp
        src/WicImageLoader.cpp
        src/EvaluationConsole.cpp
    )

    configure_common_target(norn_evaluate)
    configure_onnxruntime_target(norn_evaluate)

    target_link_libraries(norn_evaluate PRIVATE
        ole32
        windowscodecs
    )
endif()
