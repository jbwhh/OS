cmake_minimum_required(VERSION 3.16)
project(act_infer C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O2 -g -Wall -Wextra")

option(ACT_BACKEND_ORT "启用 ONNX Runtime 后端（任务三 / CPU）" ON)
option(ACT_BACKEND_RKNN "启用 RKNN 后端（任务二 / RK3588 NPU）" OFF)

set(ACT_ORT_ROOT "" CACHE PATH "ONNX Runtime 安装前缀（含 include/ 与 lib/）")
set(ACT_RKNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknpu2"
    CACHE PATH "librknnrt.so 与 rknn_api.h 所在目录")

set(ACT_SOURCES
  src/act_main.c
  src/act_preprocess.c
  src/act_stats.c
)

if(ACT_BACKEND_ORT)
  if(ACT_ORT_ROOT)
    set(ORT_INC "${ACT_ORT_ROOT}/include/onnxruntime")
    find_library(ORT_LIB onnxruntime PATHS "${ACT_ORT_ROOT}/lib" "${ACT_ORT_ROOT}/lib/aarch64" NO_DEFAULT_PATH)
  else()
    set(ORT_INC "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/onnxruntime/include/onnxruntime")
    find_library(ORT_LIB onnxruntime PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/onnxruntime/lib/aarch64" NO_DEFAULT_PATH)
  endif()
  if(NOT ORT_LIB)
    message(FATAL_ERROR "找不到 libonnxruntime.so，请设置 -DACT_ORT_ROOT=<prefix>")
  endif()
  list(APPEND ACT_SOURCES src/act_backend_ort.c)
  add_definitions(-DACT_WITH_ORT=1)
  include_directories(${ORT_INC})
  set(ACT_EXTRA_LIBS ${ORT_LIB})
endif()

if(ACT_BACKEND_RKNN)
  if(NOT EXISTS "${ACT_RKNN_ROOT}/librknnrt.so")
    message(FATAL_ERROR "找不到 ${ACT_RKNN_ROOT}/librknnrt.so")
  endif()
  list(APPEND ACT_SOURCES src/act_backend_rknn.c)
  add_definitions(-DACT_WITH_RKNN=1)
  include_directories(${ACT_RKNN_ROOT})
  list(APPEND ACT_EXTRA_LIBS ${ACT_RKNN_ROOT}/librknnrt.so)
endif()

if(NOT ACT_BACKEND_ORT AND NOT ACT_BACKEND_RKNN)
  message(FATAL_ERROR "至少启用一个后端")
endif()

option(ACT_USE_LIBJPEG "优先使用 libjpeg 解码 JPEG（与 Pillow/libjpeg 对齐，找不到时回退 stb_image）" ON)
if(ACT_USE_LIBJPEG)
  find_package(JPEG QUIET)
  if(JPEG_FOUND)
    add_definitions(-DACT_USE_LIBJPEG=1)
    include_directories(${JPEG_INCLUDE_DIR})
    list(APPEND ACT_EXTRA_LIBS ${JPEG_LIBRARIES})
  else()
    message(WARNING "未找到 libjpeg，回退 stb_image；可用 -DACT_USE_LIBJPEG=OFF 关闭该提示")
  endif()
endif()

find_package(Threads REQUIRED)

add_executable(act_infer ${ACT_SOURCES})
target_include_directories(act_infer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(act_infer PRIVATE m Threads::Threads ${ACT_EXTRA_LIBS})

if(ACT_BACKEND_ORT)
  set_target_properties(act_infer PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/onnxruntime/lib/aarch64"
    INSTALL_RPATH "$ORIGIN/../third_party/onnxruntime/lib/aarch64")
endif()

install(TARGETS act_infer RUNTIME DESTINATION bin)
