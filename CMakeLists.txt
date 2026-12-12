cmake_minimum_required(VERSION 3.20)
project(rigfit VERSION 0.9.0 LANGUAGES CXX)

if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RIGFIT_BUILD_TESTS "Build unit tests" ON)
option(RIGFIT_UNLOCK_ALL "Development build with every Pro feature unlocked" OFF)
set(RIGFIT_GUMROAD_PRODUCT_ID "" CACHE STRING "Gumroad product id used to verify license keys")
set(RIGFIT_BUY_URL "" CACHE STRING "Where to buy a Pro key")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(RIGFIT_CORE_SOURCES
  src/catalog.cpp
  src/gguf.cpp
  src/hw_common.cpp
  src/json.cpp
  src/license.cpp
  src/planner.cpp
  src/runtimes.cpp
  src/scan.cpp
  src/sys.cpp
  src/verify.cpp
)
if(APPLE)
  list(APPEND RIGFIT_CORE_SOURCES src/hw_macos.mm)
elseif(WIN32)
  list(APPEND RIGFIT_CORE_SOURCES src/hw_windows.cpp)
else()
  list(APPEND RIGFIT_CORE_SOURCES src/hw_linux.cpp)
endif()

add_library(rigfit_core STATIC ${RIGFIT_CORE_SOURCES})
target_include_directories(rigfit_core PUBLIC src)
target_compile_definitions(rigfit_core PUBLIC
  RIGFIT_VERSION="${PROJECT_VERSION}"
  RIGFIT_GUMROAD_PRODUCT_ID="${RIGFIT_GUMROAD_PRODUCT_ID}"
  RIGFIT_BUY_URL="${RIGFIT_BUY_URL}")
if(RIGFIT_UNLOCK_ALL)
  target_compile_definitions(rigfit_core PUBLIC RIGFIT_UNLOCK_ALL=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(rigfit_core PUBLIC Threads::Threads)
if(APPLE)
  set_source_files_properties(src/hw_macos.mm PROPERTIES COMPILE_FLAGS "-fno-objc-arc")
  target_link_libraries(rigfit_core PUBLIC "-framework Foundation" "-framework Metal" "-framework IOKit")
elseif(WIN32)
  target_link_libraries(rigfit_core PUBLIC dxgi)
  target_compile_definitions(rigfit_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_link_libraries(rigfit_core PUBLIC ${CMAKE_DL_LIBS})
endif()

if(MSVC)
  target_compile_options(rigfit_core PRIVATE /W4 /permissive- /utf-8)
  add_compile_options(/utf-8)
else()
  target_compile_options(rigfit_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(rigfit src/main.cpp)
target_link_libraries(rigfit PRIVATE rigfit_core)
if(NOT MSVC AND NOT APPLE)
  target_link_options(rigfit PRIVATE -static-libstdc++ -static-libgcc)
endif()

install(TARGETS rigfit RUNTIME DESTINATION bin)

if(RIGFIT_BUILD_TESTS)
  enable_testing()
  file(GLOB RIGFIT_TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
  add_executable(rigfit_tests ${RIGFIT_TEST_SOURCES})
  target_include_directories(rigfit_tests PRIVATE third_party/doctest)
  target_link_libraries(rigfit_tests PRIVATE rigfit_core)
  add_test(NAME rigfit_tests COMMAND rigfit_tests)
endif()
