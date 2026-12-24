cmake_minimum_required(VERSION 3.20)
project(datafill LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Another project can use the library with add_subdirectory(). It then gets no tests or tools.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(top_level ON)
else()
  set(top_level OFF)
endif()

if(top_level AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DATAFILL_BUILD_TESTS "Build the unit tests (needs GoogleTest)" ${top_level})
option(DATAFILL_BUILD_TOOLS "Build the command-line tools" ${top_level})
option(DATAFILL_BUILD_MODEL "Build the neural network model (needs LibTorch)" OFF)
option(DATAFILL_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

# Missing points are stored as NaN, so never enable -ffast-math here.
if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(DATAFILL_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -O1)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

find_package(Eigen3 REQUIRED NO_MODULE)

# The viewer page is a normal HTML file, built into the library as a list of strings.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/viewer_page.html)
file(READ src/viewer_page.html page)
string(LENGTH "${page}" page_length)
set(VIEWER_PAGE_PARTS "")
set(part_start 0)
while(part_start LESS page_length)
  string(SUBSTRING "${page}" ${part_start} 8000 part)
  string(APPEND VIEWER_PAGE_PARTS "R\"PAGE(${part})PAGE\",\n")
  math(EXPR part_start "${part_start} + 8000")
endwhile()
configure_file(src/viewer_page.hpp.in generated/viewer_page.hpp @ONLY)

add_library(datafill
  src/blended.cpp
  src/bones.cpp
  src/bvh.cpp
  src/c3d.cpp
  src/csv.cpp
  src/dataset.cpp
  src/engine.cpp
  src/evaluator.cpp
  src/fill_checks.cpp
  src/filler.cpp
  src/interpolation.cpp
  src/markers.cpp
  src/masker.cpp
  src/pca.cpp
  src/rigid.cpp
  src/sequence.cpp
  src/swaps.cpp
  src/synthetic.cpp
  src/viewer.cpp
  src/weighted_pca.cpp)
target_include_directories(datafill PUBLIC include PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(datafill PRIVATE Eigen3::Eigen)

if(DATAFILL_BUILD_TOOLS)
  add_executable(datafill_eval tools/eval.cpp)
  target_link_libraries(datafill_eval PRIVATE datafill)
  add_executable(datafill_fill tools/fill.cpp)
  target_link_libraries(datafill_fill PRIVATE datafill)
  add_executable(datafill_view tools/view.cpp)
  target_link_libraries(datafill_view PRIVATE datafill)
  add_executable(datafill_data tools/data.cpp)
  target_link_libraries(datafill_data PRIVATE datafill)
  add_executable(datafill_import tools/import.cpp)
  target_link_libraries(datafill_import PRIVATE datafill)
  add_executable(datafill_repair tools/repair.cpp)
  target_link_libraries(datafill_repair PRIVATE datafill)
  add_executable(datafill_bone_eval tools/bone_eval.cpp)
  target_link_libraries(datafill_bone_eval PRIVATE datafill)
  add_executable(datafill_swaps tools/swaps.cpp)
  target_link_libraries(datafill_swaps PRIVATE datafill)
  find_package(Threads REQUIRED)
  add_executable(datafill_swap_eval tools/swap_eval.cpp)
  target_link_libraries(datafill_swap_eval PRIVATE datafill Threads::Threads)
  add_executable(datafill_susu_bones tools/susu_bones.cpp)
  target_link_libraries(datafill_susu_bones PRIVATE datafill Eigen3::Eigen)
endif()

if(DATAFILL_BUILD_MODEL)
  list(APPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libtorch")
  find_package(Torch REQUIRED)
  add_library(datafill_model src/attention.cpp src/model.cpp)
  target_include_directories(datafill_model SYSTEM PUBLIC ${TORCH_INCLUDE_DIRS})
  target_link_libraries(datafill_model PUBLIC datafill ${TORCH_LIBRARIES})
  target_compile_definitions(datafill_model PUBLIC DATAFILL_WITH_MODEL)
  if(DATAFILL_BUILD_TOOLS)
    target_link_libraries(datafill_eval PRIVATE datafill_model)
    target_link_libraries(datafill_fill PRIVATE datafill_model)

    add_executable(datafill_train tools/train.cpp)
    target_link_libraries(datafill_train PRIVATE datafill_model)
  endif()
endif()

if(DATAFILL_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(datafill_tests
    tests/baselines_test.cpp
    tests/bones_test.cpp
    tests/c3d_test.cpp
    tests/csv_test.cpp
    tests/dataset_test.cpp
    tests/engine_test.cpp
    tests/evaluator_test.cpp
    tests/fill_checks_test.cpp
    tests/filler_test.cpp
    tests/markers_test.cpp
    tests/masker_test.cpp
    tests/swaps_test.cpp
    tests/synthetic_test.cpp
    tests/viewer_test.cpp)
  target_link_libraries(datafill_tests PRIVATE datafill GTest::gtest_main)
  if(DATAFILL_BUILD_MODEL)
    target_sources(datafill_tests PRIVATE tests/model_test.cpp)
    target_link_libraries(datafill_tests PRIVATE datafill_model)
  endif()
  if(DATAFILL_SANITIZE)
    # Listing tests trips a false container-overflow inside a GoogleTest that was
    # itself built without sanitizers, so split the run into shards instead.
    set(shards 6)
    math(EXPR last_shard "${shards} - 1")
    foreach(shard RANGE ${last_shard})
      add_test(NAME datafill_tests_${shard} COMMAND datafill_tests)
      set_tests_properties(datafill_tests_${shard} PROPERTIES
        ENVIRONMENT "GTEST_TOTAL_SHARDS=${shards};GTEST_SHARD_INDEX=${shard}")
    endforeach()
  else()
    gtest_discover_tests(datafill_tests)
  endif()
endif()
