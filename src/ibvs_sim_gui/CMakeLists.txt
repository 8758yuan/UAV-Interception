cmake_minimum_required(VERSION 3.17)
project(ibvs_sim_gui)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
find_package(ament_cmake REQUIRED)
find_package(gz-gui8 REQUIRED)
find_package(gz-transport13 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(Qt5 REQUIRED COMPONENTS Core Quick)

add_library(IbvsCameraView SHARED
  src/IbvsCameraView.cc src/IbvsCameraView.hh src/IbvsCameraView.qrc)
target_compile_features(IbvsCameraView PRIVATE cxx_std_17)
target_compile_options(IbvsCameraView PRIVATE -Wall -Wextra)
target_link_libraries(IbvsCameraView PRIVATE
  gz-gui8::gz-gui8 gz-transport13::gz-transport13
  gz-plugin2::register Qt5::Quick)
install(TARGETS IbvsCameraView LIBRARY DESTINATION lib)
ament_environment_hooks(hooks/gz_gui_plugin_path.dsv.in)

if(BUILD_TESTING)
  enable_testing()
  add_executable(camera_view_test test/camera_view_test.cc)
  target_compile_features(camera_view_test PRIVATE cxx_std_17)
  target_compile_options(camera_view_test PRIVATE -UNDEBUG)
  target_link_libraries(camera_view_test PRIVATE
    gz-gui8::gz-gui8 gz-transport13::gz-transport13 Qt5::Quick)
  add_test(NAME camera_view_independent_updates COMMAND camera_view_test
    $<TARGET_FILE_DIR:IbvsCameraView>
    ${CMAKE_CURRENT_SOURCE_DIR}/../ibvs_sim/config/camera_first_person.config)
  set_tests_properties(camera_view_independent_updates PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen;QT_QUICK_BACKEND=software;GZ_PARTITION=ibvs-camera-view-test;GZ_HOMEDIR=${CMAKE_CURRENT_BINARY_DIR}/test_home")
endif()

ament_package()
