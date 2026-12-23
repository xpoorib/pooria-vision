cmake_minimum_required(VERSION 3.16)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" PV_VERSION LIMIT_COUNT 1)
project(pooria_vision VERSION ${PV_VERSION} LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(MSVC)
  message(FATAL_ERROR "POORIA runtime requires GCC or Clang (on Windows use MSYS2 UCRT64).")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(POR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pooria-language")
if(NOT EXISTS "${POR}/src/vm.c")
  execute_process(
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/fetch-pooria.py" --dest "${POR}"
    RESULT_VARIABLE FETCH_RC
  )
  if(NOT FETCH_RC EQUAL 0)
    message(FATAL_ERROR "Failed to fetch pooria-language sources")
  endif()
endif()

set(GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GEN}")
file(GLOB POR_SRC CONFIGURE_DEPENDS "${POR}/src/*.c")
file(GLOB POR_LIB CONFIGURE_DEPENDS "${POR}/lib/*.por")
file(GLOB PV_MODULES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/modules/*.por")

add_custom_command(
  OUTPUT "${GEN}/stdlib_gen.c"
  COMMAND ${CMAKE_COMMAND} -E remove_directory "${GEN}/lib"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${GEN}/lib"
  COMMAND ${CMAKE_COMMAND} -E copy ${POR_LIB} ${PV_MODULES} "${GEN}/lib"
  COMMAND Python3::Interpreter "${POR}/tools/embed.py" "${GEN}/lib" "${GEN}/stdlib_gen.c"
  DEPENDS ${POR_LIB} ${PV_MODULES} "${POR}/tools/embed.py"
  COMMENT "Embedding POORIA standard library + POORIA Vision modules" VERBATIM)

add_library(pooria STATIC ${POR_SRC} "${GEN}/stdlib_gen.c")
target_include_directories(pooria PUBLIC "${POR}/src")
set_source_files_properties("${POR}/src/natives.c" PROPERTIES COMPILE_DEFINITIONS "native_find=por_core_native_find")
set_source_files_properties("${POR}/src/cli.c" PROPERTIES COMPILE_DEFINITIONS "main=por_cli_main")
target_compile_options(pooria PRIVATE -w)
if(WIN32)
  target_link_libraries(pooria PUBLIC ws2_32)
else()
  target_link_libraries(pooria PUBLIC m)
endif()

add_executable(pooria-vision cli/main.c runtime/pv_bridge.c)
target_include_directories(pooria-vision PRIVATE runtime "${POR}/src")
target_compile_definitions(pooria-vision PRIVATE PV_VERSION="${PV_VERSION}")
target_compile_options(pooria-vision PRIVATE -Wall -Wextra)
target_link_libraries(pooria-vision PRIVATE pooria)
if(WIN32)
  target_link_options(pooria-vision PRIVATE -Wl,--stack,33554432)
endif()
