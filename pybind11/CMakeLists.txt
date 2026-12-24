cmake_minimum_required(VERSION 3.18)
project(pylri LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED) # RI::Cell_Nearest uses the symmetric eigensolver.
find_path(LIBRI_INCLUDE_DIR RI/physics/Exx.h HINTS "${LibRI_ROOT}/include" "$ENV{LIBRI_DIR}/include" REQUIRED)
find_path(LIBCOMM_INCLUDE_DIR Comm/Comm_Tools.h HINTS "${LibComm_ROOT}/include" "$ENV{LIBCOMM_DIR}/include" REQUIRED)
find_path(CEREAL_INCLUDE_DIR cereal/cereal.hpp REQUIRED)
pybind11_add_module(_exchange NO_EXTRAS libri/exchange.cpp)
target_compile_features(_exchange PRIVATE cxx_std_17)
target_include_directories(_exchange PRIVATE libri)
target_include_directories(_exchange SYSTEM PRIVATE ${LIBRI_INCLUDE_DIR} ${LIBCOMM_INCLUDE_DIR} ${CEREAL_INCLUDE_DIR})
target_link_libraries(_exchange PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX LAPACK::LAPACK BLAS::BLAS)
option(PYLRI_CUDA "Enable CUDA contractions using a CUDA build of LibDDLA" OFF)
option(PYLRI_GDLA "Enable LibGDLA PeriodicEXX contractions" OFF)
if(PYLRI_CUDA OR PYLRI_GDLA)
  find_package(LibDDLA 0.0.7 CONFIG REQUIRED HINTS "${DDLA_ROOT}" "${DDLA_ROOT}/lib64/cmake/LibDDLA")
endif()
if(PYLRI_CUDA)
  target_compile_definitions(_exchange PRIVATE __GPU_RI __DDLA_RI)
  target_link_libraries(_exchange PRIVATE ddla::ddla)
endif()
if(PYLRI_GDLA)
  find_package(LibGDLA CONFIG REQUIRED)
  target_sources(_exchange PRIVATE libgdla/gdla.cpp)
  target_compile_definitions(_exchange PRIVATE PYLRI_GDLA)
  target_link_libraries(_exchange PRIVATE gdla::gdla)
endif()
install(TARGETS _exchange LIBRARY DESTINATION pylri)

option(PYLRI_GW "Build LibRPA G0W0 bindings" OFF)
option(PYLRI_BSE "Build LibBSE kernels and LibRPA G0W0 bindings" OFF)
option(PYLRI_BSE_ELPA "Require the distributed LibBSE eigensolver (implies PYLRI_BSE)" OFF)
if(PYLRI_BSE_ELPA)
  set(PYLRI_BSE ON)
  set(LIBRPA_USE_ELPA ON)
endif()
if(PYLRI_GW OR PYLRI_BSE)
  enable_language(Fortran)
  set(LibRPA_ROOT "$ENV{HOME}/LibRPA" CACHE PATH "LibRPA source checkout")
  set(LibBSE_ROOT "$ENV{HOME}/LibBSE" CACHE PATH "LibBSE source checkout")
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(BUILD_SHARED_LIBS OFF)
  set(LIBRPA_ENABLE_DRIVER OFF CACHE BOOL "" FORCE)
  set(LIBRPA_ENABLE_TEST OFF CACHE BOOL "" FORCE)
  set(LIBRPA_VERBOSE_OUTPUT OFF CACHE BOOL "" FORCE)
  set(LIBRPA_USE_LIBRI ON CACHE BOOL "" FORCE)
  if(PYLRI_BSE)
    # MolecularLri needs LR.h. Use the same RI tensor ABI in
    # LibRPA, keeping these headers separate from the _exchange extension.
    set(thirdparty "${LibBSE_ROOT}/thirdparty")
    set(LibBSE_LibRI_ROOT "${thirdparty}/LibRI" CACHE PATH "LibRI for LibBSE and LibRPA")
    set(LIBRI_INCLUDE_DIR "${LibBSE_LibRI_ROOT}/include")
    if(NOT EXISTS "${LIBRI_INCLUDE_DIR}/RI/ri/LRI.h" AND EXISTS "${LIBRI_INCLUDE_DIR}/RI/ri/LRI/LRI.h")
      # LibRPA's configure probes still include the pre-reorganization path.
      set(ri_compat "${CMAKE_CURRENT_BINARY_DIR}/libri-compat")
      file(WRITE "${ri_compat}/RI/ri/LRI.h" "#include <RI/ri/LRI/LRI.h>\n")
      add_library(mbpt_libri INTERFACE)
      target_include_directories(mbpt_libri INTERFACE "${LIBRI_INCLUDE_DIR}" "${ri_compat}")
      add_library(LibRI::LibRI ALIAS mbpt_libri)
    endif()
    set(LIBCOMM_INCLUDE_DIR "${thirdparty}/LibComm/include")
    set(CEREAL_INCLUDE_DIR "${thirdparty}/cereal-1.3.0/include")
    if(NOT GREENX_SOURCE_DIR AND NOT GREENX_PATH)
      set(GREENX_SOURCE_DIR "${thirdparty}/greenX")
    endif()
  else()
    # The exchange headers may be a different LibRI generation. Let
    # standalone LibRPA resolve its own pinned dependencies.
    set(LIBRI_INCLUDE_DIR "")
    set(LIBCOMM_INCLUDE_DIR "")
    set(CEREAL_INCLUDE_DIR "")
  endif()
  add_subdirectory("${LibRPA_ROOT}" LibRPA EXCLUDE_FROM_ALL)
  pybind11_add_module(mbpt NO_EXTRAS librpa/gw.cpp librpa/screening.cpp)
  # ELPA includes complex.h. In GNU dialects its I macro collides with
  # atom indices in the LibRPA C++ headers.
  set_target_properties(mbpt PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  target_link_libraries(mbpt PRIVATE rpa_lib MPI::MPI_CXX OpenMP::OpenMP_CXX)
  if(PYLRI_BSE)
    # The in-memory API has no dependency on the driver or file readers.
    set(bse "${LibBSE_ROOT}/src")
    target_sources(mbpt PRIVATE libbse/bse.cpp
      "${bse}/bse/molecular_lri.cpp" "${bse}/parameter/parameter.cpp"
      "${bse}/utils/memory.cpp" "${bse}/utils/profiler.cpp")
    # Newer MolecularLri versions also link the node-shared kernel path.
    if(EXISTS "${bse}/bse/kernel_coefficients.cpp")
      target_sources(mbpt PRIVATE
        "${bse}/bse/kernel_coefficients.cpp" "${bse}/bse/interaction_ownership.cpp"
        "${bse}/bse/screened_cells.cpp" "${bse}/bse/kernel_pairs.cpp"
        "${bse}/bse/kernel_block_exchange.cpp" "${bse}/bse/real_coefficient_transform.cpp"
        "${bse}/io/node_shared_coefficients.cpp" "${bse}/utils/node_shared_array.cpp")
    endif()
    target_compile_definitions(mbpt PRIVATE PYLRI_BSE)
    if(LIBRPA_USE_ELPA AND EXISTS "${bse}/interface/distributed_linalg.cpp")
      target_sources(mbpt PRIVATE libbse/solver.cpp
        "${bse}/bse/elpa_solver.cpp" "${bse}/interface/distributed_linalg.cpp")
      # The same source also contains LibBSE's zero-Q skew solver.
      target_compile_definitions(mbpt PRIVATE PYLRI_BSE_ELPA HAVE_SKEWSYMMETRIC)
    elseif(PYLRI_BSE_ELPA)
      message(FATAL_ERROR "PYLRI_BSE_ELPA requires LibBSE with the paired ELPA solver and LibRPA with ELPA enabled")
    endif()
    target_include_directories(mbpt PRIVATE "${bse}"
      "${LIBRI_INCLUDE_DIR}" "${LIBCOMM_INCLUDE_DIR}" "${CEREAL_INCLUDE_DIR}")
  endif()
  # Both projects have utils/profiler.h. LibBSE resolves its copy via -I.
  target_include_directories(mbpt PRIVATE "${LibRPA_ROOT}/src")
  install(TARGETS mbpt LIBRARY DESTINATION pylri)
endif()
