cmake_minimum_required(VERSION 3.20)
project(sa3_cpp VERSION 0.2.9 LANGUAGES C CXX)

include(CTest)

if(WIN32)
    # ggml's Vulkan shader helper is an ExternalProject. Its default nested
    # directory can break MSBuild tracking in longer checkout/build paths.
    # Keep all external build components near this build root; leave ggml clean.
    include(ExternalProject)
    set_property(DIRECTORY PROPERTY EP_BASE "${CMAKE_BINARY_DIR}/ep")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Put our binaries next to the ggml DLLs so tools run without PATH juggling.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Backend toggles (forwarded to the vanilla ggml submodule).
# CUDA is our first-class target; others are end-stage goals.
option(SA3_CUDA   "Build the GGML CUDA backend"        OFF)
option(SA3_VULKAN "Build the GGML Vulkan backend"      OFF)
option(SA3_METAL  "Build the GGML Metal backend"       OFF)
option(SA3_HIP    "Build the GGML HIP/ROCm backend"    OFF)

# iOS (and any host that only wants the library) has no use for the CLI tools -- they are
# executables with argv and stdout, and an app bundle cannot run them anyway. Default it off when
# cross-compiling to iOS so a library build does not fail on tools it was never going to ship.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(SA3_BUILD_TOOLS_DEFAULT OFF)
else()
    set(SA3_BUILD_TOOLS_DEFAULT ON)
endif()
option(SA3_BUILD_TOOLS "Build the CLI tools and tests" ${SA3_BUILD_TOOLS_DEFAULT})
option(SA3_BUILD_SAT "Build the optional classic stable-audio-tools component, CLI, and tests" OFF)
option(SA3_STATIC "Build libsa3 as a static library (for embedding in an app binary)" OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    # An iOS app links a static archive or an embedded framework; a bare .dylib is not signable
    # on its own. Static keeps the whole thing inside the app binary.
    set(SA3_STATIC ON CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
endif()

if(SA3_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    # CUDA graphs need Ampere+ (CC >= 8.0). On older cards a stale GGML_CUDA_GRAPHS=ON
    # compiles graph code that prints "disabling CUDA graphs" at runtime. Force it OFF only
    # when we can PROVE the build targets exclusively pre-Ampere GPUs: every entry of
    # CMAKE_CUDA_ARCHITECTURES is a plain number < 80. Any non-numeric token (native, all,
    # all-major) means the arch is unknown at configure time, and any entry >= 80 means an
    # Ampere+ target is present, so in both cases we leave the ggml default untouched (this
    # is why -DCMAKE_CUDA_ARCHITECTURES=native must NOT disable graphs on capable hardware).
    if(CMAKE_CUDA_ARCHITECTURES)
        set(_sa3_all_pre_ampere ON)
        set(_sa3_any_numeric OFF)
        foreach(_arch ${CMAKE_CUDA_ARCHITECTURES})
            string(REGEX REPLACE "-(real|virtual)$" "" _arch_num "${_arch}")
            if(_arch_num MATCHES "^[0-9]+$")
                set(_sa3_any_numeric ON)
                if(_arch_num GREATER_EQUAL 80)
                    set(_sa3_all_pre_ampere OFF)
                    break()
                endif()
            else()
                set(_sa3_all_pre_ampere OFF)   # native/all/unknown -> can't prove pre-Ampere
                break()
            endif()
        endforeach()
        if(_sa3_any_numeric AND _sa3_all_pre_ampere)
            set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
            message(STATUS "SA3_CUDA: CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} is all pre-Ampere; forcing GGML_CUDA_GRAPHS=OFF")
        endif()
    endif()
endif()
if(SA3_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()
if(SA3_METAL)
    set(GGML_METAL ON CACHE BOOL "" FORCE)
endif()
if(SA3_HIP)
    set(GGML_HIP ON CACHE BOOL "" FORCE)
endif()

# Fast CPU matrix kernels. Standalone ggml leaves them out unless asked (llama.cpp asks); they make
# CPU renders 1.6-2x faster on a Ryzen 9900X. -DGGML_LLAMAFILE=OFF still turns them off, and a build
# folder configured before this line keeps its old OFF until that option is passed or the folder is new.
if(NOT DEFINED GGML_LLAMAFILE_DEFAULT)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()

# The pinned SA3 ggml fork carries the small autodiff/backend patch stack documented in
# docs/GGML_FORK.md; the model itself still uses standard ggml operations.
# Fresh checkouts that were not cloned with --recurse-submodules have an empty ggml/.
# Initialize it here so clean CMake/CTest configure runs do not depend on out-of-tree copies.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
        message(STATUS "Initializing ggml submodule")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive ggml
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            RESULT_VARIABLE SA3_GGML_SUBMODULE_RESULT)
    endif()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
        message(FATAL_ERROR
            "ggml checkout is missing. Run `git submodule update --init --recursive ggml` "
            "from ${CMAKE_CURRENT_SOURCE_DIR} and reconfigure.")
    endif()
endif()

# Existing clones can retain an older submodule checkout after pulling a parent-repository update.
# Detect that state without modifying the checkout: maintainers may intentionally have local ggml
# work, so configuration should explain the reproducible update command rather than overwrite it.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD:ggml
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE SA3_GGML_PIN_RESULT
        OUTPUT_VARIABLE SA3_GGML_PIN
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C ggml rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE SA3_GGML_HEAD_RESULT
        OUTPUT_VARIABLE SA3_GGML_HEAD
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(SA3_GGML_PIN_RESULT EQUAL 0 AND SA3_GGML_HEAD_RESULT EQUAL 0 AND
       NOT SA3_GGML_PIN STREQUAL SA3_GGML_HEAD)
        message(WARNING
            "ggml is checked out at ${SA3_GGML_HEAD}, but this sa3.cpp revision pins "
            "${SA3_GGML_PIN}. To use the tested dependency, run `git submodule sync --recursive` "
            "then `git submodule update --init --recursive`. Local ggml work was not modified.")
    endif()
endif()

# Plugins load sa3.dll into a DAW process, where Windows binds an import of ggml.dll to any
# ggml.dll already loaded, from whatever folder: an older release of one of our plugins, or
# another vendor's ggml-based plugin, would hand this build its ggml. SA3_PRIVATE_GGML names
# the ggml libraries after the backend and the exact ggml commit (sa3-vulkan-ca7bcb6f-ggml.dll,
# sa3-vulkan-ca7bcb6f-ggml-base.dll, ...), so a plugin only ever shares ggml with a build of the
# same code. Off by default: the release packages keep ggml.dll, as gary4local expects.
option(SA3_PRIVATE_GGML "Name ggml's shared libraries sa3-<backend>-<ggml commit>-ggml* (for plugins)" OFF)
if(SA3_PRIVATE_GGML)
    if(SA3_STATIC OR (DEFINED BUILD_SHARED_LIBS AND NOT BUILD_SHARED_LIBS))
        message(FATAL_ERROR "SA3_PRIVATE_GGML names shared libraries; it cannot be used with a static ggml")
    endif()
    set(_sa3_backends "")
    foreach(_backend CUDA VULKAN METAL HIP)
        if(GGML_${_backend})
            string(TOLOWER "${_backend}" _backend_lower)
            list(APPEND _sa3_backends "${_backend_lower}")
        endif()
    endforeach()
    if(NOT _sa3_backends)
        set(_sa3_backends "cpu")
    endif()
    string(REPLACE ";" "-" _sa3_backend_tag "${_sa3_backends}")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C ggml rev-parse --short=8 HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE _sa3_ggml_short_result
        OUTPUT_VARIABLE _sa3_ggml_short
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(NOT GIT_FOUND OR NOT _sa3_ggml_short_result EQUAL 0 OR NOT _sa3_ggml_short)
        message(FATAL_ERROR "SA3_PRIVATE_GGML needs git to read the ggml commit; set GGML_LIBRARY_PREFIX yourself instead")
    endif()
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C ggml status --porcelain --untracked-files=no
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE _sa3_ggml_dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    set(_sa3_ggml_prefix "sa3-${_sa3_backend_tag}-${_sa3_ggml_short}-")
    if(_sa3_ggml_dirty)
        # Local ggml edits are not the commit the name claims; keep them from matching a clean build.
        set(_sa3_ggml_prefix "sa3-${_sa3_backend_tag}-${_sa3_ggml_short}-dirty-")
        message(WARNING "ggml has local changes; its libraries are named ${_sa3_ggml_prefix}ggml*")
    endif()
    # A cache entry, not a plain variable: ggml's own cmake_minimum_required would hide the latter.
    set(GGML_LIBRARY_PREFIX "${_sa3_ggml_prefix}" CACHE STRING "prefix for ggml's shared library file names" FORCE)
    set(SA3_COMPUTED_GGML_PREFIX "${_sa3_ggml_prefix}" CACHE INTERNAL "")
    message(STATUS "SA3_PRIVATE_GGML: ggml libraries are named ${_sa3_ggml_prefix}ggml*")
elseif(DEFINED SA3_COMPUTED_GGML_PREFIX AND GGML_LIBRARY_PREFIX STREQUAL SA3_COMPUTED_GGML_PREFIX)
    # Switched back off: drop the name this option chose, but keep one a user set by hand.
    set(GGML_LIBRARY_PREFIX "" CACHE STRING "prefix for ggml's shared library file names" FORCE)
    unset(SA3_COMPUTED_GGML_PREFIX CACHE)
endif()

# ggml's asserts print __FILE__, so a library otherwise carries the absolute path of the folder it
# was built in, including inside ggml-cuda's device code. Plugin builds ship to other people, so they
# trim it by default. Off elsewhere, where a full path in an assert is what a developer wants.
option(SA3_TRIM_SOURCE_PATHS "Remove this source folder from paths compiled into the libraries" ${SA3_PRIVATE_GGML})
if(SA3_TRIM_SOURCE_PATHS)
    file(TO_NATIVE_PATH "${CMAKE_CURRENT_SOURCE_DIR}" _sa3_native_source_dir)
    add_compile_options(
        "$<$<COMPILE_LANG_AND_ID:C,MSVC>:/d1trimfile:${_sa3_native_source_dir}>"
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/d1trimfile:${_sa3_native_source_dir}>"
        "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>"
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>")
    if(MSVC)
        add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d1trimfile:${_sa3_native_source_dir}>")
    else()
        add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>")
    endif()
endif()
add_subdirectory(ggml)

# src/ is header-driven (acestep style); add library/tool targets here as phases land.
add_library(sa3 INTERFACE)
target_include_directories(sa3 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3 INTERFACE ggml)

# Optional classic stable-audio-tools component. Kept independent of the CLI
# switch so an embedding application can link the SAT family without building any tools.
if(SA3_BUILD_SAT)
    add_library(sa3_sat STATIC src/sat/pipeline.cpp)
    target_link_libraries(sa3_sat PUBLIC sa3)
    # libsa3 links it into a shared library on Unix.
    set_target_properties(sa3_sat PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# --- tools -----------------------------------------------------------------
if(SA3_BUILD_TOOLS)
# Dataset metadata analysis is a CPU-only tool, independent of models and ggml.
add_executable(sa3-audio-analyze tools/sa3-audio-analyze.cpp vendor/yyjson/yyjson.c)
target_include_directories(sa3-audio-analyze PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/vendor ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-smoke tools/sa3-smoke.cpp)
target_link_libraries(sa3-smoke PRIVATE sa3)

add_executable(sa3-codec tools/sa3-codec.cpp)
target_link_libraries(sa3-codec PRIVATE sa3)

add_executable(sa3-textenc tools/sa3-textenc.cpp)
target_link_libraries(sa3-textenc PRIVATE sa3)

add_executable(sa3-dit tools/sa3-dit.cpp)
target_link_libraries(sa3-dit PRIVATE sa3)

add_executable(sa3-textmusic tools/sa3-textmusic.cpp)
target_link_libraries(sa3-textmusic PRIVATE sa3)

if(SA3_BUILD_SAT)
    add_executable(sat-generate tools/sat-generate.cpp)
    target_link_libraries(sat-generate PRIVATE sa3_sat)
endif()

add_executable(sa3-tokenize tools/sa3-tokenize.cpp)
target_link_libraries(sa3-tokenize PRIVATE sa3)

add_executable(sa3-generate tools/sa3-generate.cpp)
target_link_libraries(sa3-generate PRIVATE sa3)

add_executable(sa3-train tools/sa3-train.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train PRIVATE sa3)
target_include_directories(sa3-train PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

# sa3-server: HTTP over the pipeline. Vendored cpp-httplib (split impl) + yyjson (C).
find_package(Threads REQUIRED)
add_executable(sa3-server tools/sa3-server.cpp
    vendor/cpp-httplib/httplib.cpp
    vendor/yyjson/yyjson.c)
target_link_libraries(sa3-server PRIVATE sa3 Threads::Threads)
target_compile_definitions(sa3-server PRIVATE SA3_VERSION_STRING="${PROJECT_VERSION}")
target_include_directories(sa3-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/cpp-httplib
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
if(SA3_BUILD_SAT)
    add_executable(sat-server tools/sat-server.cpp
        vendor/cpp-httplib/httplib.cpp
        vendor/yyjson/yyjson.c)
    target_link_libraries(sat-server PRIVATE sa3_sat Threads::Threads)
    target_compile_definitions(sat-server PRIVATE SA3_VERSION_STRING="${PROJECT_VERSION}")
    target_include_directories(sat-server PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/vendor
        ${CMAKE_CURRENT_SOURCE_DIR}/vendor/cpp-httplib
        ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
endif()
if(MSVC)
    set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp PROPERTIES COMPILE_FLAGS /w)
else()
    set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp PROPERTIES COMPILE_FLAGS -w)
endif()

# sa3-train-web: standalone HTTP companion that drives `sa3-train` behind a browser UI.
# Does NOT modify sa3-server or the training code; spawns sa3-train as a subprocess,
# streams metrics.jsonl + stdout, and serves training artifacts. Pure C++, no Node.
add_executable(sa3-train-web tools/sa3-train-web.cpp
    src/train_web_run.h
    src/embedded_train_web.h
    vendor/cpp-httplib/httplib.cpp
    vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-web PRIVATE sa3 Threads::Threads)
if(WIN32)
    target_link_libraries(sa3-train-web PRIVATE ole32 uuid user32)
endif()
target_include_directories(sa3-train-web PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/cpp-httplib
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp PROPERTIES COMPILE_FLAGS /w)
else()
    set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp PROPERTIES COMPILE_FLAGS -w)
endif()

# sa3-lora-convert: native safetensors->gguf LoRA conversion (no Python; src/lora_convert.h). Uses yyjson.
add_executable(sa3-lora-convert tools/sa3-lora-convert.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-lora-convert PRIVATE sa3)
target_include_directories(sa3-lora-convert PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

# sa3-quantize: compress F16/F32 weight matrices to Q4_K / Q6_K (K-quant "Q4_K_M" mix).
add_executable(sa3-quantize tools/sa3-quantize.cpp)
target_link_libraries(sa3-quantize PRIVATE sa3)

# sa3-quant-check: per-tensor dequant validation (cosine vs the F16/F32 source).
add_executable(sa3-quant-check tools/sa3-quant-check.cpp)
target_link_libraries(sa3-quant-check PRIVATE sa3)

# sa3-quant-eval: compare original vs quantized model outputs end-to-end.
add_executable(sa3-quant-eval tools/sa3-quant-eval.cpp)
target_link_libraries(sa3-quant-eval PRIVATE sa3)

add_executable(sa3-train-config-test tests/train_config_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-config-test PRIVATE sa3)
target_include_directories(sa3-train-config-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-cli-control-test tests/train_cli_control_test.cpp vendor/yyjson/yyjson.c)
target_include_directories(sa3-train-cli-control-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-dataset-test tests/train_dataset_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-dataset-test PRIVATE sa3)
target_include_directories(sa3-train-dataset-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-model-paths-test tests/train_model_paths_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-model-paths-test PRIVATE sa3)
target_include_directories(sa3-train-model-paths-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-audio-test tests/train_audio_test.cpp)
target_link_libraries(sa3-train-audio-test PRIVATE sa3)

add_executable(sa3-train-same-compile-test tests/train_same_compile_test.cpp)
target_link_libraries(sa3-train-same-compile-test PRIVATE sa3)

add_executable(sa3-train-conditioning-compile-test tests/train_conditioning_compile_test.cpp)
target_link_libraries(sa3-train-conditioning-compile-test PRIVATE sa3)

add_executable(sa3-train-diffusion-test tests/train_diffusion_test.cpp)
target_link_libraries(sa3-train-diffusion-test PRIVATE sa3)

add_executable(sa3-train-lora-test tests/train_lora_test.cpp)
target_link_libraries(sa3-train-lora-test PRIVATE sa3)

add_executable(sa3-train-dit-compile-test tests/train_dit_compile_test.cpp)
target_link_libraries(sa3-train-dit-compile-test PRIVATE sa3)

add_executable(sa3-train-optimizer-test tests/train_optimizer_test.cpp)
target_link_libraries(sa3-train-optimizer-test PRIVATE sa3)

add_executable(sa3-train-loop-compile-test tests/train_loop_compile_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-loop-compile-test PRIVATE sa3)
target_include_directories(sa3-train-loop-compile-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-checkpoint-test tests/train_checkpoint_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-checkpoint-test PRIVATE sa3)
target_include_directories(sa3-train-checkpoint-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-prompt-test tests/train_prompt_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-train-prompt-test PRIVATE sa3)
target_include_directories(sa3-train-prompt-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-train-inpaint-test tests/train_inpaint_test.cpp)
target_link_libraries(sa3-train-inpaint-test PRIVATE sa3)

add_executable(sa3-dit-lin-functional-test tests/dit_lin_functional_test.cpp)
target_link_libraries(sa3-dit-lin-functional-test PRIVATE sa3)

add_executable(sa3-lora-compose-test tests/lora_compose_test.cpp)
target_link_libraries(sa3-lora-compose-test PRIVATE sa3)

add_executable(sa3-lora-merge-capacity-test tests/lora_merge_capacity_test.cpp)
target_link_libraries(sa3-lora-merge-capacity-test PRIVATE sa3)

add_executable(sa3-lora-legacy-test tests/lora_legacy_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-lora-legacy-test PRIVATE sa3)
target_include_directories(sa3-lora-legacy-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-lora-convert-bounds-test tests/lora_convert_bounds_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-lora-convert-bounds-test PRIVATE sa3)
target_include_directories(sa3-lora-convert-bounds-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-model-paths-ae-test tests/model_paths_ae_test.cpp)
target_link_libraries(sa3-model-paths-ae-test PRIVATE sa3)

add_executable(sa3-lora-quant-merge-test tests/lora_quant_merge_test.cpp)
target_link_libraries(sa3-lora-quant-merge-test PRIVATE sa3)

add_executable(sa3-lora-f16-adapter-test tests/lora_f16_adapter_test.cpp)
target_link_libraries(sa3-lora-f16-adapter-test PRIVATE sa3)

add_executable(sa3-latents-cache-test tests/latents_cache_test.cpp vendor/yyjson/yyjson.c)
target_link_libraries(sa3-latents-cache-test PRIVATE sa3)
target_include_directories(sa3-latents-cache-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)

add_executable(sa3-continuation-splice-test tests/continuation_splice_test.cpp)
target_link_libraries(sa3-continuation-splice-test PRIVATE sa3)

add_executable(sa3-sampling-schedule-test tests/sampling_schedule_test.cpp)
target_link_libraries(sa3-sampling-schedule-test PRIVATE sa3)
add_executable(sa3-padding-mask-test tests/padding_mask_test.cpp)
target_link_libraries(sa3-padding-mask-test PRIVATE sa3)
add_executable(sa3-lora-envelope-test tests/lora_envelope_test.cpp)
target_link_libraries(sa3-lora-envelope-test PRIVATE sa3)
add_executable(sa3-lora-filter-test tests/lora_filter_test.cpp)
target_include_directories(sa3-lora-filter-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(sa3-torch-parity-test tests/torch_parity_test.cpp)
target_link_libraries(sa3-torch-parity-test PRIVATE sa3)

add_executable(sa3-lora-resolve-test tests/lora_resolve_test.cpp)
target_link_libraries(sa3-lora-resolve-test PRIVATE sa3)

add_executable(sa3-backend-compute-status-test tests/backend_compute_status_test.cpp)
target_link_libraries(sa3-backend-compute-status-test PRIVATE sa3)

add_executable(sa3-set-wide-row-test tests/set_wide_row_test.cpp)
target_link_libraries(sa3-set-wide-row-test PRIVATE sa3)

add_executable(sa3-control-signal-test tests/control_signal_test.cpp)
target_include_directories(sa3-control-signal-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(sa3-latch-guidance-test tests/latch_guidance_test.cpp)
target_include_directories(sa3-latch-guidance-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(sa3-latch-probe tools/sa3-latch-probe.cpp)
target_link_libraries(sa3-latch-probe PRIVATE sa3)

add_executable(sa3-latch-memory-test tests/latch_memory_test.cpp)
target_link_libraries(sa3-latch-memory-test PRIVATE sa3)

add_executable(sa3-npy-test tests/npy_test.cpp)
target_include_directories(sa3-npy-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(sa3-work-dir-test tests/work_dir_test.cpp)
target_include_directories(sa3-work-dir-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# These two check with assert(); Release defines NDEBUG, which would compile every check away.
foreach(t sa3-control-signal-test sa3-latch-guidance-test)
    target_compile_options(${t} PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
endforeach()

if(SA3_BUILD_SAT)
    add_executable(sa3-sat-sampling-test tests/sat_sampling_test.cpp)
    target_link_libraries(sa3-sat-sampling-test PRIVATE sa3_sat)
endif()

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sa3-audio-analysis-cli-test COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_analysis_cli_test.py" "$<TARGET_FILE:sa3-audio-analyze>")
        set_tests_properties(sa3-audio-analysis-cli-test PROPERTIES LABELS "non-gpu;audio")
    endif()
    add_test(NAME sa3-padding-mask-test COMMAND sa3-padding-mask-test)
    add_test(NAME sa3-train-config-test COMMAND sa3-train-config-test)
    add_test(NAME sa3-train-cli-control-test COMMAND sa3-train-cli-control-test)
    add_test(NAME sa3-train-dataset-test COMMAND sa3-train-dataset-test)
    add_test(NAME sa3-train-model-paths-test COMMAND sa3-train-model-paths-test)
    add_test(NAME sa3-train-audio-test COMMAND sa3-train-audio-test)
    add_test(NAME sa3-train-same-compile-test COMMAND sa3-train-same-compile-test)
    add_test(NAME sa3-train-conditioning-compile-test COMMAND sa3-train-conditioning-compile-test)
    add_test(NAME sa3-train-diffusion-test COMMAND sa3-train-diffusion-test)
    add_test(NAME sa3-train-lora-test COMMAND sa3-train-lora-test)
    add_test(NAME sa3-train-dit-compile-test COMMAND sa3-train-dit-compile-test)
    add_test(NAME sa3-train-optimizer-test COMMAND sa3-train-optimizer-test)
    add_test(NAME sa3-train-loop-compile-test COMMAND sa3-train-loop-compile-test)
    add_test(NAME sa3-train-checkpoint-test COMMAND sa3-train-checkpoint-test)
    add_test(NAME sa3-train-prompt-test COMMAND sa3-train-prompt-test)
    add_test(NAME sa3-train-inpaint-test COMMAND sa3-train-inpaint-test)
    add_test(NAME sa3-dit-lin-functional-test COMMAND sa3-dit-lin-functional-test)
    add_test(NAME sa3-lora-compose-test COMMAND sa3-lora-compose-test)
    add_test(NAME sa3-lora-merge-capacity-test COMMAND sa3-lora-merge-capacity-test)
    add_test(NAME sa3-lora-legacy-test COMMAND sa3-lora-legacy-test)
    add_test(NAME sa3-lora-convert-bounds-test COMMAND sa3-lora-convert-bounds-test)
    add_test(NAME sa3-model-paths-ae-test COMMAND sa3-model-paths-ae-test)
    add_test(NAME sa3-lora-quant-merge-test COMMAND sa3-lora-quant-merge-test)
    add_test(NAME sa3-lora-f16-adapter-test COMMAND sa3-lora-f16-adapter-test)
    add_test(NAME sa3-latents-cache-test COMMAND sa3-latents-cache-test)
    add_test(NAME sa3-continuation-splice-test COMMAND sa3-continuation-splice-test)
    add_test(NAME sa3-sampling-schedule-test COMMAND sa3-sampling-schedule-test)
    add_test(NAME sa3-lora-envelope-test COMMAND sa3-lora-envelope-test)
    add_test(NAME sa3-lora-filter-test COMMAND sa3-lora-filter-test)
    add_test(NAME sa3-torch-parity-test COMMAND sa3-torch-parity-test)
    add_test(NAME sa3-lora-resolve-test COMMAND sa3-lora-resolve-test)
    add_test(NAME sa3-backend-compute-status-test COMMAND sa3-backend-compute-status-test)
    add_test(NAME sa3-set-wide-row-test COMMAND sa3-set-wide-row-test)
    add_test(NAME sa3-control-signal-test COMMAND sa3-control-signal-test)
    add_test(NAME sa3-latch-guidance-test COMMAND sa3-latch-guidance-test)
    add_test(NAME sa3-latch-memory-test COMMAND sa3-latch-memory-test)
    add_test(NAME sa3-npy-test COMMAND sa3-npy-test)
    add_test(NAME sa3-work-dir-test COMMAND sa3-work-dir-test)
    if(SA3_BUILD_SAT)
        add_executable(sa3-sat-time-stretch-test tests/sat_time_stretch_test.cpp)
        target_link_libraries(sa3-sat-time-stretch-test PRIVATE sa3)
        target_include_directories(sa3-sat-time-stretch-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
        add_test(NAME sa3-sat-time-stretch-test COMMAND sa3-sat-time-stretch-test)
        add_test(NAME sa3-sat-sampling-test COMMAND sa3-sat-sampling-test)
        add_test(NAME sa3-sat-server-help-test COMMAND sat-server --help)
        add_test(NAME sa3-sat-cli-help-test COMMAND sat-generate --help)
        add_test(NAME sa3-sat-cli-model-option-test COMMAND sat-generate --model arc --randomize)
        add_test(NAME sa3-sat-cli-foundation-duration-test
                 COMMAND sat-generate --model foundation-1 --prompt test --seconds 4)
        add_test(NAME sa3-sat-cli-saos-duration-test
                 COMMAND sat-generate --model arc --prompt test --seconds 12)
        add_test(NAME sa3-sat-cli-loudness-validation-test
                 COMMAND sat-generate --model arc --prompt test --limiter-knee 0)
        add_test(NAME sa3-sat-cli-vpred-steps-test
                 COMMAND sat-generate --model sao1 --prompt test --steps 1)
        set_tests_properties(sa3-sat-cli-model-option-test
                             sa3-sat-cli-foundation-duration-test
                             sa3-sat-cli-saos-duration-test
                             sa3-sat-cli-loudness-validation-test
                             sa3-sat-cli-vpred-steps-test PROPERTIES WILL_FAIL TRUE)
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(NAME sa3-train-cli-control-smoke
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/train_cli_control_smoke.py"
                         "$<TARGET_FILE:sa3-train>")
        set_tests_properties(sa3-train-cli-control-smoke PROPERTIES LABELS "non-gpu;training")
        add_test(NAME sa3-server-runtime-contract-test
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_contract_test.py"
                         "$<TARGET_FILE:sa3-server>" "${PROJECT_VERSION}" "sa3")
        add_test(NAME sa3-server-request-test
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sa3_server_request_test.py"
                         "$<TARGET_FILE:sa3-server>")
        set_tests_properties(sa3-server-request-test PROPERTIES LABELS "non-gpu;server")
        add_test(NAME sa3-server-lora-import-test
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sa3_server_lora_import_test.py"
                         "$<TARGET_FILE:sa3-server>")
        set_tests_properties(sa3-server-lora-import-test PROPERTIES LABELS "non-gpu;server;lora")
        add_test(NAME sa3-model-artifacts-test
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/model_artifacts_test.py")
        add_test(NAME sa3-web-assets-current
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_embedded_web.py" --check)
        add_test(NAME sa3-train-web-assets-current
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_embedded_train_web.py" --check)
        if(SA3_BUILD_SAT)
            add_test(NAME sa3-sat-server-runtime-contract-test
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_contract_test.py"
                             "$<TARGET_FILE:sat-server>" "${PROJECT_VERSION}" "sat")
            add_test(NAME sa3-sat-server-api-test
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sat_server_smoke.py"
                             "$<TARGET_FILE:sat-server>")
            add_test(NAME sa3-sat-oobleck-converter-test
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sat_oobleck_converter_test.py")
            add_test(NAME sa3-sat-dit-converter-test
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sat_dit_converter_test.py")
            add_test(NAME sa3-sat-t5-converter-test
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sat_t5_converter_test.py")
        endif()
        set_tests_properties(sa3-model-artifacts-test PROPERTIES LABELS "non-gpu;tooling")
        set_tests_properties(sa3-server-runtime-contract-test PROPERTIES LABELS "non-gpu;server;packaging")
        set_tests_properties(sa3-web-assets-current sa3-train-web-assets-current
                             PROPERTIES LABELS "non-gpu;web;tooling")
        if(SA3_BUILD_SAT)
            set_tests_properties(sa3-sat-server-runtime-contract-test PROPERTIES LABELS "non-gpu;sat;server;packaging")
            set_tests_properties(sa3-sat-server-api-test PROPERTIES LABELS "non-gpu;sat;server")
            set_tests_properties(sa3-sat-oobleck-converter-test PROPERTIES LABELS "non-gpu;sat;tooling")
            set_tests_properties(sa3-sat-dit-converter-test PROPERTIES LABELS "non-gpu;sat;tooling")
            set_tests_properties(sa3-sat-t5-converter-test PROPERTIES LABELS "non-gpu;sat;tooling")
        endif()
    endif()
    set_tests_properties(
        sa3-train-config-test sa3-train-dataset-test sa3-train-model-paths-test
        sa3-train-audio-test sa3-train-same-compile-test sa3-train-conditioning-compile-test
        sa3-train-diffusion-test sa3-train-lora-test sa3-train-dit-compile-test
        sa3-train-optimizer-test sa3-train-loop-compile-test sa3-train-checkpoint-test
        sa3-train-prompt-test sa3-train-inpaint-test
        sa3-dit-lin-functional-test sa3-latents-cache-test sa3-continuation-splice-test
        PROPERTIES LABELS "non-gpu;training;lora")
    set_tests_properties(sa3-sampling-schedule-test PROPERTIES LABELS "non-gpu;sampling")
    set_tests_properties(sa3-torch-parity-test PROPERTIES LABELS "non-gpu;sampling")
    set_tests_properties(sa3-lora-resolve-test PROPERTIES LABELS "non-gpu;lora")
    set_tests_properties(sa3-lora-envelope-test PROPERTIES LABELS "non-gpu;lora;sampling")
    set_tests_properties(sa3-lora-filter-test PROPERTIES LABELS "non-gpu;lora")
    if(SA3_BUILD_SAT)
        set_tests_properties(sa3-sat-sampling-test sa3-sat-time-stretch-test
                             sa3-sat-server-help-test sa3-sat-cli-help-test
                             sa3-sat-cli-model-option-test
                             sa3-sat-cli-foundation-duration-test
                             sa3-sat-cli-saos-duration-test
                             sa3-sat-cli-loudness-validation-test
                             sa3-sat-cli-vpred-steps-test
                             PROPERTIES LABELS "non-gpu;sat")
    endif()
endif()

endif() # SA3_BUILD_TOOLS

# --- libsa3: C ABI library (embed sa3 in a host app; see src/libsa3_v1.h) ------------------
# Windows: sa3.dll + sa3.lib (import lib).  Unix/macOS: libsa3.so / libsa3.dylib.
# SA3_STATIC (forced on for iOS) builds libsa3.a instead, to link straight into an app binary.
if(SA3_STATIC)
    add_library(sa3_shared STATIC src/libsa3.cpp vendor/yyjson/yyjson.c)
else()
    add_library(sa3_shared SHARED src/libsa3.cpp vendor/yyjson/yyjson.c)
endif()
set_target_properties(sa3_shared PROPERTIES OUTPUT_NAME sa3)
target_link_libraries(sa3_shared PRIVATE sa3)
target_include_directories(sa3_shared PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
# SAT variants (Foundation-1, Foundation-1.2 Keybeds, SAO 1.0) through the same V1 table.
if(SA3_BUILD_SAT)
    target_link_libraries(sa3_shared PRIVATE sa3_sat)
    target_compile_definitions(sa3_shared PRIVATE SA3_LIBSA3_WITH_SAT)
endif()

if(SA3_BUILD_TOOLS)
# Pure-C smoke test / usage example; links the import lib (proves the C ABI + boundary).
add_executable(sa3-libtest tools/sa3-libtest.c)
target_include_directories(sa3-libtest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3-libtest PRIVATE sa3_shared)

# C ABI training smoke test / usage example for embedded hosts.
add_executable(sa3-libtrain tools/sa3-libtrain.c)
target_include_directories(sa3-libtrain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3-libtrain PRIVATE sa3_shared)

# C ABI cooperative-cancel smoke test for embedded hosts.
add_executable(sa3-libcancel tools/sa3-libcancel.c)
target_include_directories(sa3-libcancel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3-libcancel PRIVATE sa3_shared)

# Model-free contract test for the production V1 function table. Keeping this source as C (not
# C++) catches accidental C++ types or linkage in the public header.
# Needs a model set, so it is a tool rather than a CTest: capture it before and after a change
# that touches how requests reach the pipeline, and diff the two.
add_executable(sa3-lib-v1-baseline tools/sa3-lib-v1-baseline.c)
target_include_directories(sa3-lib-v1-baseline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3-lib-v1-baseline PRIVATE sa3_shared)

if(SA3_BUILD_SAT)
    # Model-gated: SAT variant (Foundation-1.2 Keybeds) render + cancel through the C ABI.
    add_executable(sa3-lib-sat-smoke tools/sa3-lib-sat-smoke.c)
    target_include_directories(sa3-lib-sat-smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(sa3-lib-sat-smoke PRIVATE sa3_shared)
    if(UNIX AND NOT APPLE)
        target_link_libraries(sa3-lib-sat-smoke PRIVATE m)
    endif()
endif()

add_executable(sa3-lib-v1-contract tests/libsa3_v1_contract.c)
target_include_directories(sa3-lib-v1-contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sa3-lib-v1-contract PRIVATE sa3_shared)
if(BUILD_TESTING)
    add_test(NAME sa3-lib-v1-contract COMMAND sa3-lib-v1-contract)
    set_tests_properties(sa3-lib-v1-contract PROPERTIES LABELS "non-gpu;abi")
endif()
endif() # SA3_BUILD_TOOLS

# Every sa3 executable runs with UTF-8 as its Windows process code page, so the narrow argv,
# std::filesystem::path(std::string), fopen and _popen agree with the code that already converts
# paths as UTF-8. libsa3 itself cannot set this; a host that loads it chooses its own code page.
if(MSVC)
    get_property(sa3_directory_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(sa3_target IN LISTS sa3_directory_targets)
        get_target_property(sa3_target_type ${sa3_target} TYPE)
        if(sa3_target_type STREQUAL "EXECUTABLE")
            target_sources(${sa3_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8-code-page.manifest)
        endif()
    endforeach()
endif()
