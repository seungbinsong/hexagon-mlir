# Codebase Structure Guide

This document provides an orientation to the Hexagon-MLIR codebase for newcomers. It covers the project layout, compilation pipeline, key abstractions, and pointers for further learning.

## What Is Hexagon-MLIR?

Hexagon-MLIR is a compiler toolchain that takes AI kernels written in [Triton](https://github.com/triton-lang/triton) or models from [PyTorch](https://pytorch.org/) and compiles them to run on Qualcomm Hexagon Neural Processing Units (NPUs). It sits between high-level ML frameworks and the Hexagon hardware, using [MLIR](https://mlir.llvm.org/) as its intermediate representation infrastructure.

The core compilation flow is:

```
Triton kernel / PyTorch model
        |
        v
    Triton IR
        |  (triton-shared)
        v
    Linalg IR
        |  (hexagon-mlir passes)
        v
    LLVM IR
        |  (LLVM backend)
        v
  Hexagon object code  -->  linked .so  -->  executed on device
```

## Repository Layout

```
hexagon-mlir/
  qcom_hexagon_backend/    <-- the main compiler and runtime
  test/                    <-- end-to-end Python tests
  triton/                  <-- git submodule: Triton compiler
  triton_shared/           <-- git submodule: Triton-Shared (Triton IR -> Linalg)
  third_party_software/    <-- patches applied to submodules
  scripts/                 <-- build and environment setup scripts
  ci/                      <-- CI configuration and dependency lists
  docs/                    <-- documentation and tutorials
```

The vast majority of the project lives under `qcom_hexagon_backend/`. The rest of the top level is build infrastructure, submodules, and tests.

## Inside `qcom_hexagon_backend/`

This directory contains the compiler core, custom MLIR dialects, optimization passes, the device runtime, and Python bindings.

### `backend/` -- Python frontend

The Python layer that integrates with Triton's plugin system and orchestrates compilation.

| File | Role |
|------|------|
| `compiler.py` | Drives the full compilation pipeline: Triton IR to Triton-Shared to Linalg to LLVM IR to object code |
| `driver.py` | Implements Triton's `DriverBase`, registers the Hexagon backend |
| `hexagon_executor.py` | Manages loading and running compiled kernels on a device or emulator |
| `hexagon_options.py` | Defines ~80 compilation flags (vectorization, tiling, threading, etc.) |
| `triton_hexagon_launcher.py` | Launches compiled Triton kernels on Hexagon hardware |
| `torch_mlir_hexagon_launcher.py` | Launches compiled PyTorch models |
| `hexagon_profiler.py` | Lightweight profiling support |

**Start here** to understand how a Triton kernel goes from Python source to running on hardware. `compiler.py` is the single best file to read first.

### `include/hexagon/` and `lib/` -- C++ compiler core

The C++ implementation of MLIR dialects, conversion passes, and optimization transforms. The `include/` directory has headers and TableGen definitions (`.td` files); `lib/` has the implementations.

Both directories share the same subdirectory structure:

- **`Dialect/`** -- Five custom MLIR dialects (see below)
- **`Conversion/`** -- Passes that lower one dialect to another
- **`Transforms/`** -- Optimization passes that rewrite IR within a dialect level
- **`Target/`** -- Final translation from MLIR to LLVM IR and Hexagon machine code
- **`Common/`** -- Shared utilities

### `lib/Conversion/` -- Lowering passes

The most important conversion is **`LinalgToLLVM/`**, which orchestrates the entire lowering from Linalg IR (the starting point after Triton-Shared) all the way to LLVM dialect. This is the heart of the compiler. Key files inside:

| File | What it does |
|------|-------------|
| `LinalgToLLVMPass.cpp` | Top-level pass that sequences the entire lowering pipeline |
| `TilingPass.cpp` | Tiles operations to fit into TCM and vector registers |
| `VectorizationPass.cpp` | Maps operations onto HVX vector instructions |
| `VTCMTiling.cpp` | Manages data movement between DDR and TCM (fast on-chip memory) |
| `FusionPass.cpp` | Fuses compatible operations to reduce memory traffic |
| `SplitReductionUtils.cpp` | Splits reductions for parallelism |
| `HexmemCpyToDMA.cpp` | Converts memory copies to hardware DMA transfers |

Other conversion subdirectories handle specific dialect lowerings:
- `AffineToLLVM/` -- Affine loop constructs to LLVM
- `DMAToLLVM/` -- DMA operations to LLVM
- `HexKLToLLVM/` -- Hexagon Kernel Library calls to LLVM
- `HexagonMemToLLVM/` -- Custom memory operations to LLVM

### `lib/Transforms/` -- Optimization passes

Around 30 optimization passes, including:
- `ConvTilingPass.cpp` -- Convolution-specific tiling
- `AddFastMathPass.cpp` -- Enables fast-math flags
- `ReplaceWithLibraryCallsPass.cpp` -- Substitutes compute-heavy operations with optimized library calls
- `DoubleBufferGenericS*.cpp` -- Double-buffering for overlapping compute and data transfer
- `LowerTPtr.cpp`, `LowerTTX.cpp`, `LowerTmTensor.cpp` -- Lower custom dialect ops to lower-level representations
- `ConvertToHexagonmem.cpp` -- Convert standard memory operations to Hexagon-specific memory operations

### Custom MLIR Dialects

The project defines five custom dialects in `lib/Dialect/` (with TableGen definitions in `include/hexagon/Dialect/`):

| Dialect | Purpose |
|---------|---------|
| **HexagonMem** | Memory operations (alloc, copy, dealloc) with support for separate DDR and VTCM address spaces |
| **HexagonTPtr** | Tiled pointer abstractions for multi-dimensional memory access patterns |
| **TmTensor** | Tensor manipulation operations (transpose, reshape, etc.) |
| **TTX** | Experimental dialect for advanced tensor operations |
| **HexKL** | Operations that map to Qualcomm's Hexagon Kernel Library (optimized matrix multiply, etc.) |

Each dialect follows standard MLIR structure: a `.td` TableGen definition file, operation implementations, type/attribute definitions, and conversion patterns to lower-level dialects.

### `bin/runtime/` -- Device runtime

C++ code that runs on the Hexagon hardware alongside your compiled kernels:

| Component | Role |
|-----------|------|
| `src/HexagonAPI.cpp` | Main API for loading and executing compiled kernels |
| `src/HexagonBuffer.cpp` | Buffer allocation and lifetime management |
| `src/VTCMPool.cpp` | Pool allocator for VTCM (fast on-chip memory) |
| `src/HexKLAPI.cpp` | Interface to the Hexagon Kernel Library |
| `src/IntrinsicsHVX.c` | HVX vector intrinsic wrappers |
| `multithreading/` | Thread pool and async execution runtime |
| `profiler/` | Lightweight profiling (LWP) instrumentation |
| `UserDMA/` | DMA transfer implementation |

### `python/` -- Python bindings

C++ code that exposes the compiler's MLIR passes to Python via pybind11. This is how `compiler.py` calls into the C++ lowering pipeline.

### `test/` (inside `qcom_hexagon_backend/`)

MLIR [LIT](https://llvm.org/docs/CommandGuide/lit.html) tests. Each `.mlir` file contains an IR snippet and `RUN`/`CHECK` lines that verify a pass produces expected output. Organized by:
- `Conversion/` -- Tests for each conversion pass
- `Dialect/` -- Roundtrip and validation tests for each dialect
- `Transforms/` -- Tests for optimization passes
- `Target/` -- Code generation tests

## Top-Level `test/`

End-to-end Python tests that compile and run real kernels:

- `test/python/triton/` -- ~20 Triton kernel tests: vector add, softmax, matmul, flash attention, GELU, LayerNorm, RoPE, etc.
- `test/python/torch-mlir/` -- PyTorch model tests: softmax, GPT-2

Run them with pytest: `pytest -sv test/python/triton/test_vec_add.py`

## Key Concepts for Newcomers

### The Compilation Pipeline

The pipeline in `compiler.py` has clear stages:

1. **`ttir_to_ttsharedir()`** -- Triton IR to Linalg IR (via the `triton-shared-opt` tool from the triton_shared submodule)
2. **`ttsharedir_to_llir()`** -- Linalg IR to LLVM IR (this is where most Hexagon-MLIR passes run, orchestrated by `LinalgToLLVMPass`)
3. **Code generation** -- LLVM IR to Hexagon object code (via LLVM's Hexagon backend)
4. **Linking** -- Object code linked with the runtime into a shared library (`.so`)
5. **Execution** -- The `.so` is loaded onto the device via `HexagonAPI`

### Hexagon Hardware Concepts

Terms you will encounter frequently:

- **HVX** (Hexagon Vector eXtensions) -- 128-byte vector processing units. The vectorization pass targets these.
- **VTCM** (Vector Tightly Coupled Memory) -- Fast on-chip scratchpad memory. Much faster than DDR but limited in size (~4-8 MB). The tiling passes break work into chunks that fit in VTCM.
- **DMA** (Direct Memory Access) -- Hardware engines that copy data between DDR and VTCM asynchronously while the processor does compute.
- **HexKL** (Hexagon Kernel Library) -- Qualcomm's library of hand-optimized kernels for operations like matrix multiply.
- **HTP** (Hexagon Tensor Processor) -- The NPU subsystem that includes the Hexagon DSP, HVX, HMX, and memory hierarchy.

### Configuration

`hexagon_options.py` is the central place for all compilation flags. Important categories:
- **Vectorization**: `enableVectorization`, `vector_length`
- **Threading**: `enableMultiThreading`, `enableSCFThreading`, `num_threads`
- **Memory**: `enableVTCMTiling`, `enableConvertToHexagonmem`, `enableHexagonmemCopyToDMA`
- **Optimization**: `fusion`, `enableDoubleBuffering`, `enableSplitReduction`
- **Library**: `enableHexKL`
- **Debug**: `enableLWP`, `debug`

### External Dependencies

The project depends on several external components:
- **LLVM/MLIR** -- Specific revision pinned by Triton (see `triton/cmake/llvm-hash.txt`)
- **Triton** -- Git submodule in `triton/`
- **Triton-Shared** -- Git submodule in `triton_shared/` (Microsoft's Triton-to-Linalg converter)
- **Hexagon SDK 6.4.0.2** -- Qualcomm's SDK for Hexagon development
- **Hexagon Tools 19.0.02** -- Assembler, linker, simulator
- **Hexagon Kernel Library (HexKL) 1.0.0** -- Optimized compute kernels

## Debugging Tips

- **Dump all IR stages**: `MLIR_ENABLE_DUMP=1 LLVM_IR_ENABLE_DUMP=1 pytest -sv <test>`
- **Dump assembly**: Set `HEXAGON_ASM_DUMP=1`
- **Use the standalone tool**: `linalg-hexagon-opt test.mlir -linalg-to-llvm --mlir-print-ir-after-all` lets you run passes on an IR file and see every intermediate step
- **Force recompilation**: `TRITON_ALWAYS_COMPILE=1` bypasses the cache

See the [Developer Guide](developer-guide.md) for more detail.

## Suggested Reading Order

1. **Start with the docs**: [User Guide](user-guide.md) for setup, [tutorials](tutorials/README.md) for end-to-end examples
2. **Read `compiler.py`**: Follow the compilation pipeline from Triton IR to executable
3. **Read `LinalgToLLVMPass.cpp`**: Understand the core lowering pass sequence
4. **Pick a dialect**: Read the `.td` file and one conversion pass (e.g., `HexagonMem` and `HexagonMemToLLVM`)
5. **Read a test**: Pick a simple kernel like `test_vec_add.py` and trace it through the system
6. **Explore transforms**: Read individual optimization passes as needed for your work area
7. **Study the runtime**: `HexagonAPI.cpp` and `HexagonBuffer.cpp` for device-side execution
