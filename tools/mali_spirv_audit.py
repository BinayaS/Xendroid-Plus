#!/usr/bin/env python3
"""Fast local Pixel 8a Mali-G715 (r54p3) SPIR-V auditor.

Validates SPIR-V binaries against:
1. Khronos spirv-val (--target-env vulkan1.3)
2. Capability completeness (e.g. BuiltIn ClipDistance without OpCapability ClipDistance)
3. Real Pixel 8a Mali-G715 r54p3 unsupported features:
   - shaderClipDistance = false (BuiltIn ClipDistance / OpCapability ClipDistance)
   - shaderCullDistance = false (BuiltIn CullDistance / OpCapability CullDistance)
   - vertexPipelineStoresAndAtomics = false (OpStore / OpAtomic* on StorageBuffer/Image in VS/TCS/TES/GS)
   - fragmentShaderPixelInterlock / SampleInterlock = false
   - shaderFloat64 = false
   - Mali OpSwitch hang risk (>= 64 cases inside a loop)
"""

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

# SPIR-V opcodes
OP_CAPABILITY = 17
OP_ENTRY_POINT = 15
OP_TYPE_POINTER = 32
OP_VARIABLE = 59
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_IN_BOUNDS_ACCESS_CHAIN = 66
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_LOOP_MERGE = 246
OP_SWITCH = 251

# Atomic opcodes (227..243)
ATOMIC_OPS = set(range(227, 244))

# SPIR-V ExecutionModel
EXEC_VERTEX = 0
EXEC_TESS_CTRL = 1
EXEC_TESS_EVAL = 2
EXEC_GEOMETRY = 3
EXEC_FRAGMENT = 4
EXEC_GLCOMPUTE = 5
VERTEX_PIPELINE_MODELS = {EXEC_VERTEX, EXEC_TESS_CTRL, EXEC_TESS_EVAL, EXEC_GEOMETRY}

# SPIR-V StorageClass
SC_UNIFORM = 2
SC_STORAGE_BUFFER = 12
SC_IMAGE = 11

# SPIR-V Decorations
DEC_BUFFER_BLOCK = 3
DEC_BUILTIN = 11

# SPIR-V BuiltIns
BUILTIN_CLIP_DISTANCE = 3
BUILTIN_CULL_DISTANCE = 4
BUILTIN_SAMPLE_ID = 18
BUILTIN_SAMPLE_POS = 19

# SPIR-V Capabilities
CAP_FLOAT64 = 10
CAP_CLIP_DISTANCE = 32
CAP_CULL_DISTANCE = 33
CAP_SAMPLE_RATE_SHADING = 35
CAP_SPARSE_RESIDENCY = 48
CAP_MIN_LOD = 49
CAP_FSI_SAMPLE = 5372
CAP_FSI_PIXEL = 5373
CAP_FSI_SHADING_RATE = 5378

FORBIDDEN_MALI_G715_CAPS = {
    CAP_FLOAT64: "Float64 (shaderFloat64=false on Mali-G715)",
    CAP_CLIP_DISTANCE: "ClipDistance (shaderClipDistance=false on Mali-G715)",
    CAP_CULL_DISTANCE: "CullDistance (shaderCullDistance=false on Mali-G715)",
    CAP_SPARSE_RESIDENCY: "ImageSparseResidency (shaderResourceResidency=false on Mali-G715)",
    CAP_MIN_LOD: "MinLod (shaderResourceMinLod=false on Mali-G715)",
    CAP_FSI_PIXEL: "FragmentShaderPixelInterlockEXT (unsupported on Mali-G715)",
    CAP_FSI_SAMPLE: "FragmentShaderSampleInterlockEXT (unsupported on Mali-G715)",
    CAP_FSI_SHADING_RATE: "FragmentShaderShadingRateInterlockEXT (unsupported on Mali-G715)",
}


def audit_spirv_file(path: Path, spirv_val: str | None) -> list[str]:
    errors: list[str] = []
    raw = path.read_bytes()
    if len(raw) < 20 or len(raw) % 4 != 0:
        return ["Invalid SPIR-V size (must be >= 20 bytes and multiple of 4)"]

    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    if words[0] != 0x07230203:
        return [f"Bad SPIR-V magic: 0x{words[0]:08X}"]

    caps: set[int] = set()
    exec_models: set[int] = set()
    builtins_used: set[int] = set()
    buffer_block_types: set[int] = set()
    ptr_storage_class: dict[int, int] = {}
    ptr_pointee_type: dict[int, int] = {}
    id_storage_class: dict[int, int] = {}
    id_is_ssbo_ptr: set[int] = set()
    loops = 0
    max_switch_cases = 0

    # Pass 1: parse capabilities, entry points, decorations, types, variables
    i = 5
    insts: list[tuple[int, tuple[int, ...]]] = []
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0 or i + wc > len(words):
            return [f"Corrupt SPIR-V instruction at word {i}"]
        ops = words[i + 1 : i + wc]
        insts.append((op, ops))
        if op == OP_CAPABILITY and len(ops) >= 1:
            caps.add(ops[0])
        elif op == OP_ENTRY_POINT and len(ops) >= 1:
            exec_models.add(ops[0])
        elif op == OP_DECORATE and len(ops) >= 2:
            if ops[1] == DEC_BUFFER_BLOCK:
                buffer_block_types.add(ops[0])
            elif ops[1] == DEC_BUILTIN and len(ops) >= 3:
                builtins_used.add(ops[2])
        elif op == OP_MEMBER_DECORATE and len(ops) >= 4:
            if ops[2] == DEC_BUILTIN:
                builtins_used.add(ops[3])
        elif op == OP_TYPE_POINTER and len(ops) >= 3:
            ptr_storage_class[ops[0]] = ops[1]
            ptr_pointee_type[ops[0]] = ops[2]
        elif op == OP_LOOP_MERGE:
            loops += 1
        elif op == OP_SWITCH:
            max_switch_cases = max(max_switch_cases, max(0, (wc - 3) // 2))
        i += wc

    # Check capabilities against Mali-G715 r54p3
    for cap in sorted(caps):
        if cap in FORBIDDEN_MALI_G715_CAPS:
            errors.append(f"Unsupported Mali-G715 OpCapability {FORBIDDEN_MALI_G715_CAPS[cap]}")

    # Check BuiltIns (catches missing OpCapability AND unsupported Mali BuiltIns!)
    if BUILTIN_CLIP_DISTANCE in builtins_used:
        if CAP_CLIP_DISTANCE not in caps:
            errors.append("BuiltIn ClipDistance used WITHOUT OpCapability ClipDistance (causes Mali spir2lir SIGSEGV!)")
        errors.append("BuiltIn ClipDistance emitted (shaderClipDistance=false on Mali-G715 -> crashes spir2lir::on_AccessChain!)")
    if BUILTIN_CULL_DISTANCE in builtins_used:
        if CAP_CULL_DISTANCE not in caps:
            errors.append("BuiltIn CullDistance used WITHOUT OpCapability CullDistance")
        errors.append("BuiltIn CullDistance emitted (shaderCullDistance=false on Mali-G715!)")
    if (BUILTIN_SAMPLE_ID in builtins_used or BUILTIN_SAMPLE_POS in builtins_used) and CAP_SAMPLE_RATE_SHADING not in caps:
        errors.append("SampleId/SamplePosition BuiltIn used without OpCapability SampleRateShading")

    # Pass 2: check vertexPipelineStoresAndAtomics = false on Mali-G715
    is_vertex_pipe = bool(exec_models & VERTEX_PIPELINE_MODELS)
    if is_vertex_pipe:
        for op, ops in insts:
            if op == OP_VARIABLE and len(ops) >= 3:
                res_type, res_id, sc = ops[0], ops[1], ops[2]
                id_storage_class[res_id] = sc
                pointee = ptr_pointee_type.get(res_type, -1)
                if sc == SC_STORAGE_BUFFER or (sc == SC_UNIFORM and pointee in buffer_block_types) or sc == SC_IMAGE:
                    id_is_ssbo_ptr.add(res_id)
            elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(ops) >= 3:
                res_type, res_id, base_id = ops[0], ops[1], ops[2]
                sc = ptr_storage_class.get(res_type, -1)
                if base_id in id_is_ssbo_ptr or sc == SC_STORAGE_BUFFER:
                    id_is_ssbo_ptr.add(res_id)
            elif op == OP_STORE and len(ops) >= 2:
                if ops[0] in id_is_ssbo_ptr:
                    errors.append(
                        f"OpStore to SSBO/BufferBlock ptr %{ops[0]} in vertex pipeline stage "
                        "(vertexPipelineStoresAndAtomics=false on Mali-G715)"
                    )
                    break
            elif op in ATOMIC_OPS and len(ops) >= 3:
                if ops[2] in id_is_ssbo_ptr:
                    errors.append(
                        f"Atomic op {op} on SSBO/BufferBlock ptr %{ops[2]} in vertex pipeline stage "
                        "(vertexPipelineStoresAndAtomics=false on Mali-G715)"
                    )
                    break

    if max_switch_cases >= 64 and loops >= 1:
        errors.append(f"Mali OpSwitch hang risk: {max_switch_cases} cases inside loop")

    # Run Khronos spirv-val
    if spirv_val:
        res = subprocess.run(
            [spirv_val, "--target-env", "vulkan1.3", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            errors.append(f"spirv-val failed: {(res.stderr or res.stdout).strip()}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="SPIR-V files or directories")
    parser.add_argument("--spirv-val", default=r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe")
    args = parser.parse_args()

    spirv_val = args.spirv_val if Path(args.spirv_val).is_file() else shutil.which("spirv-val")
    files: list[Path] = []
    for p in args.paths:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for ext in ("*.spv", "*.vulkan.bin.vert", "*.vulkan.bin.frag", "*.vulkan.bin.comp", "*.spirv.bin.*"):
                files.extend(sorted(p.rglob(ext)))

    if not files:
        print("No SPIR-V files found.", file=sys.stderr)
        return 2

    total_failed = 0
    for f in files:
        errs = audit_spirv_file(f, spirv_val)
        if errs:
            total_failed += 1
            print(f"[FAIL] {f.name}")
            for e in errs:
                print(f"       - {e}")
        else:
            print(f"[PASS] {f.name}")

    print(f"\nMali-G715 SPIR-V audit: {len(files) - total_failed}/{len(files)} passed, {total_failed} failed.")
    return 1 if total_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
