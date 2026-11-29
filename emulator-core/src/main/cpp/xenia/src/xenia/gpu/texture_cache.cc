/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/texture_cache.h"

#include <algorithm>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/platform.h"
#include "xenia/base/profiling.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/gpu_spirv_wave7_helpers.h"
#include "xenia/gpu/shared_memory.h"
#include "xenia/gpu/texture_info.h"

#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
#include <unistd.h>
#endif

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

DEFINE_int32(
    draw_resolution_scale_x, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "Values from 1 to 7 may be supported, depending on device capabilities. "
    "Requires sparse binding (Vulkan) or tiled resources (D3D12) for scales "
    "above 1x1. The emulator will automatically clamp to the maximum supported "
    "scale if the requested value exceeds device limits.\n"
    "Various effects and parts of game rendering pipelines may work "
    "incorrectly as pixels become ambiguous from the game's perspective and "
    "because half-pixel offset (which normally doesn't affect coverage when "
    "MSAA isn't used) becomes full-pixel.",
    "GPU");
DEFINE_int32(
    draw_resolution_scale_y, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "See draw_resolution_scale_x for more information.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_soft, 384,
    "Maximum host texture memory usage (in megabytes) above which old textures "
    "will be destroyed.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_soft_lifetime, 30,
    "Seconds a texture should be unused to be considered old enough to be "
    "deleted if texture memory usage exceeds texture_cache_memory_limit_soft.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_hard, 768,
    "Maximum host texture memory usage (in megabytes) above which textures "
    "will be destroyed as soon as possible.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_render_to_texture, 24,
    "Part of the host texture memory budget (in megabytes) that will be scaled "
    "by the current drawing resolution scale.\n"
    "If texture_cache_memory_limit_soft, for instance, is 384, and this is 24, "
    "it will be assumed that the game will be using roughly 24 MB of "
    "render-to-texture (resolve) targets and 384 - 24 = 360 MB of regular "
    "textures - so with 2x2 resolution scaling, the soft limit will be 360 + "
    "96 MB, and with 3x3, it will be 360 + 216 MB.",
    "GPU");
DEFINE_bool(
    texture_integer_num_format, false,
    "Honour the texture fetch constant's integer num_format bit by scaling "
    "sampled components back to guest integer units (x255 for 8-bit, x65535 "
    "for 16-bit). Costs a per-component rescale inside every texture fetch that "
    "requests it, which is measurable where fragment shading is the "
    "bottleneck. Off samples everything as normalized, which is what the "
    "emulator did before upstream implemented this. Crysis 3 samples its "
    "light and scene copies with the bit set after resolving them to "
    "unsigned integer destinations - it needs "
    "resolve_copy_dest_number_packing too, and turns entirely white with "
    "this alone (2026-10-06). The shaders have the rescale only if this was "
    "on when they were translated; "
    "debug.xendroid.texture_integer_num_format switches the host side at run "
    "time on Android.",
    "GPU");

DEFINE_bool(
    texture_partial_reload, false,
    "Watch the memory of each layer of each level of textures with several "
    "layers or levels (and no packed mip tail) on its own, and reload only "
    "the ones written since the last load. Need for Speed: Most Wanted "
    "samples its reflection cube map between the 36 resolves that build its "
    "faces and mips every frame, each of which had the whole cube reloaded. "
    "Results are identical (on for that title; other titles untested). "
    "Decided when a texture is created; whether the "
    "loads skip the up-to-date subresources is read per load "
    "(debug.xendroid.partial_reload on Android).",
    "GPU");

DEFINE_bool(
    texture_lookup_memo, true,
    "Remember the texture each texture key found last and the image view each "
    "texture returned last, in front of their hash tables: the draws of a "
    "frame keep naming textures found shortly before and sample them the "
    "same way. Results are identical. Read per lookup "
    "(debug.xendroid.lookup_memo on Android).",
    "GPU");

DEFINE_bool(tiled_shared_memory, true,
            "Enable tiled/sparse resources for efficient large address space "
            "support. Disable for graphics debugger compatibility.",
            "GPU");

DEFINE_int32(
    vulkan_resolve_link_mips, 5,
    "Maximum mip level linked directly from EDRAM 1x color resolves into "
    "resident mipmapped textures (0 disables mip-chain resolve linking).",
    "Vulkan");

DEFINE_bool(
    gpu_skip_unchanged_texture_reloads, false,
    "Hash guest physical memory with XXH3 before reloading a CPU-invalidated "
    "texture and skip host texture untiling/upload when bytes are unchanged "
    "(re-arming write-watches before hashing). Disabled for scaled resolves, "
    "subresource-watched textures, and GPU-invalidated ranges. Read per frame "
    "(debug.xendroid.skip_unchanged_tex_reloads on Android).",
    "GPU");

DEFINE_uint32(
    gpu_skip_unchanged_texture_max_bytes, 2097152,
    "Maximum guest byte size eligible for XXH3 unchanged-texture reload skip "
    "(default 2 MiB).",
    "GPU");

namespace {
uint32_t QueryHostRamMegabytes() {
#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    return uint32_t((uint64_t(pages) * uint64_t(page_size)) >> 20);
  }
#endif
  return 0;
}
}  // namespace

namespace xe {
namespace gpu {

const TextureCache::LoadShaderInfo
    TextureCache::load_shader_info_[kLoadShaderCount] = {
        {1, 4},   // k8bpb
        {2, 4},   // k16bpb
        {4, 3},   // k32bpb
        {8, 2},   // k64bpb
        {16, 1},  // k128bpb
        {2, 4},   // kR5G5B5A1ToB5G5R5A1
        {2, 4},   // kR5G6B5ToB5G6R5
        {2, 4},   // kR5G5B6ToB5G6R5WithRBGASwizzle
        {2, 4},   // kRGBA4ToBGRA4
        {2, 4},   // kRGBA4ToARGB4
        {4, 3},   // kGBGR8ToGRGB8
        {8, 3},   // kGBGR8ToRGB8
        {4, 3},   // kBGRG8ToRGBG8
        {8, 3},   // kBGRG8ToRGB8
        {8, 3},   // kR10G11B11ToRGBA16
        {8, 3},   // kR10G11B11ToRGBA16SNorm
        {8, 3},   // kR11G11B10ToRGBA16
        {8, 3},   // kR11G11B10ToRGBA16SNorm
        {2, 4},   // kR16UNormToFloat
        {2, 4},   // kR16SNormToFloat
        {4, 3},   // kRG16UNormToFloat
        {4, 3},   // kRG16SNormToFloat
        {8, 2},   // kRGBA16UNormToFloat
        {8, 2},   // kRGBA16SNormToFloat
        {4, 2},   // kDXT1ToRGBA8
        {4, 1},   // kDXT3ToRGBA8
        {4, 1},   // kDXT5ToRGBA8
        {2, 1},   // kDXNToRG8
        {1, 2},   // kDXT3A
        {2, 2},   // kDXT3AAs1111ToBGRA4
        {2, 2},   // kDXT3AAs1111ToARGB4
        {1, 2},   // kDXT5AToR8
        {2, 2},   // kCTX1
        {4, 3},   // kDepthUnorm
        {4, 3},   // kDepthFloat
        {4, 3},   // kR16XenosHalfToFloat32
        {8, 3},   // kRG16XenosHalfToFloat32
        {16, 2},  // kRGBA16XenosHalfToFloat32
        {16, 2},  // kDXT1ToASTC4x4
        {16, 2},  // kDXT3ToASTC4x4
        {16, 2},  // kDXT5ToASTC4x4
        {16, 2},  // kDXNToEACRG11
        {16, 2},  // kCTX1ToEACRG11
};

TextureCache::TextureCache(const RegisterFile& register_file,
                           SharedMemory& shared_memory,
                           TraceWriter* trace_writer,
                           uint32_t draw_resolution_scale_x,
                           uint32_t draw_resolution_scale_y)
    : register_file_(register_file),
      shared_memory_(shared_memory),
      trace_writer_(trace_writer),
      draw_resolution_scale_x_(draw_resolution_scale_x),
      draw_resolution_scale_y_(draw_resolution_scale_y),
      draw_resolution_scale_x_divisor_(draw_resolution_scale_x),
      draw_resolution_scale_y_divisor_(draw_resolution_scale_y) {
  assert_true(draw_resolution_scale_x >= 1);
  assert_true(draw_resolution_scale_x <= kMaxDrawResolutionScaleAlongAxis);
  assert_true(draw_resolution_scale_y >= 1);
  assert_true(draw_resolution_scale_y <= kMaxDrawResolutionScaleAlongAxis);

  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    constexpr uint32_t kScaledResolvePageDwordCount =
        SharedMemory::kBufferSize / 4096 / 32;
    scaled_resolve_pages_ =
        std::unique_ptr<uint32_t[]>(new uint32_t[kScaledResolvePageDwordCount]);
    std::memset(scaled_resolve_pages_.get(), 0,
                kScaledResolvePageDwordCount * sizeof(uint32_t));
    std::memset(scaled_resolve_pages_l2_, 0, sizeof(scaled_resolve_pages_l2_));
    scaled_resolve_global_watch_handle_ = shared_memory.RegisterGlobalWatch(
        ScaledResolveGlobalWatchCallbackThunk, this);
  }
}

TextureCache::~TextureCache() {
  DestroyAllTextures(true);

  if (scaled_resolve_global_watch_handle_) {
    shared_memory().UnregisterGlobalWatch(scaled_resolve_global_watch_handle_);
  }
}

bool TextureCache::GetConfigDrawResolutionScale(uint32_t& x_out,
                                                uint32_t& y_out) {
  uint32_t config_x =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_x));
  uint32_t config_y =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_y));

  uint32_t clamped_x = std::min(kMaxDrawResolutionScaleAlongAxis, config_x);
  uint32_t clamped_y = std::min(kMaxDrawResolutionScaleAlongAxis, config_y);
  x_out = clamped_x;
  y_out = clamped_y;
  return clamped_x == config_x && clamped_y == config_y;
}

bool TextureCache::ClampDrawResolutionScaleToMaxSupported(
    uint32_t& scale_x, uint32_t& scale_y, bool sparse_bind_supported,
    uint32_t virtual_address_bits_per_resource) {
  // Without sparse/tiled resource support, resolution scaling is not possible
  // because the scaled address space exceeds what simple buffers can handle.
  if (!sparse_bind_supported) {
    bool was_clamped = scale_x > 1 || scale_y > 1;
    scale_x = 1;
    scale_y = 1;
    return !was_clamped;
  }

  // With sparse binding, limit based on virtual address space if specified.
  bool was_clamped = false;
  if (virtual_address_bits_per_resource > 0) {
    while (scale_x > 1 || scale_y > 1) {
      uint64_t highest_scaled_address =
          uint64_t(SharedMemory::kBufferSize) * (scale_x * scale_y) - 1;
      if (uint32_t(64) - xe::lzcnt(highest_scaled_address) <=
          virtual_address_bits_per_resource) {
        break;
      }
      // When reducing from a square size, prefer decreasing the horizontal
      // resolution as vertical resolution difference is visible more clearly in
      // perspective.
      was_clamped = true;
      if (scale_x >= scale_y) {
        --scale_x;
      } else {
        --scale_y;
      }
    }
  }

  return !was_clamped;
}

void TextureCache::ClearCache() { DestroyAllTextures(); }

void TextureCache::CompletedSubmissionUpdated(
    uint64_t completed_submission_index) {
  while (!submission_gpu_write_seqs_.empty() &&
         submission_gpu_write_seqs_.front().first <=
             completed_submission_index) {
    submission_gpu_write_seqs_.pop_front();
  }
  // If memory usage is too high, destroy unused textures.
  uint64_t current_time = xe::Clock::QueryHostUptimeMillis();
  // texture_cache_memory_limit_render_to_texture is assumed to be included in
  // texture_cache_memory_limit_soft and texture_cache_memory_limit_hard, at 1x,
  // so subtracting 1 from the scale.
  uint32_t limit_scaled_resolve_add_mb =
      cvars::texture_cache_memory_limit_render_to_texture *
      (draw_resolution_scale_x() * draw_resolution_scale_y() - 1);
  uint32_t limit_soft_mb =
      cvars::texture_cache_memory_limit_soft + limit_scaled_resolve_add_mb;
  uint32_t limit_hard_mb =
      cvars::texture_cache_memory_limit_hard + limit_scaled_resolve_add_mb;
  if (decompressed_bcn_fallback_active_) {
    static const uint32_t kHostRamMb = QueryHostRamMegabytes();
    if (kHostRamMb > 0) {
      if (cvars::texture_cache_memory_limit_soft <= 384) {
        const uint32_t dynamic_soft_mb =
            std::clamp(uint32_t(uint64_t(kHostRamMb) * 18 / 100),
                       UINT32_C(768), UINT32_C(2048));
        limit_soft_mb =
            std::max(limit_soft_mb, dynamic_soft_mb + limit_scaled_resolve_add_mb);
      }
      if (cvars::texture_cache_memory_limit_hard <= 768) {
        const uint32_t dynamic_hard_mb =
            std::clamp(uint32_t(uint64_t(kHostRamMb) * 30 / 100),
                       UINT32_C(1536), UINT32_C(3072));
        limit_hard_mb =
            std::max(limit_hard_mb, dynamic_hard_mb + limit_scaled_resolve_add_mb);
      }
    }
  }
  uint32_t limit_soft_lifetime =
      cvars::texture_cache_memory_limit_soft_lifetime * 1000;
  bool destroyed_any = false;
  const uint32_t budget_mb = cvars::vulkan_texture_cache_budget_mb;
  while (texture_used_first_ != nullptr) {
    Texture* texture = texture_used_first_;
    if (!wave7_spirv::ShouldEvictTextureForMemoryBudget(
            textures_total_host_memory_usage_, budget_mb, limit_soft_mb,
            limit_hard_mb, texture->last_usage_submission_index(),
            completed_submission_index, texture->last_usage_time(),
            current_time, limit_soft_lifetime)) {
      break;
    }
    if (!destroyed_any) {
      destroyed_any = true;
      // The texture being destroyed might have been bound in the previous
      // submissions, and nothing has overwritten the binding yet, so completion
      // of the submission where the texture was last actually used on the GPU
      // doesn't imply that it's not bound currently. Reset bindings if
      // any texture has been destroyed.
      ResetTextureBindings();
    }
    // Remove the texture from the map and destroy it via its unique_ptr.
    ForgetTextureFindMemo(texture);
    auto found_texture_it = textures_.find(texture->key());
    assert_true(found_texture_it != textures_.end());
    if (found_texture_it != textures_.end()) {
      assert_true(found_texture_it->second.get() == texture);
      textures_.erase(found_texture_it);
      // `texture` is invalid now.
    }
  }
  if (destroyed_any) {
    COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
  }
}

bool TextureCache::RecreateTextureForHostChange(
    const TextureKey& key, uint64_t completed_submission_index) {
  auto it = textures_.find(key);
  if (it == textures_.end()) {
    return false;
  }
  Texture* texture = it->second.get();
  if (!texture ||
      texture->last_usage_submission_index() > completed_submission_index) {
    // Still in flight - try again later rather than destroying a bound image.
    return false;
  }
  // The texture may still be bound from an earlier submission with nothing
  // having overwritten the binding, same reasoning as the LRU eviction path.
  ResetTextureBindings();
  ForgetTextureFindMemo(texture);
  textures_.erase(it);
  return true;
}

void TextureCache::BeginSubmission(uint64_t new_submission_index) {
  assert_true(new_submission_index > current_submission_index_);
  current_submission_index_ = new_submission_index;
  current_submission_time_ = xe::Clock::QueryHostUptimeMillis();
  submission_gpu_write_seqs_.emplace_back(new_submission_index,
                                          shared_memory().gpu_write_seq());
}

void TextureCache::BeginFrame() {
#if defined(__ANDROID__)
  {
    char value[PROP_VALUE_MAX] = {};
    if (__system_property_get("debug.xendroid.skip_unchanged_tex_reloads",
                              value) > 0 &&
        (value[0] == '0' || value[0] == '1') && value[1] == '\0') {
      const bool enabled = value[0] == '1';
      if (cvars::gpu_skip_unchanged_texture_reloads != enabled) {
        cvars::gpu_skip_unchanged_texture_reloads = enabled;
        XELOGI(
            "debug.xendroid.skip_unchanged_tex_reloads: "
            "gpu_skip_unchanged_texture_reloads = {}",
            enabled);
      }
    }
  }
#endif
  // In case there was a failure to create something in the previous frame, make
  // sure bindings are reset so a new attempt will surely be made if the texture
  // is requested again.
  ResetTextureBindings();
}

void TextureCache::MarkRangeAsResolved(uint32_t start_unscaled,
                                       uint32_t length_unscaled,
                                       bool resolution_scaled) {
  if (length_unscaled == 0) {
    return;
  }
  start_unscaled &= 0x1FFFFFFF;
  length_unscaled = std::min(length_unscaled, 0x20000000 - start_unscaled);
  NoteResolvedRange(start_unscaled, length_unscaled);

  if (IsDrawResolutionScaled()) {
    uint32_t page_first = start_unscaled >> 12;
    uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
    uint32_t block_first = page_first >> 5;
    uint32_t block_last = page_last >> 5;
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = block_first; i <= block_last; ++i) {
      uint32_t add_bits = UINT32_MAX;
      if (i == block_first) {
        add_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (i == block_last && (page_last & 31) != 31) {
        add_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (resolution_scaled) {
        scaled_resolve_pages_[i] |= add_bits;
        scaled_resolve_pages_l2_[i >> 6] |= UINT64_C(1) << (i & 63);
      } else {
        // Native resolve data is in shared memory.
        // Clear the same way the CPU write watch does.
        scaled_resolve_pages_[i] &= ~add_bits;
        if (!scaled_resolve_pages_[i]) {
          scaled_resolve_pages_l2_[i >> 6] &= ~(UINT64_C(1) << (i & 63));
        }
      }
    }
  }

  // Invalidate textures. Toggling individual textures between scaled and
  // unscaled also relies on invalidation through shared memory.
  shared_memory().RangeWrittenByGpu(start_unscaled, length_unscaled);
}

uint32_t TextureCache::GuestToHostSwizzle(uint32_t guest_swizzle,
                                          uint32_t host_format_swizzle) {
  uint32_t host_swizzle = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t guest_swizzle_component = (guest_swizzle >> (3 * i)) & 0b111;
    uint32_t host_swizzle_component;
    if (guest_swizzle_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      // Get rid of 6 and 7 values (to prevent host GPU errors if the game has
      // something broken) the simple way - by changing them to 4 (0) and 5 (1).
      host_swizzle_component = guest_swizzle_component & 0b101;
    } else {
      host_swizzle_component =
          (host_format_swizzle >> (3 * guest_swizzle_component)) & 0b111;
    }
    host_swizzle |= host_swizzle_component << (3 * i);
  }
  return host_swizzle;
}

void TextureCache::RequestTextures(uint32_t used_texture_mask) {
  const auto& regs = register_file();

  // Clear the aggregate flag, but invalidate only actually used outdated
  // bindings below to avoid resyncing all slots on unrelated texture updates.
  texture_became_outdated_.exchange(false, std::memory_order_acquire);
  InvalidateUsedOutdatedBindings(used_texture_mask);

  // Update the texture keys and the textures.
  uint32_t bindings_changed = 0;
  uint32_t textures_remaining = used_texture_mask & ~texture_bindings_in_sync_;
  uint32_t index = 0;

  Texture* textures_to_load[64];  // max bits = 32, can be unsigned + signed
                                  // means max array size = 64
  uint32_t num_textures_to_load = 0;
  // Textures bound to multiple fetch constants are only loaded once.
  auto queue_texture_to_load = [&](Texture* texture) {
    for (uint32_t i = 0; i < num_textures_to_load; ++i) {
      if (textures_to_load[i] == texture) {
        return;
      }
    }
    textures_to_load[num_textures_to_load++] = texture;
  };
  while (xe::bit_scan_forward(textures_remaining, &index)) {
    uint32_t index_bit = UINT32_C(1) << index;
    textures_remaining = xe::clear_lowest_bit(textures_remaining);
    TextureBinding& binding = texture_bindings_[index];
    xenos::xe_gpu_texture_fetch_t fetch = regs.GetTextureFetch(index);
    TextureKey old_key = binding.key;
    uint32_t old_integer_scale_bits = binding.integer_scale_bits;
    uint8_t old_swizzled_signs = binding.swizzled_signs;
    const bool binding_was_outdated =
        old_key.is_valid && IsBindingOutdatedForUse(binding);
    BindingInfoFromFetchConstant(fetch, binding.key, &binding.swizzled_signs);
    ApplyMipChainSharing(binding.key);
    texture_bindings_in_sync_ |= index_bit;
    if (!binding.key.is_valid) {
      // An invalid fetch constant still has a destination swizzle: its
      // constant components read as 0 or 1, the rest as the null texture's 0.
      // Halo 4's video shader takes the frame's opacity from the constant 1
      // of a fetch constant with no texture - 0 left the videos invisible.
      const uint32_t constant_swizzle = GuestToHostSwizzle(
          fetch.swizzle, xenos::XE_GPU_TEXTURE_SWIZZLE_0000);
      if (old_key.is_valid || binding.host_swizzle != constant_swizzle) {
        bindings_changed |= index_bit;
      }
      binding.Reset();
      binding.host_swizzle = constant_swizzle;
      continue;
    }
    uint32_t old_host_swizzle = binding.host_swizzle;
    binding.host_swizzle =
        GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(binding.key));
    binding.integer_scale_bits = GetIntegerScaleBits(
        fetch.format, fetch.num_format, fetch.swizzle, binding.swizzled_signs);

    // Check if need to load the unsigned and the signed versions of the texture
    // (if the format is emulated with different host bit representations for
    // signed and unsigned - otherwise only the unsigned one is loaded).
    bool key_changed = binding.key != old_key;
    bool any_sign_was_not_signed =
        texture_util::IsAnySignNotSigned(old_swizzled_signs);
    bool any_sign_was_signed =
        texture_util::IsAnySignSigned(old_swizzled_signs);
    bool any_sign_is_not_signed =
        texture_util::IsAnySignNotSigned(binding.swizzled_signs);
    bool any_sign_is_signed =
        texture_util::IsAnySignSigned(binding.swizzled_signs);
    if (key_changed || binding.integer_scale_bits != old_integer_scale_bits ||
        binding.host_swizzle != old_host_swizzle ||
        any_sign_is_not_signed != any_sign_was_not_signed ||
        any_sign_is_signed != any_sign_was_signed) {
      bindings_changed |= index_bit;
    }
    bool load_unsigned_data = false, load_signed_data = false;
    if (IsSignedVersionSeparateForFormat(binding.key)) {
      // Can reuse previously loaded unsigned/signed versions if the key is the
      // same and the texture was previously bound as unsigned/signed
      // respectively (checking the previous values of signedness rather than
      // binding.texture != nullptr and binding.texture_signed != nullptr also
      // prevents repeated attempts to load the texture if it has failed to
      // load).
      if (any_sign_is_not_signed) {
        if (key_changed || !any_sign_was_not_signed) {
          binding.texture = FindOrCreateTexture(binding.key);
          load_unsigned_data = true;
        } else if (binding_was_outdated && binding.texture != nullptr) {
          // Fetch constants unchanged but watched guest memory changed - force
          // a data upload against the same Texture*.
          load_unsigned_data = true;
        }
      } else {
        binding.texture = nullptr;
      }
      if (any_sign_is_signed) {
        if (key_changed || !any_sign_was_signed) {
          TextureKey signed_key = binding.key;
          signed_key.signed_separate = 1;
          binding.texture_signed = FindOrCreateTexture(signed_key);
          load_signed_data = true;
        } else if (binding_was_outdated && binding.texture_signed != nullptr) {
          load_signed_data = true;
        }
      } else {
        binding.texture_signed = nullptr;
      }
    } else {
      // Same resource for both unsigned and signed, but descriptor formats may
      // be different.
      if (key_changed) {
        binding.texture = FindOrCreateTexture(binding.key);
        load_unsigned_data = true;
      } else if (binding_was_outdated && binding.texture != nullptr) {
        load_unsigned_data = true;
      }
      binding.texture_signed = nullptr;
    }
    if (load_unsigned_data && binding.texture != nullptr) {
      queue_texture_to_load(binding.texture);
    }
    if (load_signed_data && binding.texture_signed != nullptr) {
      queue_texture_to_load(binding.texture_signed);
    }
  }

  LoadTexturesData(textures_to_load, num_textures_to_load);

  if (bindings_changed) {
    UpdateTextureBindingsImpl(bindings_changed);
  }

  RecordUsedTexturesInTrace(used_texture_mask);
}

void TextureCache::RecordUsedTexturesInTrace(uint32_t used_texture_mask) {
  if (!trace_writer_ || !trace_writer_->is_open()) {
    return;
  }
  // Only ranges the shared memory actually uploads are recorded, so a texture
  // still resident from an earlier frame would never reach the trace. The
  // writer drops ranges it has already written.
  uint32_t textures_remaining = used_texture_mask;
  uint32_t index = 0;
  while (xe::bit_scan_forward(textures_remaining, &index)) {
    textures_remaining = xe::clear_lowest_bit(textures_remaining);
    const TextureBinding& binding = texture_bindings_[index];
    if (!binding.key.is_valid) {
      continue;
    }
    const Texture* texture =
        binding.texture ? binding.texture : binding.texture_signed;
    if (!texture) {
      continue;
    }
    if (binding.key.base_page) {
      trace_writer_->WriteMemoryReadCached(
          binding.key.base_page << 12,
          xe::align(texture->GetGuestBaseSize(), UINT32_C(16)));
    }
    if (binding.key.mip_page) {
      trace_writer_->WriteMemoryReadCached(
          binding.key.mip_page << 12,
          xe::align(texture->GetGuestMipsSize(), UINT32_C(16)));
    }
  }
}

bool TextureCache::AnyUsedTextureRequestWorkPending(
    uint32_t used_texture_mask) const {
  if (!used_texture_mask) {
    return false;
  }
  // Any used slot that is out of sync needs work.
  if (used_texture_mask & ~texture_bindings_in_sync_) {
    return true;
  }
  // Any in-sync slot whose backing texture data is outdated also needs work.
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (binding.key.is_valid && IsBindingOutdatedForUse(binding)) {
      return true;
    }
  }
  return false;
}

bool TextureCache::IsBindingOutdatedForUse(
    const TextureBinding& binding) const {
  auto is_texture_outdated = [](const Texture* texture) {
    return texture && (texture->base_outdated_lockless() ||
                       texture->mips_outdated_lockless());
  };
  return is_texture_outdated(binding.texture) ||
         is_texture_outdated(binding.texture_signed);
}

// Clears the in-sync bit for used slots whose backing texture data is stale so
// the main RequestTextures loop reprocesses them (re-binding the same Texture*
// with fresh data uploaded via LoadTexturesData). Only used-and-outdated slots
// are touched; non-used and clean slots keep their cached state.
void TextureCache::InvalidateUsedOutdatedBindings(uint32_t used_texture_mask) {
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    uint32_t index_bit = UINT32_C(1) << index;
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (IsBindingOutdatedForUse(binding)) {
      texture_bindings_in_sync_ &= ~index_bit;
    }
  }
}

const char* TextureCache::TextureKey::GetLogDimensionName(
    xenos::DataDimension dimension) {
  switch (dimension) {
    case xenos::DataDimension::k1D:
      return "1D";
    case xenos::DataDimension::k2DOrStacked:
      return "2D";
    case xenos::DataDimension::k3D:
      return "3D";
    case xenos::DataDimension::kCube:
      return "cube";
    default:
      assert_unhandled_case(dimension);
      return "unknown";
  }
}

void TextureCache::TextureKey::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}), mips at 0x{:08X}",
      action, tiled ? "tiled" : "linear", scaled_resolve ? "scaled " : "",
      GetWidth(), GetHeight(), GetDepthOrArraySize(), GetLogDimensionName(),
      FormatInfo::GetName(format), mip_max_level + 1, packed_mips ? "" : "un",
      mip_max_level != 0 ? "s" : "", base_page << 12, pitch << 5,
      mip_page << 12);
}

void TextureCache::Texture::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}, size 0x{:08X}), mips at 0x{:08X} (size "
      "0x{:08X})",
      action, key_.tiled ? "tiled" : "linear",
      key_.scaled_resolve ? "scaled " : "", key_.GetWidth(), key_.GetHeight(),
      key_.GetDepthOrArraySize(), key_.GetLogDimensionName(),
      FormatInfo::GetName(key_.format), key_.mip_max_level + 1,
      key_.packed_mips ? "" : "un", key_.mip_max_level != 0 ? "s" : "",
      key_.base_page << 12, key_.pitch << 5, GetGuestBaseSize(),
      key_.mip_page << 12, GetGuestMipsSize());
}

// The texture must be in the recent usage list. Place it in front now because
// after creation, the texture will likely be used immediately, and it should
// not be destroyed immediately after creation if dropping of old textures is
// performed somehow. The list is maintained by the Texture, not the
// TextureCache itself (unlike the `textures_` container).
TextureCache::Texture::Texture(TextureCache& texture_cache,
                               const TextureKey& key, bool track_usage)
    : texture_cache_(texture_cache),
      key_(key),
      guest_layout_(key.GetGuestLayout()),
      last_usage_submission_index_(texture_cache.current_submission_index_),
      last_usage_time_(texture_cache.current_submission_time_),
      used_previous_(track_usage ? texture_cache.texture_used_last_ : nullptr),
      used_next_(nullptr),
      in_usage_list_(track_usage) {
  if (track_usage) {
    if (texture_cache.texture_used_last_) {
      texture_cache.texture_used_last_->used_next_ = this;
    } else {
      texture_cache.texture_used_first_ = this;
    }
    texture_cache.texture_used_last_ = this;
  }

  // Never try to upload data that doesn't exist.
  base_outdated_ = guest_layout().base.level_data_extent_bytes != 0;
  mips_outdated_ = guest_layout().mips_total_extent_bytes != 0;

  // texture_partial_reload: a watch for each layer of each level.
  const texture_util::TextureGuestLayout& layout = guest_layout();
  if (cvars::texture_partial_reload &&
      texture_cache.partial_reloads_supported_ && !key.scaled_resolve &&
      (key.dimension == xenos::DataDimension::k2DOrStacked ||
       key.dimension == xenos::DataDimension::kCube) &&
      layout.packed_level > layout.max_level &&
      (layout.max_level == 0 || key.mip_page != 0)) {
    const uint32_t layers = layout.array_size;
    const uint32_t count = (layout.max_level + 1) * layers;
    if ((layers > 1 || layout.max_level > 0) && count <= 64) {
      subresource_count_ = count;
      subresource_layers_ = layers;
      subresource_watch_handles_ =
          std::make_unique<SharedMemory::WatchHandle[]>(count);
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t start, length;
        GetSubresourceRange(i, start, length);
        if (length) {
          outdated_subresources_ |= uint64_t(1) << i;
        }
      }
    }
  }
}

void TextureCache::Texture::GetSubresourceRange(uint32_t index,
                                                uint32_t& start_out,
                                                uint32_t& length_out) const {
  const uint32_t level = index / subresource_layers_;
  const uint32_t layer = index % subresource_layers_;
  const texture_util::TextureGuestLayout& layout = guest_layout();
  const texture_util::TextureGuestLayout::Level& level_layout =
      level ? layout.mips[level] : layout.base;
  start_out = (level ? (key_.mip_page << 12) + layout.mip_offsets_bytes[level]
                     : key_.base_page << 12) +
              layer * level_layout.array_slice_stride_bytes;
  length_out = level_layout.array_slice_data_extent_bytes;
}

TextureCache::Texture::~Texture() {
  {
    // A watch fired by a guest thread unlinks its range and clears the handle
    // under the global lock, so check the handles under it too, or a stale
    // range would be unlinked twice, corrupting the watch free lists.
    auto global_lock = xe::global_critical_region::Acquire();
    for (uint32_t i = 0; i < subresource_count_; ++i) {
      if (subresource_watch_handles_[i]) {
        texture_cache().shared_memory().UnwatchMemoryRange(
            subresource_watch_handles_[i]);
      }
    }
    if (mips_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(mips_watch_handle_);
    }
    if (base_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(base_watch_handle_);
    }
  }

  // Only remove from usage list if we were added to it (track_usage=true).
  if (in_usage_list_) {
    texture_cache_.UnregisterLinkCandidate(this);
    if (used_previous_) {
      used_previous_->used_next_ = used_next_;
    } else {
      texture_cache_.texture_used_first_ = used_next_;
    }
    if (used_next_) {
      used_next_->used_previous_ = used_previous_;
    } else {
      texture_cache_.texture_used_last_ = used_previous_;
    }
  }

  texture_cache_.UpdateTexturesTotalHostMemoryUsage(0, host_memory_usage_);
}

bool TextureCache::Texture::MakeUpToDateAndWatch(
    const global_unique_lock_type& global_lock, bool update_base,
    bool update_mips) {
  SharedMemory& shared_memory = texture_cache().shared_memory();
  assert_true(global_lock.owns_lock());
  if (subresource_count_) {
    // What the load covered - not what became outdated during it.
    uint64_t loaded = loading_subresources_;
    const uint64_t base_mask = subresource_layers_ >= 64
                                   ? ~uint64_t(0)
                                   : (uint64_t(1) << subresource_layers_) - 1;
    if (!update_base) {
      loaded &= ~base_mask;
    }
    if (!update_mips) {
      loaded &= base_mask;
    }
    for (uint64_t bits = loaded; bits; bits &= bits - 1) {
      uint32_t start, length;
      GetSubresourceRange(xe::tzcnt(bits), start, length);
      if (length && !shared_memory.IsRangeValid(
                        start, xe::align(length, UINT32_C(16)))) {
        return false;
      }
    }
    for (uint64_t bits = loaded; bits; bits &= bits - 1) {
      const uint32_t index = xe::tzcnt(bits);
      uint32_t start, length;
      GetSubresourceRange(index, start, length);
      outdated_subresources_ &= ~(uint64_t(1) << index);
      if (subresource_watch_handles_[index]) {
        shared_memory.UnwatchMemoryRange(subresource_watch_handles_[index]);
        subresource_watch_handles_[index] = nullptr;
      }
      if (length) {
        subresource_watch_handles_[index] = shared_memory.WatchMemoryRange(
            start, length, TextureCache::WatchCallback, this, nullptr,
            2 + index);
      }
    }
    loading_subresources_ &= ~loaded;
    base_outdated_ = (outdated_subresources_ & base_mask) != 0;
    mips_outdated_ = (outdated_subresources_ & ~base_mask) != 0;
    if (!base_outdated_ && !mips_outdated_) {
      ever_loaded_ = true;
    }
    return true;
  }
  const bool watch_base = update_base && base_outdated_;
  const bool watch_mips = update_mips && mips_outdated_;
  if (watch_base &&
      !shared_memory.IsRangeValid(
          key().base_page << 12, xe::align(GetGuestBaseSize(), UINT32_C(16)))) {
    return false;
  }
  if (watch_mips &&
      !shared_memory.IsRangeValid(
          key().mip_page << 12, xe::align(GetGuestMipsSize(), UINT32_C(16)))) {
    return false;
  }

  if (watch_base) {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = false;
    if (base_watch_handle_) {
      shared_memory.UnwatchMemoryRange(base_watch_handle_);
    }
    base_watch_handle_ = shared_memory.WatchMemoryRange(
        key().base_page << 12, GetGuestBaseSize(), TextureCache::WatchCallback,
        this, nullptr, 0);
  }
  if (watch_mips) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = false;
    if (mips_watch_handle_) {
      shared_memory.UnwatchMemoryRange(mips_watch_handle_);
    }
    mips_watch_handle_ = shared_memory.WatchMemoryRange(
        key().mip_page << 12, GetGuestMipsSize(), TextureCache::WatchCallback,
        this, nullptr, 1);
  }
  if (!base_outdated_ && !mips_outdated_) {
    ever_loaded_ = true;
  }
  return true;
}

bool TextureCache::Texture::CompleteResolveLinkLevel(
    const global_unique_lock_type& global_lock, uint32_t level,
    uint32_t layer) {
  assert_true(global_lock.owns_lock());
  gpu_invalidated_since_load_ = true;
  if (level == 0) {
    has_base_hash_ = false;
  } else {
    has_mips_hash_ = false;
  }
  SharedMemory& shared_memory = texture_cache().shared_memory();
  if (subresource_count_) {
    const uint32_t index = level * subresource_layers_ + layer;
    if (index >= subresource_count_) {
      return false;
    }
    uint32_t start, length;
    GetSubresourceRange(index, start, length);
    if (length &&
        !shared_memory.IsRangeValid(start, xe::align(length, UINT32_C(16)))) {
      return false;
    }
    outdated_subresources_ &= ~(uint64_t(1) << index);
    if (subresource_watch_handles_[index]) {
      shared_memory.UnwatchMemoryRange(subresource_watch_handles_[index]);
      subresource_watch_handles_[index] = nullptr;
    }
    if (length) {
      subresource_watch_handles_[index] = shared_memory.WatchMemoryRange(
          start, length, TextureCache::WatchCallback, this, nullptr, 2 + index);
    }
    const uint64_t base_mask = subresource_layers_ >= 64
                                   ? ~uint64_t(0)
                                   : (uint64_t(1) << subresource_layers_) - 1;
    base_outdated_ = (outdated_subresources_ & base_mask) != 0;
    mips_outdated_ = (outdated_subresources_ & ~base_mask) != 0;
    if (!base_outdated_ && !mips_outdated_) {
      ever_loaded_ = true;
    }
    return true;
  }
  return MakeUpToDateAndWatch(global_lock, level == 0, level != 0);
}

void TextureCache::Texture::MarkAsUsed() {
  // Textures not in usage tracking (track_usage=false) should not be linked.
  if (!in_usage_list_) {
    return;
  }
  assert_true(last_usage_submission_index_ <=
              texture_cache_.current_submission_index_);
  // This is called very frequently, don't relink unless needed for caching.
  if (last_usage_submission_index_ >=
      texture_cache_.current_submission_index_) {
    return;
  }
  last_usage_submission_index_ = texture_cache_.current_submission_index_;
  last_usage_time_ = texture_cache_.current_submission_time_;
  if (used_next_ == nullptr) {
    // Already the most recently used.
    return;
  }
  if (used_previous_ != nullptr) {
    used_previous_->used_next_ = used_next_;
  } else {
    texture_cache_.texture_used_first_ = used_next_;
  }
  used_next_->used_previous_ = used_previous_;
  used_previous_ = texture_cache_.texture_used_last_;
  used_next_ = nullptr;
  texture_cache_.texture_used_last_->used_next_ = this;
  texture_cache_.texture_used_last_ = this;
}

void TextureCache::Texture::MarkOutdated(
    [[maybe_unused]] const global_unique_lock_type& global_lock, bool mark_base,
    bool mark_mips) {
  assert_true(global_lock.owns_lock());
  SharedMemory& shared_memory = texture_cache().shared_memory();
  if (subresource_count_) {
    for (uint32_t index = 0; index < subresource_count_; ++index) {
      const bool is_base = index < subresource_layers_;
      if ((is_base && mark_base) || (!is_base && mark_mips)) {
        outdated_subresources_ |= uint64_t(1) << index;
        if (subresource_watch_handles_[index]) {
          shared_memory.UnwatchMemoryRange(subresource_watch_handles_[index]);
          subresource_watch_handles_[index] = nullptr;
        }
      }
    }
    if (mark_base && GetGuestBaseSize() != 0) {
      base_outdated_ = true;
    }
    if (mark_mips && GetGuestMipsSize() != 0) {
      mips_outdated_ = true;
    }
    return;
  }
  if (mark_base && GetGuestBaseSize() != 0) {
    base_outdated_ = true;
    if (base_watch_handle_) {
      shared_memory.UnwatchMemoryRange(base_watch_handle_);
      base_watch_handle_ = nullptr;
    }
  }
  if (mark_mips && GetGuestMipsSize() != 0) {
    mips_outdated_ = true;
    if (mips_watch_handle_) {
      shared_memory.UnwatchMemoryRange(mips_watch_handle_);
      mips_watch_handle_ = nullptr;
    }
  }
}

void TextureCache::Texture::SetLoadedHashes(
    [[maybe_unused]] const global_unique_lock_type& global_lock, bool set_base,
    uint64_t base_hash, bool set_mips, uint64_t mips_hash,
    uint64_t gpu_write_seq, bool clear_gpu_invalidated) {
  assert_true(global_lock.owns_lock());
  if (set_base) {
    base_hash_ = base_hash;
    has_base_hash_ = true;
  }
  if (set_mips) {
    mips_hash_ = mips_hash;
    has_mips_hash_ = true;
  }
  if (set_base || set_mips) {
    load_gpu_write_seq_ = gpu_write_seq;
  }
  if (clear_gpu_invalidated) {
    gpu_invalidated_since_load_ = false;
  }
}

void TextureCache::Texture::ClearLoadedHashes(
    [[maybe_unused]] const global_unique_lock_type& global_lock,
    bool clear_base, bool clear_mips, bool mark_gpu_invalidated) {
  assert_true(global_lock.owns_lock());
  if (clear_base) {
    has_base_hash_ = false;
  }
  if (clear_mips) {
    has_mips_hash_ = false;
  }
  if (mark_gpu_invalidated) {
    gpu_invalidated_since_load_ = true;
  }
}

void TextureCache::Texture::WatchCallback(
    [[maybe_unused]] const global_unique_lock_type& global_lock,
    uint64_t argument, bool invalidated_by_gpu) {
  if (invalidated_by_gpu) {
    gpu_invalidated_since_load_ = true;
    if (argument == 0) {
      has_base_hash_ = false;
    } else if (argument == 1) {
      has_mips_hash_ = false;
    } else {
      has_base_hash_ = false;
      has_mips_hash_ = false;
    }
  }
  if (argument >= 2) {
    const uint32_t index = uint32_t(argument - 2);
    outdated_subresources_ |= uint64_t(1) << index;
    subresource_watch_handles_[index] = nullptr;
    if (index < subresource_layers_) {
      base_outdated_ = true;
    } else {
      mips_outdated_ = true;
    }
    return;
  }
  if (argument != 0) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = true;
    mips_watch_handle_ = nullptr;
  } else {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = true;
    base_watch_handle_ = nullptr;
  }
}

void TextureCache::WatchCallback(const global_unique_lock_type& global_lock,
                                 void* context, void* data, uint64_t argument,
                                 bool invalidated_by_gpu) {
  Texture& texture = *static_cast<Texture*>(context);
  texture.WatchCallback(global_lock, argument, invalidated_by_gpu);
  texture.texture_cache().texture_became_outdated_.store(
      true, std::memory_order_release);
}

void TextureCache::DestroyAllTextures(bool from_destructor) {
  ResetTextureBindings(from_destructor);
  submission_gpu_write_seqs_.clear();
  resolved_ranges_.fill({});
  resolved_ranges_next_ = 0;
  if (scaled_resolve_pages_) {
    std::memset(scaled_resolve_pages_.get(), 0,
                sizeof(uint32_t) * (SharedMemory::kBufferSize >> (12 + 5)));
    std::memset(scaled_resolve_pages_l2_, 0, sizeof(scaled_resolve_pages_l2_));
  }
  for (TextureFindMemoEntry& entry : texture_find_memo_) {
    entry.texture = nullptr;
  }
  link_candidates_.clear();
  chain_max_levels_.clear();
  textures_.clear();
  COUNT_profile_set("gpu/texture_cache/textures", 0);
}

void TextureCache::InvalidateAllTextureHashesAndData() {
  {
    auto global_lock = global_critical_region_.Acquire();
    submission_gpu_write_seqs_.clear();
    resolved_ranges_.fill({});
    resolved_ranges_next_ = 0;
    if (scaled_resolve_pages_) {
      std::memset(scaled_resolve_pages_.get(), 0,
                  sizeof(uint32_t) * (SharedMemory::kBufferSize >> (12 + 5)));
      std::memset(scaled_resolve_pages_l2_, 0,
                  sizeof(scaled_resolve_pages_l2_));
    }
    for (auto& entry : textures_) {
      Texture& texture = *entry.second;
      texture.ClearLoadedHashes(global_lock, true, true, true);
      texture.MarkOutdated(global_lock, true, true);
    }
    texture_became_outdated_.store(true, std::memory_order_release);
  }
  ResetTextureBindings(false);
}

uint32_t TextureCache::GetTextureFindMemoIndex(const TextureKey& key) {
  static_assert(sizeof(TextureKey) == 2 * sizeof(uint64_t));
  uint64_t words[2];
  std::memcpy(words, &key, sizeof(words));
  return uint32_t((((words[0] * UINT64_C(0x9E3779B97F4A7C15)) ^ words[1]) *
                   UINT64_C(0xBF58476D1CE4E5B9)) >>
                  (64 - kTextureFindMemoSizeLog2));
}

void TextureCache::ForgetTextureFindMemo(const Texture* texture) {
  TextureFindMemoEntry& entry =
      texture_find_memo_[GetTextureFindMemoIndex(texture->key())];
  if (entry.texture == texture) {
    entry.texture = nullptr;
  }
}

TextureCache::Texture* TextureCache::FindOrCreateTexture(TextureKey key) {
  // Check if the texture is a scaled resolve texture.
  if (IsDrawResolutionScaled() && key.tiled &&
      IsScaledResolveSupportedForFormat(key)) {
    texture_util::TextureGuestLayout scaled_resolve_guest_layout =
        key.GetGuestLayout();
    if ((scaled_resolve_guest_layout.base.level_data_extent_bytes &&
         IsRangeScaledResolved(
             key.base_page << 12,
             scaled_resolve_guest_layout.base.level_data_extent_bytes)) ||
        (scaled_resolve_guest_layout.mips_total_extent_bytes &&
         IsRangeScaledResolved(
             key.mip_page << 12,
             scaled_resolve_guest_layout.mips_total_extent_bytes))) {
      key.scaled_resolve = 1;
    }
  }

  uint32_t host_width = key.GetWidth();
  uint32_t host_height = key.GetHeight();
  if (key.scaled_resolve) {
    host_width *= draw_resolution_scale_x();
    host_height *= draw_resolution_scale_y();
  }
  // With 3x resolution scaling, a 2D texture may become bigger than the
  // Direct3D 11 limit, and with 2x, a 3D one as well.
  // TODO(Triang3l): Skip mips on Vulkan in this case - the minimum requirement
  // there is 4096, which is below the Xenos maximum texture size of 8192.
  uint32_t max_host_width_height = GetMaxHostTextureWidthHeight(key.dimension);
  uint32_t max_host_depth_or_array_size =
      GetMaxHostTextureDepthOrArraySize(key.dimension);
  if (host_width > max_host_width_height ||
      host_height > max_host_width_height ||
      key.GetDepthOrArraySize() > max_host_depth_or_array_size) {
    return nullptr;
  }

  // Try to find an existing texture.
  // TODO(Triang3l): Reuse a texture with mip_page unchanged, but base_page
  // previously 0, now not 0, to save memory - common case in streaming.
  const bool use_find_memo = cvars::texture_lookup_memo;
  TextureFindMemoEntry& find_memo =
      texture_find_memo_[GetTextureFindMemoIndex(key)];
  if (use_find_memo && find_memo.texture && find_memo.key == key) {
    return find_memo.texture;
  }
  auto found_texture_it = textures_.find(key);
  if (found_texture_it != textures_.end()) {
    if (use_find_memo) {
      find_memo.key = key;
      find_memo.texture = found_texture_it->second.get();
    }
    return found_texture_it->second.get();
  }

  // Create the texture and add it to the map.
  Texture* texture;
  {
    std::unique_ptr<Texture> new_texture = CreateTexture(key);
    if (!new_texture) {
      key.LogAction("Failed to create");
      return nullptr;
    }
    assert_true(new_texture->key() == key);
    texture =
        textures_.emplace(key, std::move(new_texture)).first->second.get();
  }
  if (use_find_memo) {
    find_memo.key = key;
    find_memo.texture = texture;
  }
  COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
  RegisterLinkCandidate(texture);
  texture->LogAction("Created");
  return texture;
}

void TextureCache::RegisterLinkCandidate(Texture* texture) {
  if (!texture) {
    return;
  }
  const TextureKey& key = texture->key();
  if (!key.IsResolveLinkShape()) {
    return;
  }
  const FormatInfo* format_info = FormatInfo::Get(key.format);
  if (!format_info || format_info->block_width != 1 ||
      format_info->block_height != 1) {
    return;
  }
  if (key.base_page != 0) {
    link_candidates_.emplace(key.base_page, texture);
  }
  if (key.mip_max_level != 0 && key.mip_page != 0 &&
      key.mip_page != key.base_page) {
    link_candidates_.emplace(key.mip_page, texture);
  }
}

void TextureCache::UnregisterLinkCandidate(Texture* texture) {
  for (auto it = link_candidates_.begin(); it != link_candidates_.end();) {
    if (it->second == texture) {
      it = link_candidates_.erase(it);
    } else {
      ++it;
    }
  }
}

void TextureCache::ApplyMipChainSharing(TextureKey& key) const {
  if (cvars::vulkan_resolve_link_mips <= 0 || !key.is_valid ||
      !key.IsResolveLinkShape() || key.base_page == 0 || key.mip_page == 0 ||
      key.mip_max_level > uint32_t(cvars::vulkan_resolve_link_mips)) {
    return;
  }
  const uint64_t chain_key =
      (uint64_t(key.base_page) << 32) | uint64_t(key.mip_page);
  auto it = chain_max_levels_.find(chain_key);
  if (it != chain_max_levels_.end() && it->second > key.mip_max_level) {
    const uint32_t max_dim = std::max(key.GetWidth(), key.GetHeight());
    const uint32_t max_possible_level = 31u - xe::lzcnt(max_dim);
    const uint32_t target_level = std::min(it->second, max_possible_level);
    if (target_level > key.mip_max_level) {
      key.mip_max_level = target_level;
    }
  }
}

void TextureCache::GetResolveLinkCandidates(
    uint32_t dest_base, uint32_t pitch_tiles, uint32_t dest_x0,
    uint32_t dest_y0, uint32_t width, uint32_t height,
    xenos::ColorFormat dest_format, xenos::Endian dest_endian,
    std::vector<LinkCandidate>& out) {
  out.clear();
  if (cvars::vulkan_resolve_link_mips <= 0 || link_candidates_.empty() ||
      !pitch_tiles || !width || !height) {
    return;
  }
  dest_base &= 0x1FFFFFFFu;
  const xenos::TextureFormat base_format =
      GetBaseFormat(xenos::TextureFormat(dest_format));
  const FormatInfo* format_info = FormatInfo::Get(base_format);
  if (!format_info || format_info->block_width != 1 ||
      format_info->block_height != 1) {
    return;
  }
  const uint32_t bytes_per_block = format_info->bytes_per_block();
  const uint32_t tile_bytes =
      xenos::kTextureTileWidthHeight * xenos::kTextureTileWidthHeight *
      bytes_per_block;
  if (!tile_bytes) {
    return;
  }
  const uint32_t resolve_pitch_texels = pitch_tiles * 32u;
  const uint32_t max_link_mips = uint32_t(cvars::vulkan_resolve_link_mips);

  // Deduplicate textures registered under both base_page and mip_page.
  Texture* seen[64];
  uint32_t seen_count = 0;
  for (const auto& pair : link_candidates_) {
    Texture* texture = pair.second;
    if (!texture) {
      continue;
    }
    bool duplicate = false;
    for (uint32_t s = 0; s < seen_count; ++s) {
      if (seen[s] == texture) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    if (seen_count < 64) {
      seen[seen_count++] = texture;
    }

    const TextureKey& key = texture->key();
    if (!key.IsResolveLinkShape() || key.format != base_format ||
        key.endianness != dest_endian) {
      continue;
    }
    const texture_util::TextureGuestLayout& layout = texture->guest_layout();
    // Check level 0 (base) and unpacked mip levels 1..max_link_mips.
    for (uint32_t level = 0; level <= key.mip_max_level; ++level) {
      if (level >= layout.packed_level || level > max_link_mips) {
        break;
      }
      if (level == 0 && key.base_page == 0) {
        continue;
      }
      if (level != 0 && key.mip_page == 0) {
        break;
      }
      // If multi-mip without per-subresource watches and never loaded yet,
      // don't mark all mips clean from a single mip resolve; still record
      // chain_max_levels_ below so future keys share the full chain.
      const texture_util::TextureGuestLayout::Level& level_layout =
          level == 0 ? layout.base : layout.mips[level];
      const uint32_t level_size = level_layout.level_data_extent_bytes;
      if (!level_size) {
        continue;
      }
      const uint32_t level_guest_base =
          level == 0
              ? (key.base_page << 12)
              : ((key.mip_page << 12) + layout.mip_offsets_bytes[level]);
      if (dest_base < level_guest_base ||
          dest_base >= level_guest_base + level_size) {
        continue;
      }
      const uint32_t delta_bytes = dest_base - level_guest_base;
      if (delta_bytes % tile_bytes != 0) {
        continue;
      }
      const uint32_t level_pitch_blocks = level_layout.x_extent_blocks;
      if (level_pitch_blocks != resolve_pitch_texels) {
        continue;
      }
      const uint32_t pitch_macro_tiles =
          std::max(level_pitch_blocks >> 5, UINT32_C(1));
      const uint32_t tile_index = delta_bytes / tile_bytes;
      const uint32_t dst_x = (tile_index % pitch_macro_tiles) * 32u + dest_x0;
      const uint32_t dst_y = (tile_index / pitch_macro_tiles) * 32u + dest_y0;
      const uint32_t level_width = std::max(key.GetWidth() >> level, 1u);
      const uint32_t level_height = std::max(key.GetHeight() >> level, 1u);
      if (dst_x + width > level_width || dst_y + height > level_height) {
        continue;
      }
      if (level > 0 && key.base_page != 0 && key.mip_page != 0) {
        const uint64_t chain_key =
            (uint64_t(key.base_page) << 32) | uint64_t(key.mip_page);
        uint32_t& recorded = chain_max_levels_[chain_key];
        if (key.mip_max_level > recorded) {
          recorded = std::min(uint32_t(key.mip_max_level), max_link_mips);
        }
      }
      const bool full_level =
          dst_x == 0 && dst_y == 0 && width == level_width &&
          height == level_height;
      const bool can_link =
          texture->ever_loaded() || texture->has_subresource_watches() ||
          (key.mip_max_level == 0 && full_level);
      if (can_link) {
        out.push_back(LinkCandidate{texture, level, dst_x, dst_y});
      }
      break;
    }
  }
}

void TextureCache::CompleteResolveLink(Texture& texture, uint32_t level,
                                       uint32_t layer) {
  auto global_lock = global_critical_region_.Acquire();
  texture.CompleteResolveLinkLevel(global_lock, level, layer);
}

// Packs the integer scale the fetch shader reads from the system constant to
// undo the host sampler's normalization - the guest wants e.g. [0, 255], not
// [0, 1]. 6 bits per output component: bits 0:3 = width - 1, bit 4 = signed,
// bit 5 = unsigned-biased. The scale lands after swizzling, so each output lane
// walks the guest swizzle back to its source component's width. component_bits
// only describes the stored width, so the source component is clamped to the
// last stored channel the same way the host swizzle expands the formats.
// (k_16 has a 16 bit width in all four components, k_5_6_5 gives blue in W.)
// Constant (0/1) lanes, gamma, and non-fixed formats have nothing to rescale
// and stay 0.
uint32_t TextureCache::GetIntegerScaleBits(xenos::TextureFormat guest_format,
                                           uint32_t num_format,
                                           uint32_t guest_swizzle,
                                           uint8_t swizzled_signs) {
  // num_format 0 is the normalized/fractional fetch - nothing to rescale.
  const FormatInfo& format_info = *FormatInfo::Get(guest_format);
  uint32_t scale_bits = 0;

  if (!num_format || !format_info.fixed) {
    return 0;
  }

  // Report what the guest asked for even when the scaling is disabled, so a
  // silent log does not get mistaken for "the title never sets num_format".
  {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
      XELOGW(
          "Texture integer num_format requested for {} (swizzle {:#x}, signs "
          "{:#x}) - scaling {}",
          FormatInfo::GetName(format_info.format), guest_swizzle,
          swizzled_signs,
          cvars::texture_integer_num_format ? "applied" : "SUPPRESSED by cvar");
    }
  }
  if (!cvars::texture_integer_num_format) {
    return 0;
  }

  uint32_t last_stored_component = 0;
  for (uint32_t i = 1; i < 4; ++i) {
    if (format_info.component_bits[i]) {
      last_stored_component = i;
    }
  }

  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t source_component = (guest_swizzle >> (i * 3)) & 0b111;
    if (source_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      continue;
    }
    source_component = std::min(source_component, last_stored_component);

    xenos::TextureSign sign =
        xenos::TextureSign((swizzled_signs >> (i * 2)) & 0b11);

    uint8_t width = format_info.component_bits[source_component];
    if (!width || width > 16 || sign == xenos::TextureSign::kGamma) {
      continue;
    }

    uint32_t component_scale = uint32_t(width - 1);
    if (sign == xenos::TextureSign::kSigned) {
      component_scale |= UINT32_C(1) << 4;
      // Unsigned-biased: halve the scaled value and apply an extra offset.
    } else if (sign == xenos::TextureSign::kUnsignedBiased) {
      component_scale |= UINT32_C(1) << 5;
    }

    scale_bits |= component_scale << (i * 6);
  }

  return scale_bits;
}

bool TextureCache::TryReuseUnchangedTexture(
    Texture& texture, bool base_outdated, bool mips_outdated,
    bool& watched_in_reuse_attempt_out,
    PrecomputedTextureHashes* precomputed_out) {
  watched_in_reuse_attempt_out = false;
  if (precomputed_out) {
    *precomputed_out = PrecomputedTextureHashes{};
  }
  if (!cvars::gpu_skip_unchanged_texture_reloads) {
    return false;
  }
  const TextureKey& key = texture.key();
  const uint32_t base_addr = key.base_page << 12;
  const uint32_t base_size = texture.GetGuestBaseSize();
  const uint32_t mip_addr = key.mip_page << 12;
  const uint32_t mips_size = texture.GetGuestMipsSize();

  uint64_t expected_base_hash = 0;
  uint64_t expected_mips_hash = 0;
  uint64_t load_gpu_write_seq = 0;
  {
    auto global_lock = global_critical_region_.Acquire();
    TextureReloadSkipPolicyInput policy{};
    policy.cvar_enabled = cvars::gpu_skip_unchanged_texture_reloads;
    policy.scaled_resolve = key.scaled_resolve != 0;
    policy.has_subresource_watches = texture.has_subresource_watches();
    policy.ever_loaded = texture.ever_loaded();
    policy.gpu_invalidated_since_load = texture.gpu_invalidated_since_load();
    policy.base_outdated = base_outdated;
    policy.mips_outdated = mips_outdated;
    policy.has_base_hash = texture.has_base_hash();
    policy.has_mips_hash = texture.has_mips_hash();
    policy.base_size = base_size;
    policy.mips_size = mips_size;
    policy.max_bytes = cvars::gpu_skip_unchanged_texture_max_bytes;
    if (!CanAttemptUnchangedTextureReloadSkip(policy)) {
      return false;
    }
    expected_base_hash = texture.base_hash();
    expected_mips_hash = texture.mips_hash();
    load_gpu_write_seq = texture.load_gpu_write_seq();
    if (base_outdated &&
        (shared_memory().DidGpuWriteRangeSince(base_addr, base_size,
                                               load_gpu_write_seq) ||
         shared_memory().IsAnyPageGpuWritten(base_addr, base_size))) {
      return false;
    }
    if (mips_outdated &&
        (shared_memory().DidGpuWriteRangeSince(mip_addr, mips_size,
                                               load_gpu_write_seq) ||
         shared_memory().IsAnyPageGpuWritten(mip_addr, mips_size))) {
      return false;
    }
    // CRITICAL: Re-arm write-watches BEFORE hashing guest physical memory via
    // XXH3_64bits so any concurrent CPU store during hashing traps and re-marks
    // the texture outdated!
    if (!texture.MakeUpToDateAndWatch(global_lock, base_outdated,
                                      mips_outdated)) {
      return false;
    }
    watched_in_reuse_attempt_out = true;
  }

  const uint64_t seq_before_hash = shared_memory().gpu_write_seq();
  uint64_t current_base_hash = 0;
  uint64_t current_mips_hash = 0;
  bool base_hashed = false;
  bool mips_hashed = false;
  if (base_outdated) {
    base_hashed = shared_memory().HashGuestPhysicalRange(base_addr, base_size,
                                                         current_base_hash);
    if (!base_hashed) {
      return false;
    }
  }
  if (mips_outdated) {
    mips_hashed = shared_memory().HashGuestPhysicalRange(mip_addr, mips_size,
                                                         current_mips_hash);
    if (!mips_hashed) {
      return false;
    }
  }

  auto global_lock = global_critical_region_.Acquire();
  const bool invalidated_during_hash =
      texture.gpu_invalidated_since_load() ||
      (base_outdated &&
       (texture.base_outdated(global_lock) ||
        shared_memory().DidGpuWriteRangeSince(base_addr, base_size,
                                              load_gpu_write_seq) ||
        shared_memory().IsAnyPageGpuWritten(base_addr, base_size))) ||
      (mips_outdated &&
       (texture.mips_outdated(global_lock) ||
        shared_memory().DidGpuWriteRangeSince(mip_addr, mips_size,
                                              load_gpu_write_seq) ||
        shared_memory().IsAnyPageGpuWritten(mip_addr, mips_size)));
  if (invalidated_during_hash) {
    return false;
  }

  const bool base_match =
      !base_outdated || current_base_hash == expected_base_hash;
  const bool mips_match =
      !mips_outdated || current_mips_hash == expected_mips_hash;
  if (base_match && mips_match) {
    texture.LogAction("Reused unchanged");
    return true;
  }

  if (precomputed_out) {
    precomputed_out->base_hash = current_base_hash;
    precomputed_out->mips_hash = current_mips_hash;
    precomputed_out->gpu_write_seq = seq_before_hash;
    precomputed_out->has_base = base_hashed;
    precomputed_out->has_mips = mips_hashed;
  }
  return false;
}

void TextureCache::RecordLoadedTextureHashes(
    Texture& texture, bool loaded_base, bool loaded_mips,
    const PrecomputedTextureHashes* precomputed) {
  if (!cvars::gpu_skip_unchanged_texture_reloads) {
    return;
  }
  const TextureKey& key = texture.key();
  if (key.scaled_resolve || texture.has_subresource_watches()) {
    return;
  }
  const uint32_t max_bytes = cvars::gpu_skip_unchanged_texture_max_bytes;
  if (!max_bytes || (!loaded_base && !loaded_mips)) {
    return;
  }

  const uint32_t base_addr = key.base_page << 12;
  const uint32_t base_size = texture.GetGuestBaseSize();
  const uint32_t mip_addr = key.mip_page << 12;
  const uint32_t mips_size = texture.GetGuestMipsSize();

  const uint64_t seq_snapshot =
      (precomputed && (precomputed->has_base || precomputed->has_mips))
          ? precomputed->gpu_write_seq
          : shared_memory().gpu_write_seq();

  bool set_base = false;
  bool clear_base = false;
  uint64_t base_hash = 0;
  bool any_gpu_written = false;
  if (loaded_base) {
    const bool base_gpu_written =
        base_size != 0u &&
        shared_memory().IsAnyPageGpuWritten(base_addr, base_size);
    if (base_size == 0u || base_size > max_bytes || base_gpu_written) {
      clear_base = true;
      any_gpu_written = any_gpu_written || base_gpu_written;
    } else if (precomputed && precomputed->has_base) {
      base_hash = precomputed->base_hash;
      set_base = true;
    } else if (shared_memory().HashGuestPhysicalRange(base_addr, base_size,
                                                      base_hash)) {
      set_base = true;
    } else {
      clear_base = true;
    }
  }

  bool set_mips = false;
  bool clear_mips = false;
  uint64_t mips_hash = 0;
  if (loaded_mips) {
    const bool mips_gpu_written =
        mips_size != 0u &&
        shared_memory().IsAnyPageGpuWritten(mip_addr, mips_size);
    if (mips_size == 0u || mips_size > max_bytes || mips_gpu_written) {
      clear_mips = true;
      any_gpu_written = any_gpu_written || mips_gpu_written;
    } else if (precomputed && precomputed->has_mips) {
      mips_hash = precomputed->mips_hash;
      set_mips = true;
    } else if (shared_memory().HashGuestPhysicalRange(mip_addr, mips_size,
                                                      mips_hash)) {
      set_mips = true;
    } else {
      clear_mips = true;
    }
  }

  auto global_lock = global_critical_region_.Acquire();
  if (set_base &&
      (texture.base_outdated(global_lock) ||
       shared_memory().DidGpuWriteRangeSince(base_addr, base_size,
                                             seq_snapshot) ||
       shared_memory().IsAnyPageGpuWritten(base_addr, base_size))) {
    set_base = false;
    clear_base = true;
  }
  if (set_mips &&
      (texture.mips_outdated(global_lock) ||
       shared_memory().DidGpuWriteRangeSince(mip_addr, mips_size,
                                             seq_snapshot) ||
       shared_memory().IsAnyPageGpuWritten(mip_addr, mips_size))) {
    set_mips = false;
    clear_mips = true;
  }
  if (clear_base || clear_mips) {
    texture.ClearLoadedHashes(global_lock, clear_base, clear_mips,
                              any_gpu_written);
  }
  const bool clear_gpu_invalidated =
      !any_gpu_written && !texture.base_outdated(global_lock) &&
      !texture.mips_outdated(global_lock) &&
      (!base_size ||
       !shared_memory().IsAnyPageGpuWritten(base_addr, base_size)) &&
      (!mips_size ||
       !shared_memory().IsAnyPageGpuWritten(mip_addr, mips_size));
  if (set_base || set_mips || clear_gpu_invalidated) {
    texture.SetLoadedHashes(global_lock, set_base, base_hash, set_mips,
                            mips_hash, seq_snapshot, clear_gpu_invalidated);
  }
}

void TextureCache::LoadTexturesData(Texture** textures, uint32_t n_textures) {
  assert_true(n_textures <= 64);
  if (n_textures < 2) {
    if (!n_textures) {
      return;
    } else {
      LoadTextureData(*textures[0]);
      return;
    }
  }

  // Lockless pre-check: count how many textures appear outdated.
  // If none appear outdated, skip the lock entirely.
  uint32_t likely_outdated = 0;
  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* current = textures[i];
    if (current->base_outdated_lockless() ||
        current->mips_outdated_lockless()) {
      ++likely_outdated;
    }
  }
  if (likely_outdated == 0) {
    // All textures appear up-to-date, skip lock acquisition
    return;
  }

  uint64_t index_base_outdated = 0;
  uint64_t index_mips_outdated = 0;
  uint32_t nkept = 0;
  {
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = 0; i < n_textures; ++i) {
      Texture* current = textures[i];

      auto base_outdated = current->base_outdated(global_lock);
      auto mips_outdated = current->mips_outdated(global_lock);
      current->SnapshotOutdatedSubresources(global_lock);

      index_base_outdated |= static_cast<uint64_t>(base_outdated) << i;
      index_mips_outdated |= static_cast<uint64_t>(mips_outdated) << i;
      if (!base_outdated && !mips_outdated) {
        textures[i] = nullptr;

      } else {
        nkept++;
      }
    }
  }

  if (nkept == 0) {
    return;
  }

  PrecomputedTextureHashes precomputed_hashes[64];
  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* p_texture = textures[i];
    if (!p_texture) {
      continue;
    }
    textures[i] = nullptr;
    Texture& texture = *p_texture;

    TextureKey texture_key = texture.key();
    const bool base_outdated = (index_base_outdated & (1ULL << i)) != 0;
    const bool mips_outdated = (index_mips_outdated & (1ULL << i)) != 0;
    // Implementation may load multiple blocks at once via accesses of up to 128
    // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
    // if the texture is small (especially if it's linear), the last blocks
    // won't be cut off (hosts may return 0, 0, 0, 0 for the whole
    // R32G32B32A32_UINT access for the non-16-aligned tail even if 1...15 bytes
    // are actually provided for it).

    // Request uploading of the texture data to the shared memory.
    // This is also necessary when resolution scaling is used - the texture
    // cache relies on shared memory for invalidation of both unscaled and
    // scaled textures. Plus a texture may be unscaled partially, when only a
    // portion of its pages is invalidated, in this case we'll need the texture
    // from the shared memory to load the unscaled parts.
    // TODO(Triang3l): Load unscaled parts.
    if (!RequestOutdatedTextureRanges(texture, base_outdated, mips_outdated)) {
      continue;
    }
    bool watched_in_reuse_attempt = false;
    if (!texture_key.scaled_resolve &&
        TryReuseUnchangedTexture(texture, base_outdated, mips_outdated,
                                 watched_in_reuse_attempt,
                                 &precomputed_hashes[i])) {
      continue;
    }
    if (texture_key.scaled_resolve) {
      // Make sure all the scaled resolve memory is resident and accessible from
      // the shader, including any possible padding that hasn't yet been touched
      // by an actual resolve, but is still included in the texture size, so the
      // GPU won't be trying to access unmapped memory.
      if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                              texture.GetGuestBaseSize(), 4)) {
        continue;
      }
      if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                              texture.GetGuestMipsSize(), 4)) {
        continue;
      }
    }

    // Actually load the texture data.
    if (!LoadTextureDataFromResidentMemoryImpl(texture, base_outdated,
                                               mips_outdated)) {
      if (watched_in_reuse_attempt) {
        auto global_lock = global_critical_region_.Acquire();
        texture.MarkOutdated(global_lock, base_outdated, mips_outdated);
      }
      continue;
    }

    // reque for makeuptodatandwatch
    textures[i] = &texture;
  }
  {
    auto crit = global_critical_region_.Acquire();

    for (uint32_t i = 0; i < n_textures; ++i) {
      auto texture = textures[i];
      if (!texture) {
        continue;
      }
      // Mark the ranges as uploaded and watch them. This is needed for scaled
      // resolves as well to detect when the CPU wants to reuse the memory for a
      // regular texture or a vertex buffer, and thus the scaled resolve version
      // is not up to date anymore.
      if (!texture->MakeUpToDateAndWatch(crit)) {
        textures[i] = nullptr;
        continue;
      }

      texture->LogAction("Loaded");
    }
  }
  if (cvars::gpu_skip_unchanged_texture_reloads) {
    for (uint32_t i = 0; i < n_textures; ++i) {
      auto texture = textures[i];
      if (!texture) {
        continue;
      }
      RecordLoadedTextureHashes(
          *texture, (index_base_outdated & (1ULL << i)) != 0,
          (index_mips_outdated & (1ULL << i)) != 0, &precomputed_hashes[i]);
    }
  }
}
bool TextureCache::RequestOutdatedTextureRanges(Texture& texture,
                                                bool base_outdated,
                                                bool mips_outdated) {
  if (texture.has_subresource_watches()) {
    for (uint64_t bits = texture.loading_subresources(); bits;
         bits &= bits - 1) {
      uint32_t start, length;
      texture.GetSubresourceRange(xe::tzcnt(bits), start, length);
      if (length && !shared_memory().RequestRange(
                        start, xe::align(length, UINT32_C(16)))) {
        return false;
      }
    }
    return true;
  }
  const TextureKey& texture_key = texture.key();
  if (base_outdated &&
      !shared_memory().RequestRange(
          texture_key.base_page << 12,
          xe::align(texture.GetGuestBaseSize(), UINT32_C(16)))) {
    return false;
  }
  if (mips_outdated &&
      !shared_memory().RequestRange(
          texture_key.mip_page << 12,
          xe::align(texture.GetGuestMipsSize(), UINT32_C(16)))) {
    return false;
  }
  return true;
}

bool TextureCache::LoadTextureData(Texture& texture) {
  // Lockless pre-check: if texture appears up-to-date, skip the lock.
  // This is safe because worst case is a false positive (we acquire lock
  // unnecessarily), never a false negative.
  if (!texture.base_outdated_lockless() && !texture.mips_outdated_lockless()) {
    return true;
  }

  // Check what needs to be uploaded.
  bool base_outdated, mips_outdated;
  {
    auto global_lock = global_critical_region_.Acquire();
    base_outdated = texture.base_outdated(global_lock);
    mips_outdated = texture.mips_outdated(global_lock);
    texture.SnapshotOutdatedSubresources(global_lock);
  }
  if (!base_outdated && !mips_outdated) {
    return true;
  }

  TextureKey texture_key = texture.key();

  // Implementation may load multiple blocks at once via accesses of up to 128
  // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
  // if the texture is small (especially if it's linear), the last blocks won't
  // be cut off (hosts may return 0, 0, 0, 0 for the whole R32G32B32A32_UINT
  // access for the non-16-aligned tail even if 1...15 bytes are actually
  // provided for it).

  // Request uploading of the texture data to the shared memory.
  // This is also necessary when resolution scaling is used - the texture cache
  // relies on shared memory for invalidation of both unscaled and scaled
  // textures. Plus a texture may be unscaled partially, when only a portion of
  // its pages is invalidated, in this case we'll need the texture from the
  // shared memory to load the unscaled parts.
  // TODO(Triang3l): Load unscaled parts.
  if (!RequestOutdatedTextureRanges(texture, base_outdated, mips_outdated)) {
    return false;
  }
  bool watched_in_reuse_attempt = false;
  PrecomputedTextureHashes precomputed_hashes{};
  if (!texture_key.scaled_resolve &&
      TryReuseUnchangedTexture(texture, base_outdated, mips_outdated,
                               watched_in_reuse_attempt, &precomputed_hashes)) {
    return true;
  }
  if (texture_key.scaled_resolve) {
    // Make sure all the scaled resolve memory is resident and accessible from
    // the shader, including any possible padding that hasn't yet been touched
    // by an actual resolve, but is still included in the texture size, so the
    // GPU won't be trying to access unmapped memory.
    if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                            texture.GetGuestBaseSize(), 4)) {
      return false;
    }
    if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                            texture.GetGuestMipsSize(), 4)) {
      return false;
    }
  }

  // Actually load the texture data.
  if (!LoadTextureDataFromResidentMemoryImpl(texture, base_outdated,
                                             mips_outdated)) {
    if (watched_in_reuse_attempt) {
      auto global_lock = global_critical_region_.Acquire();
      texture.MarkOutdated(global_lock, base_outdated, mips_outdated);
    }
    return false;
  }

  // Mark the ranges as uploaded and watch them. This is needed for scaled
  // resolves as well to detect when the CPU wants to reuse the memory for a
  // regular texture or a vertex buffer, and thus the scaled resolve version is
  // not up to date anymore.
  if (!texture.MakeUpToDateAndWatch(global_critical_region_.Acquire())) {
    return false;
  }

  RecordLoadedTextureHashes(texture, base_outdated, mips_outdated,
                            &precomputed_hashes);

  texture.LogAction("Loaded");

  return true;
}

void TextureCache::BindingInfoFromFetchConstant(
    const xenos::xe_gpu_texture_fetch_t& fetch, TextureKey& key_out,
    uint8_t* swizzled_signs_out) {
  // Reset the key and the signedness.
  key_out.MakeInvalid();
  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out =
        uint8_t(xenos::TextureSign::kUnsigned) * uint8_t(0b01010101);
  }

  switch (fetch.type) {
    case xenos::FetchConstantType::kTexture:
      break;
    case xenos::FetchConstantType::kInvalidTexture:
      if (cvars::gpu_allow_invalid_fetch_constants) {
        break;
      }
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "has \"invalid\" type! This is incorrect behavior, but you can try "
          "bypassing this by launching Xenia with "
          "--gpu_allow_invalid_fetch_constants=true.",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
    default:
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "is completely invalid!",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
  }

  uint32_t width_minus_1, height_minus_1, depth_or_array_size_minus_1;
  uint32_t base_page, mip_page, mip_max_level;
  texture_util::GetSubresourcesFromFetchConstant(
      fetch, &width_minus_1, &height_minus_1, &depth_or_array_size_minus_1,
      &base_page, &mip_page, nullptr, &mip_max_level);
  if (base_page == 0 && mip_page == 0) {
    // No texture data at all.
    return;
  }
  uint32_t pitch = fetch.pitch;
  if (fetch.dimension == xenos::DataDimension::k1D) {
    bool is_invalid_1d = false;
    // Handle wide 1D textures (> 8192 wide) by mapping them to a 2D grid.
    // The shader will convert 1D coordinates to 2D using the original width
    // from the fetch constant.
    if (width_minus_1 >= xenos::kTexture2DCubeMaxWidthHeight) {
      uint32_t total_width = width_minus_1 + 1;
      uint32_t row_width = xenos::kTexture2DCubeMaxWidthHeight;
      uint32_t num_rows = (total_width + row_width - 1) / row_width;
      num_rows = std::min(num_rows, xenos::kTexture1DWideMaxRows);
      width_minus_1 = row_width - 1;
      height_minus_1 = num_rows - 1;
      // Disable mipmaps for wide 1D textures. The shader's coordinate remapping
      // assumes base-level dimensions (num_rows), but at mip level N, the 2D
      // texture becomes (8192 >> N) x (num_rows >> N), which breaks the mapping
      // when num_rows >> N becomes 1 while the shader still expects multiple
      // rows. Mipmaps are rarely used with 1D lookup textures anyway.
      mip_max_level = 0;
      // The guest pitch is meaningless for a texture the guest believes is 1D
      // (the 9 bit field couldn't even express the line width).
      pitch = xenos::kTexture2DCubeMaxWidthHeight >> 5;
    }
    assert_false(fetch.tiled);
    if (fetch.tiled) {
      XELOGE(
          "1D texture has tiling enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    assert_false(fetch.packed_mips);
    if (fetch.packed_mips) {
      XELOGE(
          "1D texture has packed mips enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    if (is_invalid_1d) {
      return;
    }
  }

  xenos::TextureFormat format = GetBaseFormat(fetch.format);

  key_out.base_page = base_page;
  key_out.mip_page = mip_page;
  key_out.dimension = fetch.dimension;
  key_out.width_minus_1 = width_minus_1;
  key_out.height_minus_1 = height_minus_1;
  key_out.depth_or_array_size_minus_1 = depth_or_array_size_minus_1;
  key_out.pitch = pitch;
  key_out.mip_max_level = mip_max_level;
  key_out.tiled = fetch.tiled;
  // With the base level alone and the packed mip tail below it (both sides
  // over 16 texels), packing changes nothing that is loaded, so the key is the
  // unpacked one - a game binding the same memory both ways (Forza Horizon
  // does with a 1280x720 surface) then shares one texture instead of loading
  // it twice.
  key_out.packed_mips =
      fetch.packed_mips &&
      (mip_max_level != 0 ||
       texture_util::GetPackedMipLevel(width_minus_1 + 1,
                                       height_minus_1 + 1) == 0);
  key_out.format = format;
  key_out.endianness = fetch.endianness;

  key_out.is_valid = 1;

  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out = texture_util::SwizzleSigns(fetch);
  }
}

void TextureCache::ResetTextureBindings(bool from_destructor) {
  uint32_t bindings_reset = 0;
  for (size_t i = 0; i < texture_bindings_.size(); ++i) {
    TextureBinding& binding = texture_bindings_[i];
    if (!binding.key.is_valid) {
      continue;
    }
    binding.Reset();
    bindings_reset |= UINT32_C(1) << i;
  }
  // Clear in-sync bits for all slots, including invalid-key ones: a slot
  // whose fetch constant was last seen producing an invalid key must still be
  // re-derived after a reset (e.g. trace playback restoring registers behind
  // WriteRegister's back), and with same-value fetch-constant writes no
  // longer dirtying bindings, this is the reset path's responsibility.
  texture_bindings_in_sync_ = 0;
  if (!from_destructor && bindings_reset) {
    UpdateTextureBindingsImpl(bindings_reset);
  }
}

void TextureCache::UpdateTexturesTotalHostMemoryUsage(uint64_t add,
                                                      uint64_t subtract) {
  textures_total_host_memory_usage_ =
      textures_total_host_memory_usage_ - subtract + add;
  COUNT_profile_set("gpu/texture_cache/total_host_memory_usage_mb",
                    uint32_t((textures_total_host_memory_usage_ +
                              ((UINT32_C(1) << 20) - 1)) >>
                             20));
}

bool TextureCache::IsRangeScaledResolved(uint32_t start_unscaled,
                                         uint32_t length_unscaled) {
  if (!IsDrawResolutionScaled()) {
    return false;
  }

  start_unscaled = std::min(start_unscaled, SharedMemory::kBufferSize);
  length_unscaled =
      std::min(length_unscaled, SharedMemory::kBufferSize - start_unscaled);
  if (!length_unscaled) {
    return false;
  }

  // Two-level check for faster rejection since resolve targets are usually
  // placed in relatively small and localized memory portions (confirmed by
  // testing - pretty much all times the deeper level was entered, the texture
  // was a resolve target).
  uint32_t page_first = start_unscaled >> 12;
  uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
  uint32_t block_first = page_first >> 5;
  uint32_t block_last = page_last >> 5;
  uint32_t l2_block_first = block_first >> 6;
  uint32_t l2_block_last = block_last >> 6;
  auto global_lock = global_critical_region_.Acquire();
  for (uint32_t i = l2_block_first; i <= l2_block_last; ++i) {
    uint64_t l2_block = scaled_resolve_pages_l2_[i];
    if (i == l2_block_first) {
      l2_block &= ~((UINT64_C(1) << (block_first & 63)) - 1);
    }
    if (i == l2_block_last && (block_last & 63) != 63) {
      l2_block &= (UINT64_C(1) << ((block_last & 63) + 1)) - 1;
    }
    uint32_t block_relative_index;
    while (xe::bit_scan_forward(l2_block, &block_relative_index)) {
      l2_block &= ~(UINT64_C(1) << block_relative_index);
      uint32_t block_index = (i << 6) + block_relative_index;
      uint32_t check_bits = UINT32_MAX;
      if (block_index == block_first) {
        check_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (block_index == block_last && (page_last & 31) != 31) {
        check_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (scaled_resolve_pages_[block_index] & check_bits) {
        return true;
      }
    }
  }
  return false;
}

void TextureCache::ScaledResolveGlobalWatchCallbackThunk(
    const global_unique_lock_type& global_lock, void* context,
    uint32_t address_first, uint32_t address_last, bool invalidated_by_gpu) {
  TextureCache* texture_cache = reinterpret_cast<TextureCache*>(context);
  texture_cache->ScaledResolveGlobalWatchCallback(
      global_lock, address_first, address_last, invalidated_by_gpu);
}

void TextureCache::ScaledResolveGlobalWatchCallback(
    const global_unique_lock_type& global_lock, uint32_t address_first,
    uint32_t address_last, bool invalidated_by_gpu) {
  assert_true(IsDrawResolutionScaled());
  if (invalidated_by_gpu) {
    // Resolves themselves do exactly the opposite of what this should do.
    return;
  }
  // Mark scaled resolve ranges as non-scaled. Textures themselves will be
  // invalidated by their shared memory watches.
  uint32_t resolve_page_first = address_first >> 12;
  uint32_t resolve_page_last = address_last >> 12;
  uint32_t resolve_block_first = resolve_page_first >> 5;
  uint32_t resolve_block_last = resolve_page_last >> 5;
  uint32_t resolve_l2_block_first = resolve_block_first >> 6;
  uint32_t resolve_l2_block_last = resolve_block_last >> 6;
  for (uint32_t i = resolve_l2_block_first; i <= resolve_l2_block_last; ++i) {
    uint64_t resolve_l2_block = scaled_resolve_pages_l2_[i];
    // Pre-mask to only process blocks within the write range.
    if (i == resolve_l2_block_first) {
      resolve_l2_block &= ~((UINT64_C(1) << (resolve_block_first & 63)) - 1);
    }
    if (i == resolve_l2_block_last && (resolve_block_last & 63) != 63) {
      resolve_l2_block &= (UINT64_C(1) << ((resolve_block_last & 63) + 1)) - 1;
    }
    uint32_t resolve_block_relative_index;
    while (
        xe::bit_scan_forward(resolve_l2_block, &resolve_block_relative_index)) {
      resolve_l2_block &= ~(UINT64_C(1) << resolve_block_relative_index);
      uint32_t resolve_block_index = (i << 6) + resolve_block_relative_index;
      uint32_t resolve_keep_bits = 0;
      if (resolve_block_index == resolve_block_first) {
        resolve_keep_bits |= (UINT32_C(1) << (resolve_page_first & 31)) - 1;
      }
      if (resolve_block_index == resolve_block_last &&
          (resolve_page_last & 31) != 31) {
        resolve_keep_bits |=
            ~((UINT32_C(1) << ((resolve_page_last & 31) + 1)) - 1);
      }
      scaled_resolve_pages_[resolve_block_index] &= resolve_keep_bits;
      if (scaled_resolve_pages_[resolve_block_index] == 0) {
        scaled_resolve_pages_l2_[i] &=
            ~(UINT64_C(1) << resolve_block_relative_index);
      }
    }
  }
}

}  // namespace gpu
}  // namespace xe
