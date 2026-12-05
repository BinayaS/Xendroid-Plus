// SPDX-License-Identifier: BSD-3-Clause
// Unit & TSan concurrency stress tests for Fix Set B (RCA #463):
// - Per-DWORD atomic CAS (AtomicUpdateXmaDword / AtomicLoadXmaDword /
//   AtomicStoreXmaDword) matching XMA_CONTEXT_DATA big-endian layout
// - StoreXmaContextMergedAtomic preserving guest-owned DWORD 9
//   (output_buffer_read_offset) and untouched fields
// - Ring-full race on output_buffer_valid (DWORD 1 bit 31) with Dekker DWORD 9
//   re-check
// - 100k-iteration multi-thread TSan stress across 2 guest threads + 1 decoder
//   thread (zero lost updates, zero monotonic regressions, zero races)
// - XmaKickHandshake acq_rel BeginKick -> acquire ConsumeKick -> release
//   CompleteConsumedKick -> acquire WaitForKick visibility ordering
// - XmaContextNew parser & lifecycle helpers: split-frame tail buffer switch,
//   offset 0 resolution, EA XMA1 ends_on_packet_end, Consume() ring-space
//   clamping, and source contracts for Release()/ClearLocked()/xboxkrnl shims.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenia/apu/xma_context_atomic.h"

namespace {

#define XMA_TEST_CHECK(cond)                                                 \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "xma_context_concurrency_test FAILED (%s:%d): %s\n", \
                   __FILE__, __LINE__, #cond);                               \
      std::abort();                                                          \
    }                                                                        \
  } while (false)

namespace fs = std::filesystem;
using namespace xe::apu;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  XMA_TEST_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ExtractFunctionBody(const std::string& text,
                                const std::string& signature_anchor) {
  const size_t pos = text.find(signature_anchor);
  XMA_TEST_CHECK(pos != std::string::npos);
  const size_t open = text.find('{', pos);
  XMA_TEST_CHECK(open != std::string::npos);
  int depth = 0;
  for (size_t i = open; i < text.size(); ++i) {
    if (text[i] == '{') {
      ++depth;
    } else if (text[i] == '}') {
      if (--depth == 0) {
        return text.substr(open, i - open + 1);
      }
    }
  }
  XMA_TEST_CHECK(false);
  return {};
}

// Mirror of xe::apu::XMA_CONTEXT_DATA bitfields to verify every constant mask
// and shift in xma_context_atomic.h matches the struct layout bit-for-bit.
struct MirrorXmaContextData {
  // DWORD 0
  uint32_t input_buffer_0_packet_count : 12;
  uint32_t loop_count : 8;
  uint32_t input_buffer_0_valid : 1;
  uint32_t input_buffer_1_valid : 1;
  uint32_t output_buffer_block_count : 5;
  uint32_t output_buffer_write_offset : 5;
  // DWORD 1
  uint32_t input_buffer_1_packet_count : 12;
  uint32_t loop_subframe_end : 2;
  uint32_t unk_dword_1_a : 3;
  uint32_t loop_subframe_skip : 3;
  uint32_t subframe_decode_count : 4;
  uint32_t decode_subframe : 3;
  uint32_t sample_rate : 2;
  uint32_t is_stereo : 1;
  uint32_t unk_dword_1_c : 1;
  uint32_t output_buffer_valid : 1;
  // DWORD 2
  uint32_t input_buffer_read_offset : 26;
  uint32_t error_status : 5;
  uint32_t error_set : 1;
  // DWORD 3
  uint32_t loop_start : 26;
  uint32_t parser_error_status : 5;
  uint32_t parser_error_set : 1;
  // DWORD 4
  uint32_t loop_end : 26;
  uint32_t packet_metadata : 5;
  uint32_t current_buffer : 1;
  // DWORD 5..8
  uint32_t input_buffer_0_ptr;
  uint32_t input_buffer_1_ptr;
  uint32_t output_buffer_ptr;
  uint32_t work_buffer_ptr;
  // DWORD 9
  uint32_t output_buffer_read_offset : 5;
  uint32_t reserved_9 : 25;
  uint32_t stop_when_done : 1;
  uint32_t interrupt_when_done : 1;
  // DWORD 10..15
  uint32_t unk_dwords_10_15[6];
};
static_assert(sizeof(MirrorXmaContextData) == 64);

void EncodePacketHeader(uint8_t* packet, uint32_t frame_offset_bits,
                        uint8_t skip_count, uint8_t frame_count = 1,
                        uint8_t metadata = 1) {
  std::memset(packet, 0, kXmaAtomicBytesPerPacket);
  XMA_TEST_CHECK(frame_offset_bits >= kXmaAtomicBitsPerPacketHeader);
  const uint32_t val = frame_offset_bits - kXmaAtomicBitsPerPacketHeader;
  XMA_TEST_CHECK(val <= 0x7FFFu);
  packet[0] = static_cast<uint8_t>(((frame_count & 0x3Fu) << 2) |
                                   ((val >> 13) & 0x3u));
  packet[1] = static_cast<uint8_t>((val >> 5) & 0xFFu);
  packet[2] = static_cast<uint8_t>(((val & 0x1Fu) << 3) | (metadata & 0x7u));
  packet[3] = skip_count;
}

void TestBitfieldMasksMatchStructLayout() {
  MirrorXmaContextData m{};
  m.input_buffer_0_packet_count = 0xABCu;
  m.loop_count = 0x5Au;
  m.input_buffer_0_valid = 1u;
  m.input_buffer_1_valid = 0u;
  m.output_buffer_block_count = 19u;
  m.output_buffer_write_offset = 27u;

  m.input_buffer_1_packet_count = 0x345u;
  m.loop_subframe_end = 2u;
  m.loop_subframe_skip = 5u;
  m.subframe_decode_count = 4u;
  m.decode_subframe = 3u;
  m.sample_rate = 3u;
  m.is_stereo = 1u;
  m.output_buffer_valid = 1u;

  m.input_buffer_read_offset = 0x0123456u;
  m.error_status = 9u;
  m.error_set = 1u;

  m.loop_start = 0x0234567u;
  m.parser_error_status = 4u;
  m.parser_error_set = 1u;

  m.loop_end = 0x0345678u;
  m.packet_metadata = 17u;
  m.current_buffer = 1u;

  m.input_buffer_0_ptr = 0x10002000u;
  m.input_buffer_1_ptr = 0x10004000u;
  m.output_buffer_ptr = 0x10008000u;
  m.work_buffer_ptr = 0x1000C000u;

  m.output_buffer_read_offset = 23u;
  m.stop_when_done = 1u;
  m.interrupt_when_done = 1u;

  uint32_t expected_host[16] = {};
  std::memcpy(expected_host, &m, sizeof(expected_host));

  alignas(64) uint8_t guest_mem[64] = {};
  AtomicStoreXmaContextDwords(guest_mem, expected_host);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0InputBuffer0PacketCountMask) >>
                     kXmaDword0InputBuffer0PacketCountShift ==
                 0xABCu);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) & kXmaDword0LoopCountMask) >>
                     kXmaDword0LoopCountShift ==
                 0x5Au);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0InputBuffer0ValidMask) >>
                     kXmaDword0InputBuffer0ValidShift ==
                 1u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0InputBuffer1ValidMask) >>
                     kXmaDword0InputBuffer1ValidShift ==
                 0u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0OutputBufferBlockCountMask) >>
                     kXmaDword0OutputBufferBlockCountShift ==
                 19u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0OutputBufferWriteOffsetMask) >>
                     kXmaDword0OutputBufferWriteOffsetShift ==
                 27u);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1InputBuffer1PacketCountMask) >>
                     kXmaDword1InputBuffer1PacketCountShift ==
                 0x345u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1LoopSubframeEndMask) >>
                     kXmaDword1LoopSubframeEndShift ==
                 2u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1LoopSubframeSkipMask) >>
                     kXmaDword1LoopSubframeSkipShift ==
                 5u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1SubframeDecodeCountMask) >>
                     kXmaDword1SubframeDecodeCountShift ==
                 4u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1DecodeSubframeMask) >>
                     kXmaDword1DecodeSubframeShift ==
                 3u);
  XMA_TEST_CHECK(
      (AtomicLoadXmaDword(guest_mem, 1) & kXmaDword1SampleRateMask) >>
          kXmaDword1SampleRateShift ==
      3u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) & kXmaDword1IsStereoMask) >>
                     kXmaDword1IsStereoShift ==
                 1u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1OutputBufferValidMask) >>
                     kXmaDword1OutputBufferValidShift ==
                 1u);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 2) &
                  kXmaDword2InputBufferReadOffsetMask) >>
                     kXmaDword2InputBufferReadOffsetShift ==
                 0x0123456u);
  XMA_TEST_CHECK(
      (AtomicLoadXmaDword(guest_mem, 2) & kXmaDword2ErrorStatusMask) >>
          kXmaDword2ErrorStatusShift ==
      9u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 2) & kXmaDword2ErrorSetMask) >>
                     kXmaDword2ErrorSetShift ==
                 1u);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 3) & kXmaDword3LoopStartMask) >>
                     kXmaDword3LoopStartShift ==
                 0x0234567u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 3) &
                  kXmaDword3ParserErrorStatusMask) >>
                     kXmaDword3ParserErrorStatusShift ==
                 4u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 3) &
                  kXmaDword3ParserErrorSetMask) >>
                     kXmaDword3ParserErrorSetShift ==
                 1u);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 4) & kXmaDword4LoopEndMask) >>
                     kXmaDword4LoopEndShift ==
                 0x0345678u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 4) &
                  kXmaDword4PacketMetadataMask) >>
                     kXmaDword4PacketMetadataShift ==
                 17u);
  XMA_TEST_CHECK(
      (AtomicLoadXmaDword(guest_mem, 4) & kXmaDword4CurrentBufferMask) >>
          kXmaDword4CurrentBufferShift ==
      1u);

  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordInputBuffer0Ptr) ==
                 0x10002000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordInputBuffer1Ptr) ==
                 0x10004000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordOutputBufferPtr) ==
                 0x10008000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordWorkBufferPtr) ==
                 0x1000C000u);

  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 9) &
                  kXmaDword9OutputBufferReadOffsetMask) >>
                     kXmaDword9OutputBufferReadOffsetShift ==
                 23u);
  XMA_TEST_CHECK(
      (AtomicLoadXmaDword(guest_mem, 9) & kXmaDword9StopWhenDoneMask) >>
          kXmaDword9StopWhenDoneShift ==
      1u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 9) &
                  kXmaDword9InterruptWhenDoneMask) >>
                     kXmaDword9InterruptWhenDoneShift ==
                 1u);
}

// Reproduces the exact RCA #463 Class I #1 failure: guest advances DWORD 9
// (output_buffer_read_offset R0 -> R1) while Work() executes; StoreContextMerged
// must NEVER overwrite DWORD 9 or unmodified fields.
void TestStoreContextMergedPreservesDword9AndUntouchedFields() {
  alignas(64) uint8_t guest_mem[64] = {};
  MirrorXmaContextData init{};
  init.input_buffer_0_packet_count = 4;
  init.input_buffer_0_valid = 1;
  init.input_buffer_1_valid = 0;
  init.output_buffer_block_count = 16;
  init.output_buffer_write_offset = 4;
  init.output_buffer_valid = 1;
  init.decode_subframe = 1;
  init.input_buffer_read_offset = 64;
  init.output_buffer_read_offset = 3;  // R0
  init.stop_when_done = 1;
  init.interrupt_when_done = 1;

  uint32_t initial_words[16] = {};
  std::memcpy(initial_words, &init, sizeof(initial_words));
  AtomicStoreXmaContextDwords(guest_mem, initial_words);

  // Guest concurrently advances DWORD 9 (R0=3 -> R1=11), refills buffer 1, and
  // updates loop_start/loop_end while Work() is decoding.
  AtomicUpdateXmaDword(guest_mem, 9, kXmaDword9OutputBufferReadOffsetMask, 11u);
  AtomicUpdateXmaDword(guest_mem, 0, kXmaDword0InputBuffer1ValidMask,
                       kXmaDword0InputBuffer1ValidMask);
  AtomicUpdateXmaDword(guest_mem, 3, kXmaDword3LoopStartMask, 512u);
  AtomicUpdateXmaDword(guest_mem, 4, kXmaDword4LoopEndMask, 2048u);

  // Decoder finishes Work(): consumes buffer 0, advances write_offset 4->8,
  // advances input_buffer_read_offset 64->32, flips current_buffer 0->1.
  MirrorXmaContextData after = init;
  after.input_buffer_0_valid = 0;
  after.output_buffer_write_offset = 8;
  after.decode_subframe = 2;
  after.input_buffer_read_offset = 32;
  after.current_buffer = 1;
  uint32_t after_words[16] = {};
  std::memcpy(after_words, &after, sizeof(after_words));

  StoreXmaContextMergedAtomic(after_words, initial_words, guest_mem);

  const uint32_t d0 = AtomicLoadXmaDword(guest_mem, 0);
  const uint32_t d1 = AtomicLoadXmaDword(guest_mem, 1);
  const uint32_t d2 = AtomicLoadXmaDword(guest_mem, 2);
  const uint32_t d3 = AtomicLoadXmaDword(guest_mem, 3);
  const uint32_t d4 = AtomicLoadXmaDword(guest_mem, 4);
  const uint32_t d9 = AtomicLoadXmaDword(guest_mem, 9);

  // DWORD 9 must still be R1=11 with flags intact (never rewound to R0=3).
  XMA_TEST_CHECK((d9 & kXmaDword9OutputBufferReadOffsetMask) == 11u);
  XMA_TEST_CHECK((d9 & kXmaDword9StopWhenDoneMask) != 0);
  XMA_TEST_CHECK((d9 & kXmaDword9InterruptWhenDoneMask) != 0);
  // Concurrent guest buffer 1 valid (0->1) preserved, buffer 0 valid (1->0)
  // cleared, write_offset updated to 8.
  XMA_TEST_CHECK((d0 & kXmaDword0InputBuffer0ValidMask) == 0);
  XMA_TEST_CHECK((d0 & kXmaDword0InputBuffer1ValidMask) != 0);
  XMA_TEST_CHECK((d0 & kXmaDword0OutputBufferWriteOffsetMask) >>
                     kXmaDword0OutputBufferWriteOffsetShift ==
                 8u);
  XMA_TEST_CHECK((d1 & kXmaDword1DecodeSubframeMask) >>
                     kXmaDword1DecodeSubframeShift ==
                 2u);
  XMA_TEST_CHECK((d1 & kXmaDword1OutputBufferValidMask) != 0);
  XMA_TEST_CHECK((d2 & kXmaDword2InputBufferReadOffsetMask) == 32u);
  XMA_TEST_CHECK((d3 & kXmaDword3LoopStartMask) == 512u);
  XMA_TEST_CHECK((d4 & kXmaDword4LoopEndMask) == 2048u);
  XMA_TEST_CHECK((d4 & kXmaDword4CurrentBufferMask) != 0);

  // Early bailout test: Work() only sets error_status/error_set in DWORD 2 and
  // does NOT modify input_buffer_read_offset; concurrent guest seek in DWORD 2
  // must survive untouched!
  AtomicLoadXmaContextDwords(guest_mem, initial_words);
  AtomicUpdateXmaDword(guest_mem, 2, kXmaDword2InputBufferReadOffsetMask, 777u);
  std::memcpy(after_words, initial_words, sizeof(after_words));
  after_words[2] |= (2u << kXmaDword2ErrorStatusShift) | kXmaDword2ErrorSetMask;
  StoreXmaContextMergedAtomic(after_words, initial_words, guest_mem);
  const uint32_t d2_after = AtomicLoadXmaDword(guest_mem, 2);
  XMA_TEST_CHECK((d2_after & kXmaDword2InputBufferReadOffsetMask) == 777u);
  XMA_TEST_CHECK((d2_after & kXmaDword2ErrorStatusMask) >>
                     kXmaDword2ErrorStatusShift ==
                 2u);
  XMA_TEST_CHECK((d2_after & kXmaDword2ErrorSetMask) != 0);
}

// Reproduces the ring-full race on output_buffer_valid (DWORD 1 bit 31).
void TestRingFullRaceOutputBufferValid() {
  alignas(64) uint8_t guest_mem[64] = {};
  MirrorXmaContextData init{};
  init.output_buffer_block_count = 16;
  init.output_buffer_write_offset = 12;
  init.output_buffer_read_offset = 4;  // R0
  init.output_buffer_valid = 1;

  uint32_t initial_words[16] = {};
  std::memcpy(initial_words, &init, sizeof(initial_words));
  AtomicStoreXmaContextDwords(guest_mem, initial_words);

  // Case 1: Guest drained ring (R0=4 -> R1=9) and set output_buffer_valid=1
  // before StoreContextMerged runs. Work() thought ring became full (write=4,
  // valid=0). Merge must preserve valid=1 and read_offset=9!
  AtomicUpdateXmaDword(guest_mem, 9, kXmaDword9OutputBufferReadOffsetMask, 9u);
  AtomicUpdateXmaDword(guest_mem, 1, kXmaDword1OutputBufferValidMask,
                       kXmaDword1OutputBufferValidMask);

  MirrorXmaContextData after = init;
  after.output_buffer_write_offset = 4;
  after.output_buffer_valid = 0;
  uint32_t after_words[16] = {};
  std::memcpy(after_words, &after, sizeof(after_words));

  StoreXmaContextMergedAtomic(after_words, initial_words, guest_mem);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1OutputBufferValidMask) != 0);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 9) &
                  kXmaDword9OutputBufferReadOffsetMask) == 9u);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 0) &
                  kXmaDword0OutputBufferWriteOffsetMask) >>
                     kXmaDword0OutputBufferWriteOffsetShift ==
                 4u);

  // Case 2: Guest did NOT drain ring (DWORD 9 still R0=4). Clearing valid=0
  // must take effect!
  AtomicStoreXmaContextDwords(guest_mem, initial_words);
  StoreXmaContextMergedAtomic(after_words, initial_words, guest_mem);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                  kXmaDword1OutputBufferValidMask) == 0);
  XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 9) &
                  kXmaDword9OutputBufferReadOffsetMask) == 4u);

  // Case 3: Concurrent TSan Dekker race stress (20k rounds) — guest advances
  // read_offset + sets output_buffer_valid=1 in parallel with decoder clearing
  // output_buffer_valid=0. Whenever read_offset moved, output_buffer_valid MUST
  // end up 1 after both threads finish the round.
  constexpr int kRounds = 20000;
  std::atomic<int> round_start{0};
  std::atomic<int> guest_done{0};
  std::atomic<bool> stop{false};

  std::thread guest_thread([&]() {
    int last = 0;
    while (true) {
      int r = round_start.load(std::memory_order_acquire);
      while (r == last) {
        if (stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
        r = round_start.load(std::memory_order_acquire);
      }
      last = r;
      const uint32_t next_read = static_cast<uint32_t>((r + 5) & 0x1Fu);
      AtomicUpdateXmaDword(guest_mem, 9, kXmaDword9OutputBufferReadOffsetMask,
                           next_read, std::memory_order_seq_cst);
      AtomicUpdateXmaDword(guest_mem, 1, kXmaDword1OutputBufferValidMask,
                           kXmaDword1OutputBufferValidMask,
                           std::memory_order_seq_cst);
      guest_done.store(r, std::memory_order_release);
    }
  });

  for (int r = 1; r <= kRounds; ++r) {
    const uint32_t cur_read = static_cast<uint32_t>(r & 0x1Fu);
    MirrorXmaContextData snap = init;
    snap.output_buffer_read_offset = cur_read;
    snap.output_buffer_valid = 1;
    std::memcpy(initial_words, &snap, sizeof(initial_words));
    AtomicStoreXmaContextDwords(guest_mem, initial_words);

    MirrorXmaContextData dec = snap;
    dec.output_buffer_write_offset = cur_read;
    dec.output_buffer_valid = 0;
    std::memcpy(after_words, &dec, sizeof(after_words));

    round_start.store(r, std::memory_order_release);
    StoreXmaContextMergedAtomic(after_words, initial_words, guest_mem);
    while (guest_done.load(std::memory_order_acquire) != r) {
      std::this_thread::yield();
    }
    const uint32_t expected_read = static_cast<uint32_t>((r + 5) & 0x1Fu);
    XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 9) &
                    kXmaDword9OutputBufferReadOffsetMask) == expected_read);
    XMA_TEST_CHECK((AtomicLoadXmaDword(guest_mem, 1) &
                    kXmaDword1OutputBufferValidMask) != 0);
  }
  stop.store(true, std::memory_order_release);
  guest_thread.join();
}

// 100k-iteration TSan stress test: 2 guest threads + 1 decoder thread racing on
// all DWORDs simultaneously via per-DWORD CAS.
void TestPerDwordCasStress100k() {
  constexpr uint32_t kIters = 100000;
  alignas(64) uint8_t guest_mem[64] = {};

  MirrorXmaContextData init{};
  init.input_buffer_0_packet_count = 0x555u;
  init.output_buffer_block_count = 24u;
  init.output_buffer_write_offset = 0u;
  init.input_buffer_1_packet_count = 0x2AAu;
  init.subframe_decode_count = 4u;
  init.sample_rate = 3u;
  init.is_stereo = 1u;
  init.output_buffer_valid = 1u;
  init.input_buffer_0_ptr = 0x20001000u;
  init.input_buffer_1_ptr = 0x20002000u;
  init.output_buffer_ptr = 0x20004000u;
  init.work_buffer_ptr = 0x20008000u;
  init.output_buffer_read_offset = 0u;
  init.stop_when_done = 1u;
  init.interrupt_when_done = 1u;

  uint32_t init_words[16] = {};
  std::memcpy(init_words, &init, sizeof(init_words));
  AtomicStoreXmaContextDwords(guest_mem, init_words);

  std::atomic<bool> start{false};

  // Guest thread 1: advances output_buffer_read_offset (DWORD 9) and sets
  // output_buffer_valid (DWORD 1 bit 31). Verifies read_offset NEVER regresses.
  std::thread guest_mixer([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    uint32_t cur_read = 0;
    for (uint32_t i = 1; i <= kIters; ++i) {
      const uint32_t prev_seen =
          AtomicLoadXmaDword(guest_mem, 9) &
          kXmaDword9OutputBufferReadOffsetMask;
      XMA_TEST_CHECK(prev_seen == cur_read);
      cur_read = (cur_read + 1u) & 0x1Fu;
      AtomicUpdateXmaDword(guest_mem, 9, kXmaDword9OutputBufferReadOffsetMask,
                           cur_read);
      if ((i & 3u) == 0u) {
        AtomicUpdateXmaDword(guest_mem, 1, kXmaDword1OutputBufferValidMask,
                             kXmaDword1OutputBufferValidMask);
      }
    }
  });

  // Guest thread 2: sets input_buffer_0_valid (DWORD 0 bit 20), updates
  // loop_start/loop_end (DWORD 3/4), and verifies monotonic non-regression of
  // 26-bit input_buffer_read_offset (DWORD 2) + intact neighbor fields in
  // DWORD 0 across all 100k iterations.
  std::thread guest_feeder([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    uint32_t last_in_off = 0;
    for (uint32_t i = 1; i <= kIters; ++i) {
      AtomicUpdateXmaDword(guest_mem, 0, kXmaDword0InputBuffer0ValidMask,
                           kXmaDword0InputBuffer0ValidMask);
      const uint32_t loop_val = (i * 32u) & kXmaDword3LoopStartMask;
      AtomicUpdateXmaDword(guest_mem, 3, kXmaDword3LoopStartMask, loop_val);
      AtomicUpdateXmaDword(guest_mem, 4, kXmaDword4LoopEndMask, loop_val);

      const uint32_t cur_d0 = AtomicLoadXmaDword(guest_mem, 0);
      XMA_TEST_CHECK((cur_d0 & kXmaDword0InputBuffer0PacketCountMask) ==
                     0x555u);
      XMA_TEST_CHECK((cur_d0 & kXmaDword0OutputBufferBlockCountMask) >>
                         kXmaDword0OutputBufferBlockCountShift ==
                     24u);

      const uint32_t cur_in_off = AtomicLoadXmaDword(guest_mem, 2) &
                                  kXmaDword2InputBufferReadOffsetMask;
      // 26-bit input_buffer_read_offset advances monotonically from 32 to
      // 32 + kIters*32 without wrapping; must NEVER regress.
      XMA_TEST_CHECK(cur_in_off >= last_in_off);
      last_in_off = cur_in_off;
    }
  });

  // Decoder thread: runs StoreXmaContextMergedAtomic across 100k iterations,
  // advancing write_offset monotonically mod 32 and toggling decode_subframe,
  // input_buffer_0_valid (1->0), input_buffer_read_offset, and current_buffer.
  std::thread decoder_thread([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    uint32_t expected_write = 0;
    for (uint32_t i = 1; i <= kIters; ++i) {
      uint32_t initial_dwords[16] = {};
      AtomicLoadXmaContextDwords(guest_mem, initial_dwords);
      const uint32_t seen_write =
          (initial_dwords[0] & kXmaDword0OutputBufferWriteOffsetMask) >>
          kXmaDword0OutputBufferWriteOffsetShift;
      XMA_TEST_CHECK(seen_write == expected_write);

      uint32_t after_dwords[16] = {};
      std::memcpy(after_dwords, initial_dwords, sizeof(after_dwords));
      expected_write = (expected_write + 1u) & 0x1Fu;
      after_dwords[0] =
          (after_dwords[0] & ~kXmaDword0OutputBufferWriteOffsetMask) |
          (expected_write << kXmaDword0OutputBufferWriteOffsetShift);
      if ((i & 7u) == 0u) {
        after_dwords[0] &= ~kXmaDword0InputBuffer0ValidMask;
      }
      const uint32_t subf = i & 3u;
      after_dwords[1] = (after_dwords[1] & ~kXmaDword1DecodeSubframeMask) |
                        (subf << kXmaDword1DecodeSubframeShift);
      if ((i & 15u) == 0u) {
        after_dwords[1] &= ~kXmaDword1OutputBufferValidMask;
      }
      const uint32_t in_off = 32u + i * 32u;
      after_dwords[2] =
          (after_dwords[2] & ~kXmaDword2InputBufferReadOffsetMask) | in_off;
      if ((i & 31u) == 0u) {
        after_dwords[4] ^= kXmaDword4CurrentBufferMask;
      }
      StoreXmaContextMergedAtomic(after_dwords, initial_dwords, guest_mem);
    }
  });

  start.store(true, std::memory_order_release);
  guest_mixer.join();
  guest_feeder.join();
  decoder_thread.join();

  // Verify ALL constant/untouched fields survived 100k concurrent CAS cycles
  // completely uncorrupted, and both monotonic offsets reached exact targets.
  const uint32_t d0 = AtomicLoadXmaDword(guest_mem, 0);
  const uint32_t d1 = AtomicLoadXmaDword(guest_mem, 1);
  const uint32_t d9 = AtomicLoadXmaDword(guest_mem, 9);
  XMA_TEST_CHECK((d0 & kXmaDword0InputBuffer0PacketCountMask) == 0x555u);
  XMA_TEST_CHECK((d0 & kXmaDword0OutputBufferBlockCountMask) >>
                     kXmaDword0OutputBufferBlockCountShift ==
                 24u);
  XMA_TEST_CHECK((d0 & kXmaDword0OutputBufferWriteOffsetMask) >>
                     kXmaDword0OutputBufferWriteOffsetShift ==
                 (kIters & 0x1Fu));
  XMA_TEST_CHECK((d1 & kXmaDword1InputBuffer1PacketCountMask) == 0x2AAu);
  XMA_TEST_CHECK((d1 & kXmaDword1SubframeDecodeCountMask) >>
                     kXmaDword1SubframeDecodeCountShift ==
                 4u);
  XMA_TEST_CHECK((d1 & kXmaDword1SampleRateMask) >>
                     kXmaDword1SampleRateShift ==
                 3u);
  XMA_TEST_CHECK((d1 & kXmaDword1IsStereoMask) != 0);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordInputBuffer0Ptr) ==
                 0x20001000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordInputBuffer1Ptr) ==
                 0x20002000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordOutputBufferPtr) ==
                 0x20004000u);
  XMA_TEST_CHECK(AtomicLoadXmaDword(guest_mem, kXmaDwordWorkBufferPtr) ==
                 0x20008000u);
  XMA_TEST_CHECK((d9 & kXmaDword9OutputBufferReadOffsetMask) ==
                 (kIters & 0x1Fu));
  XMA_TEST_CHECK((d9 & kXmaDword9StopWhenDoneMask) != 0);
  XMA_TEST_CHECK((d9 & kXmaDword9InterruptWhenDoneMask) != 0);
}

// Verifies ARM64 release-acquire ordering of XmaKickHandshake: non-atomic guest
// payload written before BeginKick() is always visible after ConsumeKick(), and
// decoder output written before CompleteConsumedKick() is always visible when
// WaitForKick() returns (zero premature return, zero TSan race).
void TestBeginKickReleaseAcquireOrdering() {
  constexpr uint64_t kIters = 50000;
  XmaKickHandshake handshake;
  std::atomic<bool> armed{false};
  std::atomic<bool> done{false};
  uint64_t guest_payload = 0;
  uint64_t decoded_payload = 0;

  std::thread worker([&]() {
    while (!done.load(std::memory_order_acquire)) {
      if (!armed.load(std::memory_order_acquire)) {
        std::this_thread::yield();
        continue;
      }
      armed.store(false, std::memory_order_seq_cst);
      handshake.ConsumeKick();
      const uint64_t seq = handshake.serviced_kick_seq();
      // Non-atomic read of guest_payload MUST observe seq written before
      // BeginKick() (under TSan this fails if BeginKick used relaxed!).
      XMA_TEST_CHECK(guest_payload == seq);
      decoded_payload = seq * 3u + 7u;
      handshake.CompleteConsumedKick();
    }
  });

  for (uint64_t i = 1; i <= kIters; ++i) {
    guest_payload = i;
    const uint64_t seq = handshake.BeginKick();
    XMA_TEST_CHECK(seq == i);
    armed.store(true, std::memory_order_release);
    handshake.WaitForKick(
        seq,
        []() {
          std::this_thread::yield();
          return true;
        },
        []() {});
    // Non-atomic read of decoded_payload MUST observe worker's write for seq.
    XMA_TEST_CHECK(decoded_payload == i * 3u + 7u);
  }

  done.store(true, std::memory_order_release);
  worker.join();
}

// Verifies XmaContextNew parser & lifecycle fixes:
// (a) buffer-switch with split-frame tail (>32 and >=16384),
// (b) offset 0 resolution,
// (c) EA XMA1 ends_on_packet_end preserved,
// (d) Consume() ring-space clamping for IsConsumeOnlyContext.
void TestXmaParserAndLifecycleHelpers() {
  // (a1) Buffer 0 ends while Buffer 1 is invalid -> pending_buffer_start=true;
  // then Buffer 1 arrives with split-frame tail (first_frame_offset = 200 > 32)
  // -> resolves cleanly to offset 200 without kParserErrorNoFrame.
  {
    std::array<uint8_t, kXmaAtomicBytesPerPacket> buf0{};
    std::array<uint8_t, kXmaAtomicBytesPerPacket> buf1{};
    EncodePacketHeader(buf0.data(), 32u, 0u);
    EncodePacketHeader(buf1.data(), 200u, 0u);

    XmaInputBufferView views[2];
    views[0] = {buf0.data(), 1u, true};
    views[1] = {buf1.data(), 1u, false};  // Buffer 1 not yet valid!

    const XmaNextFrameResult step1 =
        FindNextXmaFrameInBuffers(views, /*current_buffer=*/0u,
                                  /*next_packet_index=*/1u);
    XMA_TEST_CHECK(step1.buffers_consumed == 1u);
    XMA_TEST_CHECK(step1.offset == kXmaAtomicBitsPerPacketHeader);
    XMA_TEST_CHECK(step1.pending_buffer_start == true);

    // Guest now marks Buffer 1 valid (current_buffer is now 1).
    views[0].valid = false;
    views[1].valid = true;
    const XmaNextFrameResult step2 = FindNextXmaFrameInBuffers(
        views, /*current_buffer=*/1u,
        /*next_packet_index=*/step1.offset / kXmaAtomicBitsPerPacket);
    XMA_TEST_CHECK(step2.buffers_consumed == 0u);
    XMA_TEST_CHECK(step2.offset == 200u);
    XMA_TEST_CHECK(step2.pending_buffer_start == false);
  }

  // (a2) Buffer 1 packet 0 is purely a split-frame tail (first_frame_offset ==
  // 0x7FFE + 32 >= 16384, skip == 0), packet 1 starts a frame at bit 96 ->
  // advances cleanly to packet 1 bit 96 instead of feeding garbage to FFmpeg.
  {
    std::array<uint8_t, kXmaAtomicBytesPerPacket * 2> buf1{};
    EncodePacketHeader(buf1.data(), 0x7FFEu + 32u, /*skip_count=*/0u,
                       /*frame_count=*/0u);
    EncodePacketHeader(buf1.data() + kXmaAtomicBytesPerPacket, 96u,
                       /*skip_count=*/0u);

    XmaInputBufferView views[2];
    views[0] = {nullptr, 0u, false};
    views[1] = {buf1.data(), 2u, true};

    const XmaNextFrameResult resolved =
        FindNextXmaFrameInBuffers(views, /*current_buffer=*/1u,
                                  /*next_packet_index=*/0u);
    XMA_TEST_CHECK(resolved.buffers_consumed == 0u);
    XMA_TEST_CHECK(resolved.offset == kXmaAtomicBitsPerPacket + 96u);
    XMA_TEST_CHECK(resolved.pending_buffer_start == false);
  }

  // (a3) Split header at very end of packet (offset 16370, > 16352 but < 16384)
  // is still recognized as a valid frame start in that packet.
  {
    std::array<uint8_t, kXmaAtomicBytesPerPacket> buf0{};
    EncodePacketHeader(buf0.data(), 16370u, 0u);
    XmaInputBufferView views[2];
    views[0] = {buf0.data(), 1u, true};
    views[1] = {nullptr, 0u, false};

    const XmaNextFrameResult resolved =
        FindNextXmaFrameInBuffers(views, 0u, 0u);
    XMA_TEST_CHECK(resolved.buffers_consumed == 0u);
    XMA_TEST_CHECK(resolved.offset == 16370u);
    XMA_TEST_CHECK(resolved.pending_buffer_start == false);
  }

  // (a4) EA XMA1 ends_on_packet_end=true: next frame starts at bit 32 even when
  // packet header says no frame starts there (and does NOT set
  // pending_buffer_start when crossing to invalid buffer).
  {
    std::array<uint8_t, kXmaAtomicBytesPerPacket> buf1{};
    EncodePacketHeader(buf1.data(), 0x7FFEu + 32u, 0u, 0u);
    XmaInputBufferView views[2];
    views[0] = {nullptr, 1u, true};
    views[1] = {buf1.data(), 1u, true};

    const XmaNextFrameResult resolved = FindNextXmaFrameInBuffers(
        views, /*current_buffer=*/0u, /*next_packet_index=*/1u,
        /*split_tail_bits=*/0u, /*ends_on_packet_end=*/true);
    XMA_TEST_CHECK(resolved.buffers_consumed == 1u);
    XMA_TEST_CHECK(resolved.offset == 32u);
    XMA_TEST_CHECK(resolved.pending_buffer_start == false);

    // Invalid buffer 1 with ends_on_packet_end=true also leaves
    // pending_buffer_start=false.
    views[1].valid = false;
    const XmaNextFrameResult deferred = FindNextXmaFrameInBuffers(
        views, 0u, 1u, 0u, /*ends_on_packet_end=*/true);
    XMA_TEST_CHECK(deferred.buffers_consumed == 1u);
    XMA_TEST_CHECK(deferred.offset == 32u);
    XMA_TEST_CHECK(deferred.pending_buffer_start == false);
  }

  // (b) Offset 0 resolution (start_packet_index = 0): resolves packet 0's
  // GetPacketFrameOffset().
  {
    std::array<uint8_t, kXmaAtomicBytesPerPacket> buf0{};
    EncodePacketHeader(buf0.data(), 144u, 0u);
    XmaInputBufferView views[2];
    views[0] = {buf0.data(), 1u, true};
    views[1] = {nullptr, 0u, false};
    const XmaNextFrameResult res = FindNextXmaFrameInBuffers(views, 0u, 0u);
    XMA_TEST_CHECK(res.offset == 144u);
    XMA_TEST_CHECK(res.buffers_consumed == 0u);
  }

  // (d) Consume() clamping respects remaining_subframe_blocks_in_output_buffer_.
  // Normal stereo pass (4 subframes = 8 blocks, sdc=2 -> 4 blocks requested):
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(8, 2, true, 16) == 4);
  // Tight ring (IsConsumeOnlyContext): only 2 blocks left -> clamped to 2!
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(8, 4, true, 2) == 2);
  // Full ring (0 or negative remaining blocks) -> clamped to 0 (no overwrite!).
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(8, 4, true, 0) == 0);
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(8, 4, true, -3) == 0);
  // subframe_decode_count == 0 treated as minimum 1 subframe, still clamped.
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(4, 0, false, 4) == 1);
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(4, 0, true, 1) == 1);
  // Nothing left to consume -> 0.
  XMA_TEST_CHECK(ClampXmaConsumeSubframeBlocks(0, 4, true, 16) == 0);
}

void TestFixSetBSourceContracts(const fs::path& cpp_dir) {
  const fs::path xenia = cpp_dir / "xenia/src/xenia";

  // 1. xma_context_new.cc: StoreContextMerged uses StoreXmaContextMergedAtomic
  // and NEVER writes output_buffer_read_offset.
  const std::string ctx_new_cc =
      ReadSourceText(xenia / "apu/xma_context_new.cc");
  const std::string merge_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::StoreContextMerged(");
  XMA_TEST_CHECK(merge_body.find("StoreXmaContextMergedAtomic(") !=
                 std::string::npos);
  XMA_TEST_CHECK(merge_body.find("output_buffer_read_offset") ==
                 std::string::npos);

  // Release() and ClearLocked() both call ResetHostStateLocked() which resets
  // every host-side field.
  const std::string reset_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::ResetHostStateLocked(");
  for (const char* field : {
           "set_is_enabled(false)",
           "current_frame_remaining_subframes_ = 0",
           "current_frame_end_block_ = 0",
           "frame_skipped_ = false",
           "advance_ = {}",
           "decode_stop_ = kDecodeStop::kNone",
           "held_offset_ = 0",
           "held_subframe_ = 0",
           "held_buffer_ = 0",
           "pending_buffer_start_ = false",
       }) {
    XMA_TEST_CHECK(reset_body.find(field) != std::string::npos);
  }
  const std::string clear_locked_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::ClearLocked(");
  const std::string release_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::Release(");
  XMA_TEST_CHECK(clear_locked_body.find("ResetHostStateLocked()") !=
                 std::string::npos);
  XMA_TEST_CHECK(release_body.find("ResetHostStateLocked()") !=
                 std::string::npos);
  XMA_TEST_CHECK(release_body.find("LockCooperative()") != std::string::npos);

  const std::string clear_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::Clear()");
  XMA_TEST_CHECK(clear_body.find("LockCooperative()") != std::string::npos);

  // Consume() uses ClampXmaConsumeSubframeBlocks.
  const std::string consume_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::Consume(");
  XMA_TEST_CHECK(consume_body.find("ClampXmaConsumeSubframeBlocks(") !=
                 std::string::npos);

  // Decode() resolves pending_buffer_start_ and packet-aligned offset 0.
  const std::string decode_body =
      ExtractFunctionBody(ctx_new_cc, "void XmaContextNew::Decode(");
  XMA_TEST_CHECK(decode_body.find("if (pending_buffer_start_)") !=
                 std::string::npos);
  XMA_TEST_CHECK(decode_body.find("input_buffer_read_offset % kBitsPerPacket == 0") !=
                 std::string::npos);

  // 2. xma_decoder.{h,cc}: next_context_index_ is atomic; use_dedicated default
  // is false (inline decode with UPDATE_from_bool migration from true);
  // WriteRegister(Context*Lock) does not call context.Block(false).
  const std::string dec_h = ReadSourceText(xenia / "apu/xma_decoder.h");
  const std::string dec_cc = ReadSourceText(xenia / "apu/xma_decoder.cc");
  XMA_TEST_CHECK(dec_h.find("std::atomic<uint32_t> next_context_index_") !=
                 std::string::npos);
  XMA_TEST_CHECK(dec_cc.find("DEFINE_bool(use_dedicated_xma_thread, false,") !=
                 std::string::npos);
  XMA_TEST_CHECK(
      dec_cc.find("UPDATE_from_bool(use_dedicated_xma_thread, 2026, 12, 5, 12, true);") !=
      std::string::npos);
  const std::string write_reg_body =
      ExtractFunctionBody(dec_cc, "void XmaDecoder::WriteRegister(");
  XMA_TEST_CHECK(write_reg_body.find("context.Block(false)") ==
                 std::string::npos);
  XMA_TEST_CHECK(write_reg_body.find("TryCancelPendingKicksIfDisabled()") !=
                 std::string::npos);

  // 3. xboxkrnl_audio_xma.cc: all XMASet* shims use per-DWORD atomics instead
  // of 64-byte context.Store().
  const std::string krnl_xma =
      ReadSourceText(xenia / "kernel/xboxkrnl/xboxkrnl_audio_xma.cc");
  for (const char* fn : {
           "dword_result_t XMASetLoopData_entry(",
           "dword_result_t XMASetInputBufferReadOffset_entry(",
           "dword_result_t XMASetInputBuffer0_entry(",
           "dword_result_t XMASetInputBuffer0Valid_entry(",
           "dword_result_t XMASetInputBuffer1_entry(",
           "dword_result_t XMASetInputBuffer1Valid_entry(",
           "dword_result_t XMASetOutputBufferValid_entry(",
           "dword_result_t XMASetOutputBufferReadOffset_entry(",
       }) {
    const std::string body = ExtractFunctionBody(krnl_xma, fn);
    XMA_TEST_CHECK(body.find("AtomicUpdateXmaDword(") != std::string::npos);
    XMA_TEST_CHECK(body.find(".Store(") == std::string::npos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  TestBitfieldMasksMatchStructLayout();
  TestStoreContextMergedPreservesDword9AndUntouchedFields();
  TestRingFullRaceOutputBufferValid();
  TestPerDwordCasStress100k();
  TestBeginKickReleaseAcquireOrdering();
  TestXmaParserAndLifecycleHelpers();
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    TestFixSetBSourceContracts(fs::path(argv[1]));
  }
  std::puts("xma_context_concurrency_test: PASS");
  return 0;
}
