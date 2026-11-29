/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/byte_stream.h"

#include <cstring>

#include "xenia/base/assert.h"

namespace xe {

ByteStream::ByteStream(uint8_t* data, size_t data_length, size_t offset)
    : data_(data), data_length_(data_length), offset_(offset) {}

ByteStream::ByteStream(std::vector<uint8_t>* storage, size_t offset)
    : storage_(storage),
      data_(storage ? storage->data() : nullptr),
      data_length_(storage ? storage->size() : 0),
      offset_(offset) {}

ByteStream::~ByteStream() = default;

void ByteStream::EnsureWriteCapacity(size_t required_size) {
  if (!storage_ || required_size <= storage_->size()) {
    return;
  }
  if (required_size > storage_->capacity()) {
    size_t next_cap = storage_->capacity() ? storage_->capacity() : (16u << 20);
    while (next_cap < required_size) {
      next_cap += next_cap / 2;
    }
    storage_->reserve(next_cap);
  }
  storage_->resize(required_size);
  data_ = storage_->data();
  data_length_ = storage_->size();
}

void ByteStream::Advance(size_t num_bytes) {
  if (num_bytes > remaining()) {
    has_error_ = true;
    offset_ = data_length();
    return;
  }
  offset_ += num_bytes;
}

void ByteStream::Read(uint8_t* buf, size_t len) {
  if (len == 0) {
    return;
  }
  if (has_error_ || len > remaining()) {
    has_error_ = true;
    if (buf) {
      std::memset(buf, 0, len);
    }
    offset_ = data_length();
    return;
  }
  std::memcpy(buf, data() + offset_, len);
  Advance(len);
}

void ByteStream::Write(const uint8_t* buf, size_t len) {
  if (len == 0) {
    return;
  }
  EnsureWriteCapacity(offset_ + len);
  if (len > remaining()) {
    has_error_ = true;
    return;
  }
  std::memcpy(data() + offset_, buf, len);
  Advance(len);
}

template <>
std::string ByteStream::Read() {
  std::string str;
  const uint32_t len = Read<uint32_t>();
  if (has_error_ || len > remaining()) {
    has_error_ = true;
    offset_ = data_length();
    return str;
  }
  if (len > 0) {
    str.resize(len);
    Read(reinterpret_cast<uint8_t*>(&str[0]), len);
  }
  return str;
}

template <>
std::u16string ByteStream::Read() {
  std::u16string str;
  const uint32_t len = Read<uint32_t>();
  if (has_error_ || size_t(len) > remaining() / sizeof(char16_t)) {
    has_error_ = true;
    offset_ = data_length();
    return str;
  }
  if (len > 0) {
    str.resize(len);
    Read(reinterpret_cast<uint8_t*>(&str[0]), size_t(len) * sizeof(char16_t));
  }
  return str;
}

}  // namespace xe
