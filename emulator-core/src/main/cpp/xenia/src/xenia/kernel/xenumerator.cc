/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xenumerator.h"

#include "xenia/base/byte_stream.h"
#include "xenia/base/logging.h"

namespace xe {
namespace kernel {

XEnumerator::XEnumerator(KernelState* kernel_state, size_t items_per_enumerate,
                         size_t item_size)
    : XObject(kernel_state, kObjectType),
      items_per_enumerate_(items_per_enumerate),
      item_size_(item_size),
      extra_size_(0) {}

XEnumerator::XEnumerator() : XObject(kObjectType) {}

XEnumerator::~XEnumerator() = default;

bool XEnumerator::Save(ByteStream* stream) {
  stream->Write<uint32_t>(static_cast<uint32_t>(enumerator_kind()));
  if (!SaveObject(stream)) {
    return false;
  }
  stream->Write<uint64_t>(static_cast<uint64_t>(items_per_enumerate_));
  stream->Write<uint64_t>(static_cast<uint64_t>(item_size_));
  stream->Write<uint64_t>(static_cast<uint64_t>(extra_size_));
  SaveItems(stream);
  return true;
}

object_ref<XEnumerator> XEnumerator::Restore(KernelState* kernel_state,
                                             ByteStream* stream) {
  const auto kind = static_cast<EnumeratorKind>(stream->Read<uint32_t>());
  XEnumerator* e = nullptr;
  switch (kind) {
    case EnumeratorKind::kStaticUntyped:
      e = new XStaticUntypedEnumerator();
      break;
    case EnumeratorKind::kAchievement:
      e = new XAchievementEnumerator();
      break;
    case EnumeratorKind::kTitle:
      e = new XTitleEnumerator();
      break;
    case EnumeratorKind::kUserStats:
      e = new XUserStatsEnumerator();
      break;
    case EnumeratorKind::kXmpPlaylist:
      e = new XMPCreateUserPlaylistEnumerator();
      break;
    case EnumeratorKind::kProfile:
      e = new ProfileEnumerator();
      break;
    case EnumeratorKind::kContent:
      e = new ContentEnumerator();
      break;
    default:
      XELOGE("XEnumerator::Restore: unknown kind {}",
             static_cast<uint32_t>(kind));
      return nullptr;
  }
  e->kernel_state_ = kernel_state;
  if (!e->RestoreObject(stream)) {
    delete e;
    return nullptr;
  }
  e->items_per_enumerate_ = static_cast<size_t>(stream->Read<uint64_t>());
  e->item_size_ = static_cast<size_t>(stream->Read<uint64_t>());
  e->extra_size_ = static_cast<size_t>(stream->Read<uint64_t>());
  e->RestoreItems(stream);
  return object_ref<XEnumerator>(e);
}

void XStaticUntypedEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint64_t>(static_cast<uint64_t>(item_count_));
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(buffer_.size()));
  if (!buffer_.empty()) {
    stream->Write(buffer_.data(), buffer_.size());
  }
}

void XStaticUntypedEnumerator::RestoreItems(ByteStream* stream) {
  item_count_ = static_cast<size_t>(stream->Read<uint64_t>());
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t sz = stream->Read<uint32_t>();
  buffer_.resize(sz);
  if (sz > 0) {
    stream->Read(buffer_.data(), sz);
  }
}

void XAchievementEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint32_t>(flags_);
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(items_.size()));
  for (const auto& item : items_) {
    stream->Write<uint32_t>(item.id);
    stream->Write(std::u16string_view(item.label));
    stream->Write(std::u16string_view(item.description));
    stream->Write(std::u16string_view(item.unachieved));
    stream->Write<uint32_t>(item.image_id);
    stream->Write<uint32_t>(item.gamerscore);
    const uint64_t unlock_time =
        (static_cast<uint64_t>(item.unlock_time.high_part) << 32) |
        item.unlock_time.low_part;
    stream->Write<uint64_t>(unlock_time);
    stream->Write<uint32_t>(item.flags);
  }
}

void XAchievementEnumerator::RestoreItems(ByteStream* stream) {
  flags_ = stream->Read<uint32_t>();
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t count = stream->Read<uint32_t>();
  items_.clear();
  items_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t id = stream->Read<uint32_t>();
    auto label = stream->Read<std::u16string>();
    auto desc = stream->Read<std::u16string>();
    auto unach = stream->Read<std::u16string>();
    const uint32_t image_id = stream->Read<uint32_t>();
    const uint32_t gamerscore = stream->Read<uint32_t>();
    const X_FILETIME unlock_time(stream->Read<uint64_t>());
    const uint32_t flags = stream->Read<uint32_t>();
    items_.emplace_back(id, std::move(label), std::move(desc), std::move(unach),
                        image_id, gamerscore, unlock_time, flags);
  }
}

void XTitleEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(items_.size()));
  for (const auto& item : items_) {
    stream->Write(std::u16string_view(item.title_name));
    stream->Write<uint32_t>(item.id);
    stream->Write<uint32_t>(item.unlocked_achievements_count);
    stream->Write<uint32_t>(item.achievements_count);
    stream->Write<uint32_t>(item.title_earned_gamerscore);
    stream->Write<uint32_t>(item.gamerscore_amount);
    stream->Write<uint32_t>(item.flags);
    stream->Write<uint16_t>(item.online_unlocked_achievements);
    stream->Write(&item.all_avatar_awards, sizeof(item.all_avatar_awards));
    stream->Write(&item.male_avatar_awards, sizeof(item.male_avatar_awards));
    stream->Write(&item.female_avatar_awards,
                  sizeof(item.female_avatar_awards));
    stream->Write<int64_t>(item.last_played.time_since_epoch().count());
  }
}

void XTitleEnumerator::RestoreItems(ByteStream* stream) {
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t count = stream->Read<uint32_t>();
  items_.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto& item = items_[i];
    item.title_name = stream->Read<std::u16string>();
    item.id = stream->Read<uint32_t>();
    item.unlocked_achievements_count = stream->Read<uint32_t>();
    item.achievements_count = stream->Read<uint32_t>();
    item.title_earned_gamerscore = stream->Read<uint32_t>();
    item.gamerscore_amount = stream->Read<uint32_t>();
    item.flags = stream->Read<uint32_t>();
    item.online_unlocked_achievements = stream->Read<uint16_t>();
    stream->Read(&item.all_avatar_awards, sizeof(item.all_avatar_awards));
    stream->Read(&item.male_avatar_awards, sizeof(item.male_avatar_awards));
    stream->Read(&item.female_avatar_awards, sizeof(item.female_avatar_awards));
    item.last_played = std::chrono::sys_time<std::chrono::system_clock::duration>(
        std::chrono::system_clock::duration(stream->Read<int64_t>()));
    item.icon = {};
  }
}

void XUserStatsEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint32_t>(buffer_size_);
  stream->Write<bool>(written_);
  stream->Write<uint32_t>(static_cast<uint32_t>(view_ids_.size()));
  if (!view_ids_.empty()) {
    stream->Write(view_ids_.data(), view_ids_.size() * sizeof(uint32_t));
  }
}

void XUserStatsEnumerator::RestoreItems(ByteStream* stream) {
  buffer_size_ = stream->Read<uint32_t>();
  written_ = stream->Read<bool>();
  const uint32_t count = stream->Read<uint32_t>();
  view_ids_.resize(count);
  if (count > 0) {
    stream->Read(view_ids_.data(), count * sizeof(uint32_t));
  }
}

void XMPCreateUserPlaylistEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(items_.size()));
  if (!items_.empty()) {
    stream->Write(items_.data(),
                  items_.size() * sizeof(xam::XMP_USER_PLAYLIST_INFO));
  }
}

void XMPCreateUserPlaylistEnumerator::RestoreItems(ByteStream* stream) {
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t count = stream->Read<uint32_t>();
  items_.resize(count);
  if (count > 0) {
    stream->Read(items_.data(), count * sizeof(xam::XMP_USER_PLAYLIST_INFO));
  }
}

void ProfileEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(items_.size()));
  if (!items_.empty()) {
    stream->Write(items_.data(),
                  items_.size() * sizeof(xam::X_PROFILEENUMRESULT));
  }
}

void ProfileEnumerator::RestoreItems(ByteStream* stream) {
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t count = stream->Read<uint32_t>();
  items_.resize(count);
  if (count > 0) {
    stream->Read(items_.data(), count * sizeof(xam::X_PROFILEENUMRESULT));
  }
}

void ContentEnumerator::SaveItems(ByteStream* stream) {
  stream->Write<uint64_t>(static_cast<uint64_t>(current_item_));
  stream->Write<uint32_t>(static_cast<uint32_t>(items_.size()));
  if (!items_.empty()) {
    stream->Write(items_.data(), items_.size() * sizeof(xam::XCONTENT_DATA));
  }
}

void ContentEnumerator::RestoreItems(ByteStream* stream) {
  current_item_ = static_cast<size_t>(stream->Read<uint64_t>());
  const uint32_t count = stream->Read<uint32_t>();
  items_.resize(count);
  if (count > 0) {
    stream->Read(items_.data(), count * sizeof(xam::XCONTENT_DATA));
  }
}

X_STATUS XEnumerator::Initialize(uint32_t user_index, uint32_t app_id,
                                 uint32_t open_message, uint32_t close_message,
                                 uint32_t flags, uint32_t extra_size,
                                 void** extra_buffer) {
  auto native_object = CreateNative(sizeof(X_KENUMERATOR) + extra_size);
  if (!native_object) {
    return X_STATUS_NO_MEMORY;
  }
  auto guest_object = reinterpret_cast<X_KENUMERATOR*>(native_object);
  guest_object->app_id = app_id;
  guest_object->open_message = open_message;
  guest_object->close_message = close_message;
  guest_object->user_index = user_index;
  guest_object->items_per_enumerate =
      static_cast<uint32_t>(items_per_enumerate_);
  guest_object->flags = flags;
  if (extra_buffer) {
    *extra_buffer =
        !extra_buffer ? nullptr : &native_object[sizeof(X_KENUMERATOR)];
  }

  extra_size_ = extra_size;
  return X_STATUS_SUCCESS;
}

X_STATUS XEnumerator::Initialize(uint32_t user_index, uint32_t app_id,
                                 uint32_t open_message, uint32_t close_message,
                                 uint32_t flags) {
  return Initialize(user_index, app_id, open_message, close_message, flags, 0,
                    nullptr);
}

uint8_t* XStaticUntypedEnumerator::AppendItem() {
  size_t offset = buffer_.size();
  buffer_.resize(offset + item_size());
  item_count_++;
  return const_cast<uint8_t*>(&buffer_.data()[offset]);
}

uint32_t XStaticUntypedEnumerator::WriteItems(uint8_t* buffer_data,
                                              uint32_t buffer_size,
                                              uint32_t* written_count) {
  const size_t actual_count =
      std::min(item_count_ - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  assert_false(buffer_size < item_size());

  const size_t available_count = buffer_size / item_size();
  const size_t size = actual_count * item_size();
  const size_t offset = current_item_ * item_size();

  // Some enumerators expect buffer_size to be respected for now assert.
  assert_false(actual_count > available_count);

  std::memcpy(buffer_data, buffer_.data() + offset, size);

  current_item_ += actual_count;

  if (written_count) {
    *written_count = static_cast<uint32_t>(actual_count);
  }

  return X_ERROR_SUCCESS;
}

uint32_t XAchievementEnumerator::WriteItems(uint8_t* buffer_data,
                                            uint32_t buffer_size,
                                            uint32_t* written_count) {
  const size_t actual_count =
      std::min(items_.size() - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  const size_t available_count = buffer_size / item_size();

  // Unknown if buffer_size should be respected.
  assert_false(actual_count > available_count);

  auto details = reinterpret_cast<xam::X_ACHIEVEMENT_DETAILS*>(buffer_data);
  size_t string_offset =
      items_per_enumerate() * sizeof(xam::X_ACHIEVEMENT_DETAILS);
  auto string_buffer = StringBuffer{
      &buffer_data[string_offset],
      actual_count * xam::X_ACHIEVEMENT_DETAILS::kStringBufferSize};
  for (size_t i = 0; i < actual_count; ++i, ++current_item_) {
    const auto& item = items_[current_item_];
    details[i].id = item.id;
    details[i].label_ptr =
        !!(flags_ & 1) ? AppendString(string_buffer, item.label) : 0;
    details[i].description_ptr =
        !!(flags_ & 2) ? AppendString(string_buffer, item.description) : 0;
    details[i].unachieved_ptr =
        !!(flags_ & 4) ? AppendString(string_buffer, item.unachieved) : 0;
    details[i].image_id = item.image_id;
    details[i].gamerscore = item.gamerscore;
    details[i].unlock_time.high_part = item.unlock_time.high_part;
    details[i].unlock_time.low_part = item.unlock_time.low_part;
    details[i].flags = item.flags;
  }

  if (written_count) {
    *written_count = static_cast<uint32_t>(actual_count);
  }

  return X_ERROR_SUCCESS;
}

uint32_t XTitleEnumerator::WriteItems(uint8_t* buffer_data,
                                      uint32_t buffer_size,
                                      uint32_t* written_count) {
  const size_t actual_count =
      std::min(items_.size() - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  const size_t available_count = buffer_size / item_size();

  // Unknown if buffer_size should be respected.
  assert_false(actual_count > available_count);

  auto details = reinterpret_cast<XTITLE_PLAYED*>(buffer_data);

  for (size_t i = 0; i < actual_count; ++i, ++current_item_) {
    const auto& item = items_[current_item_];
    details[i].base.title_id = item.id;
    details[i].base.achievements_count = item.achievements_count;
    details[i].base.achievements_unlocked = item.unlocked_achievements_count;
    details[i].base.gamerscore_total = item.gamerscore_amount;
    details[i].base.gamerscore_earned = item.title_earned_gamerscore;
    details[i].base.online_achievement_count =
        item.online_unlocked_achievements;
    details[i].base.all_avatar_awards.earned = item.all_avatar_awards.earned;
    details[i].base.all_avatar_awards.possible =
        item.all_avatar_awards.possible;
    details[i].base.male_avatar_awards.earned = item.male_avatar_awards.earned;
    details[i].base.male_avatar_awards.possible =
        item.male_avatar_awards.possible;
    details[i].base.female_avatar_awards.earned =
        item.female_avatar_awards.earned;
    details[i].base.female_avatar_awards.possible =
        item.female_avatar_awards.possible;
    details[i].base.flags = item.flags;

    // On console if title is played offline this field is set to 0.
    details[i].base.last_played = X_FILETIME((uint64_t)0);
    string_util::copy_and_swap_truncating((char16_t*)&details[i].title_name,
                                          item.title_name, 128);
  }

  if (written_count) {
    *written_count = static_cast<uint32_t>(actual_count);
  }

  return X_ERROR_SUCCESS;
}

uint32_t XUserStatsEnumerator::WriteItems(uint8_t* buffer_data,
                                          uint32_t buffer_size,
                                          uint32_t* written_count) {
  if (written_) {
    return X_ERROR_NO_MORE_FILES;
  }

  if (buffer_size < buffer_size_) {
    return X_ERROR_INSUFFICIENT_BUFFER;
  }

  // There is no stats server so every view reads back with no rows. 4D5307EA
  // walks the views and copies a view's first row and that row's columns
  // without checking the result or num_rows. Zeroing the buffer keeps those
  // empty.
  std::memset(buffer_data, 0, buffer_size);
  auto results = reinterpret_cast<XUSER_STATS_READ_RESULTS*>(buffer_data);
  results->num_views = static_cast<uint32_t>(view_ids_.size());
  results->views_ptr = memory()->HostToGuestVirtual(buffer_data) +
                       sizeof(XUSER_STATS_READ_RESULTS);
  // 584111FA and 5841089F dereference rows_ptr even with no rows.
  const uint32_t rows_ptr =
      results->views_ptr +
      static_cast<uint32_t>(view_ids_.size() * sizeof(XUSER_STATS_VIEW));
  auto views = reinterpret_cast<XUSER_STATS_VIEW*>(results + 1);
  for (size_t i = 0; i < view_ids_.size(); ++i) {
    views[i].view_id = view_ids_[i];
    views[i].rows_ptr = rows_ptr;
  }
  written_ = true;

  if (written_count) {
    *written_count = 1;
  }

  return X_ERROR_SUCCESS;
}

uint32_t XMPCreateUserPlaylistEnumerator::WriteItems(uint8_t* buffer_data,
                                                     uint32_t buffer_size,
                                                     uint32_t* written_count) {
  // Fixed 545408C0 freezing at main menu.
  std::memset(buffer_data, 0, buffer_size);

  const size_t actual_count =
      std::min(items_.size() - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  const size_t available_count = buffer_size / item_size();
  const size_t valid_count = std::min(actual_count, available_count);

  xam::XMP_USER_PLAYLIST_INFO* results =
      reinterpret_cast<xam::XMP_USER_PLAYLIST_INFO*>(buffer_data);

  std::copy_n(items_.begin() + current_item_, valid_count, results);

  current_item_ += valid_count;

  if (written_count) {
    *written_count = static_cast<uint32_t>(valid_count);
  }

  return X_ERROR_SUCCESS;
}

uint32_t ProfileEnumerator::WriteItems(uint8_t* buffer_data,
                                       uint32_t buffer_size,
                                       uint32_t* written_count) {
  const size_t actual_count =
      std::min(items_.size() - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  // FFFE07D1 provides buffer_size of 0.
  xam::X_PROFILEENUMRESULT* profiles =
      reinterpret_cast<xam::X_PROFILEENUMRESULT*>(buffer_data);

  std::copy_n(items_.begin() + current_item_, actual_count, profiles);

  current_item_ += actual_count;

  if (written_count) {
    *written_count = static_cast<uint32_t>(actual_count);
  }

  return X_ERROR_SUCCESS;
}

uint32_t ContentEnumerator::WriteItems(uint8_t* buffer_data,
                                       uint32_t buffer_size,
                                       uint32_t* written_count) {
  const size_t actual_count =
      std::min(items_.size() - current_item_, items_per_enumerate());
  if (!actual_count) {
    return X_ERROR_NO_MORE_FILES;
  }

  // 4E4D07F0 does not respect buffer_size, possibly bug?
  xam::XCONTENT_DATA* contents =
      reinterpret_cast<xam::XCONTENT_DATA*>(buffer_data);

  std::copy_n(items_.begin() + current_item_, actual_count, contents);

  current_item_ += actual_count;

  if (written_count) {
    *written_count = static_cast<uint32_t>(actual_count);
  }

  return X_ERROR_SUCCESS;
}

}  // namespace kernel
}  // namespace xe
