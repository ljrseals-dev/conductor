#pragma once
#include <array>
#include <span>
#include <cstdint>

namespace lsx {

inline constexpr std::size_t USER_SPACE_SIZE = 24 * 1024; // LSI‑11 user space
inline constexpr std::size_t NSWP = 2;

class Sol {
public:
    using Slot = std::array<std::uint8_t, USER_SPACE_SIZE>;

    auto push(int pid, std::span<const std::uint8_t> core_image) -> void;
    auto pop(int pid, std::span<std::uint8_t> core_image) const -> void;
    auto store_exit(int pid, int code) -> void;
    auto load_exit(int pid) const -> int;

private:
    std::array<Slot, NSWP> slots_{};
    std::array<int, NSWP>  exit_codes_{};

    auto slot_for(int pid) const noexcept -> std::size_t {
        return static_cast<std::size_t>(pid) % NSWP;
    }
};

} // namespace lsx
