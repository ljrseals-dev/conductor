#include "sol.hpp"
#include <algorithm>

namespace lsx {

auto Sol::push(int pid, std::span<const std::uint8_t> core_image) -> void {
    auto s = slot_for(pid);
    std::copy(core_image.begin(), core_image.end(), slots_[s].begin());
}

auto Sol::pop(int pid, std::span<std::uint8_t> core_image) const -> void {
    auto s = slot_for(pid);
    std::copy(slots_[s].begin(), slots_[s].end(), core_image.begin());
}

auto Sol::store_exit(int pid, int code) -> void {
    exit_codes_[slot_for(pid)] = code;
}

auto Sol::load_exit(int pid) const -> int {
    return exit_codes_[slot_for(pid)];
}

} // namespace lsx
