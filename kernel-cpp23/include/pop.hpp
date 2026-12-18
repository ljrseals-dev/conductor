#pragma once
#include <array>
#include <expected>
#include <cstdint>

namespace lsx {

enum class ProcState : uint8_t { Free, Sleep, Runnable };

struct Proc {
    int       pid;
    int       slot;
    ProcState state;
    int       exit_code;
};

inline constexpr int NPROC = 3;
inline constexpr int NSWP  = 2;

class Pop {
public:
    Pop() = default;

    auto fork() -> std::expected<int, int>;
    auto exit(int code) -> void;
    auto current() const noexcept -> int { return cpid_; }
    auto init() -> void;

private:
    std::array<Proc, NPROC> proc_{};
    int cpid_ = 0;

    auto sol_push(int pid) -> void;
    auto sol_pop(int pid) -> void;
    auto sol_store_exit(int pid, int code) -> void;
};

} // namespace lsx
