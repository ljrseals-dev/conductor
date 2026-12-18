#include "pop.hpp"
#include "sol.hpp"

namespace lsx {

auto Pop::init() -> void {
    for (int i = 0; i < NPROC; ++i) {
        proc_[i] = Proc{i, i, ProcState::Free, 0};
    }
    proc_[0].state = ProcState::Runnable;   // shell
}

auto Pop::fork() -> std::expected<int, int> {
    if (cpid_ >= NPROC - 1) {
        return std::unexpected{-1};        // no free process slot
    }
    sol_push(cpid_);                       // swap out parent
    ++cpid_;
    proc_[cpid_].state = ProcState::Runnable;
    return cpid_;                          // child pid
}

auto Pop::exit(int code) -> void {
    proc_[cpid_].exit_code = code;
    sol_store_exit(cpid_, code);           // save u-area
    --cpid_;
    sol_pop(cpid_);                        // reload parent
}

auto Pop::sol_push(int) -> void {}
auto Pop::sol_pop(int) -> void {}
auto Pop::sol_store_exit(int, int) -> void {}

} // namespace lsx
