#include "sol.h"
#include "pop.h"
#include <string.h>

/* In the real LSX, these are floppy blocks. Here they are symbolic buffers. */
static uint8_t swap_slot[NSWP][24 * 1024];   /* 24 KB user space per slot */
static int     swap_exit[NSWP];

void sol_push(int pid) {
    int slot = proc[pid].p_slot;
    /* Copy active core image to the swap slot. */
    memcpy(swap_slot[slot], (void *)0x4000, 24 * 1024);
}

void sol_pop(int pid) {
    int slot = proc[pid].p_slot;
    memcpy((void *)0x4000, swap_slot[slot], 24 * 1024);
}

void sol_store_exit(int pid, int code) {
    int slot = proc[pid].p_slot;
    swap_exit[slot] = code;
}

int sol_load_exit(int pid) {
    int slot = proc[pid].p_slot;
    return swap_exit[slot];
}
