#include "pop.h"
#include "sol.h"

struct proc proc[NPROC];
int cpid = 0;

void pop_init(void) {
    for (int i = 0; i < NPROC; i++) {
        proc[i].p_pid  = i;
        proc[i].p_slot = i;
        proc[i].p_stat = 0;
        proc[i].p_exit = 0;
    }
    proc[0].p_stat = 2;   /* shell is runnable at boot */
}

int pop_fork(void) {
    if (cpid >= NPROC - 1) return -1;        /* no free slot */
    sol_push(cpid);                           /* swap out parent */
    cpid++;
    proc[cpid].p_stat = 2;                    /* child runnable */
    return cpid;
}

void pop_exit(int code) {
    proc[cpid].p_exit = code;
    sol_store_exit(cpid, code);               /* save u-area in slot */
    cpid--;
    sol_pop(cpid);                            /* reload parent */
}

int pop_current(void) { return cpid; }
