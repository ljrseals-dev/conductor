#ifndef POP_H
#define POP_H

#include <stdint.h>

#define NPROC 3   /* LSX: three process slots */
#define NSWP 2    /* LSX: two swap slots on floppy */

struct proc {
    int   p_pid;        /* process id */
    int   p_slot;       /* swap slot (1:1 with pid, except pid 3) */
    int   p_stat;       /* state: 0=free, 1=sleep, 2=runnable */
    int   p_exit;       /* exit code saved in u-area */
};

extern struct proc proc[NPROC];
extern int cpid;        /* current process id */

void pop_init(void);
int  pop_fork(void);    /* push parent, return child pid */
void pop_exit(int code);/* pop child, reload parent */
int  pop_current(void);

#endif
