#ifndef SOL_H
#define SOL_H

#include <stdint.h>

/* SOL owns the swap slots. Each slot holds a full core image (user space)
 * plus the saved u-area (exit code, etc.). */
void sol_push(int pid);              /* swap out process pid */
void sol_pop(int pid);               /* swap in process pid */
void sol_store_exit(int pid, int code);
int  sol_load_exit(int pid);

#endif
