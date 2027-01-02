#ifndef CHECK_H
#define CHECK_H

#include <stdio.h>

static int total = 0;       /* 調べた件数 */
static int failed = 0;      /* 失敗した件数 */

/* condが正しければOK。違えば、ファイル名、行番号、式を表示する */
#define CHECK(cond)                                             \
    do {                                                        \
        total++;                                                \
        if (!(cond)) {                                          \
            failed++;                                           \
            printf("NG: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                       \
    } while (0)

#endif
