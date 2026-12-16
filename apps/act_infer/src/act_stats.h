/* act_stats.h —— 运行时解析官方 stats.json（归一化参数） */
#ifndef ACT_STATS_H
#define ACT_STATS_H

#define ACT_STATE_DIM 2
#define ACT_ACTION_DIM 3

typedef struct {
    float state_q01[ACT_STATE_DIM];
    float state_q99[ACT_STATE_DIM];
    float action_q01[ACT_ACTION_DIM];
    float action_q99[ACT_ACTION_DIM];
} ActStats;

/* 成功返回 0，失败打印原因并返回 -1 */
int act_stats_load(const char *path, ActStats *out);

#endif /* ACT_STATS_H */
