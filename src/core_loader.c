// SPDX-License-Identifier: GPL-2.0
/*
 * core_loader.c — 预编译 libbpf CO-RE 原生用户态采集器
 *
 * 与 Python+BCC 原型等价，提供：
 *   1. WindowSnapshot 常态时间窗快照模式（perf_event_open 真计数 + tracepoint 缺页）
 *   2. Event Attribution 深度归因模式（4000 Hz 内核态 Per-CPU IP 聚合）
 *   3. SIGCONT 冷启动同步（--sync-target）与标准 JSONL 落盘
 */
#define _GNU_SOURCE
#include <errno.h>
#include <getopt.h>
#include <linux/perf_event.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#include "mem_events.h"
#include "mem_events.skel.h"

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
}

static long sys_perf_event_open(struct perf_event_attr *attr, pid_t pid,
                                int cpu, int group_fd, unsigned long flags)
{
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int libbpf_print_fn(enum libbpf_print_level level, const char *fmt, va_list args)
{
    if (level == LIBBPF_DEBUG)
        return 0;
    return vfprintf(stderr, fmt, args);
}

struct pmu_counter {
    const char *name;
    int fd;
    uint64_t prev_val;
    uint64_t total_val;
};

struct pmu_read_fmt {
    uint64_t value;
    uint64_t time_enabled;
    uint64_t time_running;
};

static uint64_t cache_cfg(uint64_t cache, uint64_t op, uint64_t res)
{
    return cache | (op << 8) | (res << 16);
}

static int open_counting_fd(pid_t pid, uint32_t type, uint64_t config)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.size = sizeof(attr);
    attr.type = type;
    attr.config = config;
    attr.disabled = 0;
    attr.inherit = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = (int)sys_perf_event_open(&attr, pid, -1, -1, 0);
    return fd;
}

static int open_sampling_fd(pid_t pid, int cpu, uint32_t type, uint64_t config, uint64_t freq_hz)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.size = sizeof(attr);
    attr.type = type;
    attr.config = config;
    attr.sample_freq = freq_hz;
    attr.freq = 1;
    attr.disabled = 0;
    attr.inherit = (pid > 0) ? 1 : 0;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    return (int)sys_perf_event_open(&attr, pid, cpu, -1, 0);
}

static uint64_t read_scaled_counter(int fd)
{
    if (fd < 0)
        return 0;
    struct pmu_read_fmt rf = {0};
    ssize_t n = read(fd, &rf, sizeof(rf));
    if (n != (ssize_t)sizeof(rf))
        return 0;
    if (rf.time_running == 0 || rf.time_enabled == 0)
        return rf.value;
    if (rf.time_running == rf.time_enabled)
        return rf.value;
    double scaled = (double)rf.value * ((double)rf.time_enabled / (double)rf.time_running);
    return (uint64_t)(scaled + 0.5);
}

static void sum_percpu_stats(int map_fd, int nr_cpus, pid_t target_pid,
                              struct pid_mem_stats *out)
{
    memset(out, 0, sizeof(*out));
    struct pid_mem_stats *vals = calloc((size_t)nr_cpus, sizeof(struct pid_mem_stats));
    if (!vals)
        return;

    struct entity_key key = {0}, next_key = {0};
    void *cur = NULL;
    while (bpf_map_get_next_key(map_fd, cur, &next_key) == 0) {
        if (target_pid == 0 || next_key.pid == (uint32_t)target_pid) {
            if (bpf_map_lookup_elem(map_fd, &next_key, vals) == 0) {
                for (int c = 0; c < nr_cpus; c++) {
                    out->llc_loads += vals[c].llc_loads;
                    out->llc_load_misses += vals[c].llc_load_misses;
                    out->llc_stores += vals[c].llc_stores;
                    out->llc_store_misses += vals[c].llc_store_misses;
                    out->dtlb_loads += vals[c].dtlb_loads;
                    out->dtlb_load_misses += vals[c].dtlb_load_misses;
                    out->dtlb_stores += vals[c].dtlb_stores;
                    out->dtlb_store_misses += vals[c].dtlb_store_misses;
                    out->dtlb_misses += vals[c].dtlb_misses;
                    out->itlb_loads += vals[c].itlb_loads;
                    out->itlb_load_misses += vals[c].itlb_load_misses;
                    out->minor_faults += vals[c].minor_faults;
                    out->major_faults += vals[c].major_faults;
                    out->samples += vals[c].samples;
                    if (vals[c].last_seen_ns > out->last_seen_ns)
                        out->last_seen_ns = vals[c].last_seen_ns;
                    if (out->comm[0] == '\0' && vals[c].comm[0] != '\0')
                        memcpy(out->comm, vals[c].comm, sizeof(out->comm));
                }
            }
        }
        key = next_key;
        cur = &key;
    }
    free(vals);
}

static void export_ip_hotspots(int map_fd, int nr_cpus, FILE *ev_fp)
{
    if (map_fd < 0 || !ev_fp)
        return;
    uint64_t *vals = calloc((size_t)nr_cpus, sizeof(uint64_t));
    if (!vals)
        return;

    struct ip_hotspot_key key = {0}, next_key = {0};
    void *cur = NULL;
    while (bpf_map_get_next_key(map_fd, cur, &next_key) == 0) {
        if (bpf_map_lookup_elem(map_fd, &next_key, vals) == 0) {
            uint64_t total = 0;
            for (int c = 0; c < nr_cpus; c++)
                total += vals[c];
            if (total > 0) {
                const char *ename = "unknown";
                switch (next_key.event_type) {
                case MEM_EVENT_LLC_LOAD_MISS:  ename = "llc_load_miss"; break;
                case MEM_EVENT_LLC_STORE_MISS: ename = "llc_store_miss"; break;
                case MEM_EVENT_DTLB_MISS:      ename = "dtlb_miss"; break;
                case MEM_EVENT_MINOR_FAULT:    ename = "minor_fault"; break;
                case MEM_EVENT_MAJOR_FAULT:    ename = "major_fault"; break;
                }
                fprintf(ev_fp,
                        "{\"pid\":%u,\"tid\":%u,\"event_type\":\"%s\",\"ip\":\"0x%llx\",\"count\":%llu}\n",
                        next_key.pid, next_key.tid, ename,
                        (unsigned long long)next_key.ip, (unsigned long long)total);
            }
        }
        key = next_key;
        cur = &key;
    }
    free(vals);
}

static void mkdir_p(const char *path)
{
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    if (len > 0 && tmp[len - 1] == '/')
        tmp[len - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

int main(int argc, char **argv)
{
    pid_t target_pid = 0;
    double window_sec = 1.0;
    int duration_sec = 0;
    const char *output_dir = NULL;
    bool sync_target = false;
    bool emit_events = false;
    uint64_t sample_freq = 4000;

    static struct option long_opts[] = {
        {"pid",         required_argument, 0, 'p'},
        {"window",      required_argument, 0, 'w'},
        {"duration",    required_argument, 0, 'd'},
        {"output",      required_argument, 0, 'o'},
        {"sync-target", no_argument,       0, 's'},
        {"emit-events", no_argument,       0, 'e'},
        {"sample-freq", required_argument, 0, 'f'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "p:w:d:o:sef:", long_opts, NULL)) != -1) {
        switch (opt) {
        case 'p': target_pid = (pid_t)atoi(optarg); break;
        case 'w': window_sec = atof(optarg); break;
        case 'd': duration_sec = atoi(optarg); break;
        case 'o': output_dir = optarg; break;
        case 's': sync_target = true; break;
        case 'e': emit_events = true; break;
        case 'f': sample_freq = (uint64_t)strtoull(optarg, NULL, 10); break;
        default: return 1;
        }
    }

    if (target_pid <= 0 || !output_dir) {
        fprintf(stderr, "Usage: %s --pid <PID> --output <DIR> [--window 1.0] [--duration 0] [--sync-target] [--emit-events]\n", argv[0]);
        return 1;
    }

    mkdir_p(output_dir);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    libbpf_set_print(libbpf_print_fn);

    int nr_cpus = libbpf_num_possible_cpus();
    if (nr_cpus <= 0)
        nr_cpus = 16;

    struct mem_events_bpf *skel = mem_events_bpf__open();
    if (!skel) {
        fprintf(stderr, "Failed to open BPF skeleton\n");
        return 1;
    }

    /* 禁用不需要的探针与未使用的 16MB RingBuffer */
    bpf_map__set_autocreate(skel->maps.events_rb, false);
    if (!emit_events)
        bpf_map__set_max_entries(skel->maps.ip_hotspot_map, 1);

    bpf_program__set_autoload(skel->progs.on_page_fault, false);
    bpf_program__set_autoload(skel->progs.on_llc_load, false);
    bpf_program__set_autoload(skel->progs.on_llc_load_miss, false);
    bpf_program__set_autoload(skel->progs.on_llc_store, false);
    bpf_program__set_autoload(skel->progs.on_dtlb_load, false);
    bpf_program__set_autoload(skel->progs.on_dtlb_store, false);
    bpf_program__set_autoload(skel->progs.on_dtlb_store_miss, false);
    bpf_program__set_autoload(skel->progs.on_itlb_load, false);
    bpf_program__set_autoload(skel->progs.on_itlb_load_miss, false);
    if (!emit_events) {
        bpf_program__set_autoload(skel->progs.on_llc_store_miss, false);
        bpf_program__set_autoload(skel->progs.on_dtlb_load_miss, false);
    }

    if (mem_events_bpf__load(skel) != 0) {
        fprintf(stderr, "Failed to load BPF skeleton\n");
        mem_events_bpf__destroy(skel);
        return 1;
    }

    uint32_t cfg_key = 0;
    struct collector_config cfg = {
        .target_pid = (uint32_t)target_pid,
        .target_tid = 0,
        .window_ns = (uint64_t)(window_sec * 1e9),
        .emit_events = emit_events ? 1 : 0,
        .per_tid = 0,
        .track_children = 1,
    };
    bpf_map__update_elem(skel->maps.config_map, &cfg_key, sizeof(cfg_key),
                         &cfg, sizeof(cfg), BPF_ANY);

    struct bpf_link *tp_link = bpf_program__attach(skel->progs.on_page_fault_tp);
    if (!tp_link) {
        fprintf(stderr, "Failed to attach page_fault_user tracepoint\n");
        mem_events_bpf__destroy(skel);
        return 1;
    }

    /* 硬件 PMU 真计数（perf_event_open） */
    struct pmu_counter ctrs[] = {
        {"cycles",           open_counting_fd(target_pid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES), 0, 0},
        {"instructions",     open_counting_fd(target_pid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS), 0, 0},
        {"llc_loads",        open_counting_fd(target_pid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES), 0, 0},
        {"llc_store_misses", open_counting_fd(target_pid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES), 0, 0},
        {"dtlb_loads",       open_counting_fd(target_pid, PERF_TYPE_HW_CACHE, cache_cfg(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_ACCESS)), 0, 0},
        {"dtlb_load_misses", open_counting_fd(target_pid, PERF_TYPE_HW_CACHE, cache_cfg(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)), 0, 0},
        {"itlb_load_misses", open_counting_fd(target_pid, PERF_TYPE_HW_CACHE, cache_cfg(PERF_COUNT_HW_CACHE_ITLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)), 0, 0},
    };
    const int n_ctrs = (int)(sizeof(ctrs) / sizeof(ctrs[0]));

    struct bpf_link *llc_sample_link = NULL;
    struct bpf_link *dtlb_sample_link = NULL;
    int llc_sfd = -1, dtlb_sfd = -1;
    if (emit_events) {
        llc_sfd = open_sampling_fd(target_pid, -1, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES, sample_freq);
        if (llc_sfd >= 0)
            llc_sample_link = bpf_program__attach_perf_event(skel->progs.on_llc_store_miss, llc_sfd);
        dtlb_sfd = open_sampling_fd(target_pid, -1, PERF_TYPE_HW_CACHE,
                                    cache_cfg(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS),
                                    sample_freq);
        if (dtlb_sfd >= 0)
            dtlb_sample_link = bpf_program__attach_perf_event(skel->progs.on_dtlb_load_miss, dtlb_sfd);
    }

    if (sync_target)
        kill(target_pid, SIGCONT);

    char win_path[512], meta_path[512], ev_path[512];
    snprintf(win_path, sizeof(win_path), "%s/window_metrics.jsonl", output_dir);
    snprintf(meta_path, sizeof(meta_path), "%s/run_metadata.jsonl", output_dir);
    snprintf(ev_path, sizeof(ev_path), "%s/events.jsonl", output_dir);

    FILE *win_fp = fopen(win_path, "w");
    uint64_t start_ns = now_ns();
    uint64_t last_ns = start_ns;
    struct pid_mem_stats prev_stats = {0};
    int stats_fd = bpf_map__fd(skel->maps.pid_stats);
    uint64_t win_idx = 0;

    while (!g_stop) {
        uint64_t sleep_ms = (uint64_t)(window_sec * 1000.0);
        if (sleep_ms < 50)
            sleep_ms = 50;
        for (uint64_t e = 0; e < sleep_ms && !g_stop; e += 50) {
            struct timespec req = {.tv_sec = 0, .tv_nsec = 50 * 1000 * 1000};
            nanosleep(&req, NULL);
            if (kill(target_pid, 0) != 0 && errno == ESRCH)
                break;
        }

        uint64_t cur_ns = now_ns();
        double dt = (double)(cur_ns - last_ns) / 1e9;
        if (dt <= 0.0)
            dt = window_sec;

        struct pid_mem_stats cur_stats;
        sum_percpu_stats(stats_fd, nr_cpus, target_pid, &cur_stats);

        uint64_t d_fault = cur_stats.minor_faults >= prev_stats.minor_faults ? cur_stats.minor_faults - prev_stats.minor_faults : 0;
        uint64_t d_vals[7] = {0};
        for (int i = 0; i < n_ctrs; i++) {
            uint64_t v = read_scaled_counter(ctrs[i].fd);
            if (v >= ctrs[i].prev_val) {
                d_vals[i] = v - ctrs[i].prev_val;
                ctrs[i].prev_val = v;
                ctrs[i].total_val = v;
            }
        }
        prev_stats = cur_stats;
        last_ns = cur_ns;

        if (win_fp) {
            double ipc = d_vals[0] > 0 ? (double)d_vals[1] / (double)d_vals[0] : 0.0;
            double llc_mpki = d_vals[1] > 0 ? (double)d_vals[3] * 1000.0 / (double)d_vals[1] : 0.0;
            double dtlb_mpki = d_vals[1] > 0 ? (double)d_vals[5] * 1000.0 / (double)d_vals[1] : 0.0;
            fprintf(win_fp,
                    "{\"window_idx\":%llu,\"pid\":%d,\"duration_sec\":%.4f,"
                    "\"cycles\":%llu,\"instructions\":%llu,\"llc_loads\":%llu,\"llc_store_misses\":%llu,"
                    "\"dtlb_loads\":%llu,\"dtlb_misses\":%llu,\"itlb_load_misses\":%llu,"
                    "\"minor_faults\":%llu,\"ipc\":%.4f,\"llc_mpki\":%.4f,\"dtlb_mpki\":%.4f}\n",
                    (unsigned long long)win_idx++, (int)target_pid, dt,
                    (unsigned long long)d_vals[0], (unsigned long long)d_vals[1],
                    (unsigned long long)d_vals[2], (unsigned long long)d_vals[3],
                    (unsigned long long)d_vals[4], (unsigned long long)d_vals[5],
                    (unsigned long long)d_vals[6], (unsigned long long)d_fault,
                    ipc, llc_mpki, dtlb_mpki);
            fflush(win_fp);
        }

        if (kill(target_pid, 0) != 0 && errno == ESRCH)
            break;
        if (duration_sec > 0 && (double)(cur_ns - start_ns) / 1e9 >= duration_sec)
            break;
    }

    if (win_fp)
        fclose(win_fp);

    FILE *meta_fp = fopen(meta_path, "w");
    if (meta_fp) {
        double total_sec = (double)(now_ns() - start_ns) / 1e9;
        fprintf(meta_fp,
                "{\"backend\":\"libbpf_core\",\"pid\":%d,\"emit_events\":%s,\"duration_sec\":%.4f,"
                "\"cycles\":%llu,\"instructions\":%llu,\"llc_store_misses\":%llu,\"dtlb_misses\":%llu,\"minor_faults\":%llu}\n",
                (int)target_pid, emit_events ? "true" : "false", total_sec,
                (unsigned long long)ctrs[0].total_val, (unsigned long long)ctrs[1].total_val,
                (unsigned long long)ctrs[3].total_val, (unsigned long long)ctrs[5].total_val,
                (unsigned long long)prev_stats.minor_faults);
        fclose(meta_fp);
    }

    if (emit_events) {
        FILE *ev_fp = fopen(ev_path, "w");
        if (ev_fp) {
            export_ip_hotspots(bpf_map__fd(skel->maps.ip_hotspot_map), nr_cpus, ev_fp);
            fclose(ev_fp);
        }
    }

    for (int i = 0; i < n_ctrs; i++) {
        if (ctrs[i].fd >= 0)
            close(ctrs[i].fd);
    }
    if (llc_sample_link)
        bpf_link__destroy(llc_sample_link);
    if (dtlb_sample_link)
        bpf_link__destroy(dtlb_sample_link);
    if (llc_sfd >= 0)
        close(llc_sfd);
    if (dtlb_sfd >= 0)
        close(dtlb_sfd);
    bpf_link__destroy(tp_link);
    mem_events_bpf__destroy(skel);
    return 0;
}
