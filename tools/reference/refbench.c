/*
 * Benchmark of the XMSS reference implementation
 * (https://github.com/XMSS/xmss-reference), printing one JSON line in the
 * same format as `xmss-bench bench`.
 *
 * Built twice by tools/reference/build.sh: against xmss_core.c ("ref",
 * recomputes the authentication path for every signature) and against
 * xmss_core_fast.c ("ref-fast", BDS traversal with k = 0).
 *
 * Usage: refbench <parameter set> <signatures> <verifications>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

#include "params.h"
#include "xmss.h"

#ifndef IMPL_NAME
#define IMPL_NAME "ref"
#endif

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: refbench <params> <sigs> <verifies>\n");
        return 2;
    }
    const char *name = argv[1];
    unsigned long sigs = strtoul(argv[2], 0, 10), verifies = strtoul(argv[3], 0, 10);
    int mt = strncmp(name, "XMSSMT", 6) == 0;
    uint32_t oid;
    xmss_params p;
    if (mt ? xmssmt_str_to_oid(&oid, name) : xmss_str_to_oid(&oid, name)) return 1;
    if (mt ? xmssmt_parse_oid(&p, oid) : xmss_parse_oid(&p, oid)) return 1;
    if (sigs > (1ULL << p.full_height) - 1) sigs = (1ULL << p.full_height) - 1;

    unsigned char *pk = malloc(XMSS_OID_LEN + p.pk_bytes);
    unsigned char *sk = malloc(XMSS_OID_LEN + p.sk_bytes);
    unsigned long keep = verifies ? (verifies < 64 ? verifies : 64) : 1;
    if (sigs > 0 && keep > sigs) keep = sigs; /* verify only signatures that exist */
    unsigned char **sm = malloc(keep * sizeof *sm);
    unsigned long long *smlen = malloc(keep * sizeof *smlen);
    for (unsigned long i = 0; i < keep; i++) sm[i] = malloc(p.sig_bytes + 64);
    unsigned char *tmp_sm = malloc(p.sig_bytes + 64);
    unsigned char *mout = malloc(p.sig_bytes + 64);
    double *lat = malloc((sigs ? sigs : 1) * sizeof *lat);

    double t = now();
    if (mt) xmssmt_keypair(pk, sk, oid); else xmss_keypair(pk, sk, oid);
    double keygen = now() - t;

    char msg[64];
    double t_all = now();
    for (unsigned long i = 0; i < sigs; i++) {
        int mlen = snprintf(msg, sizeof msg, "benchmark message %lu", i);
        unsigned char *out = i < keep ? sm[i] : tmp_sm;
        unsigned long long len;
        double t0 = now();
        int r = mt ? xmssmt_sign(sk, out, &len, (unsigned char *)msg, mlen)
                   : xmss_sign(sk, out, &len, (unsigned char *)msg, mlen);
        lat[i] = (now() - t0) * 1e6;
        if (r) { fprintf(stderr, "sign failed\n"); return 1; }
        if (i < keep) smlen[i] = len;
    }
    double sign_wall = now() - t_all;

    double vsum = 0;
    double *vlat = malloc((verifies ? verifies : 1) * sizeof *vlat);
    for (unsigned long i = 0; i < verifies; i++) {
        unsigned long k = i % keep;
        unsigned long long mlen;
        double t0 = now();
        int r = mt ? xmssmt_sign_open(mout, &mlen, sm[k], smlen[k], pk)
                   : xmss_sign_open(mout, &mlen, sm[k], smlen[k], pk);
        vlat[i] = (now() - t0) * 1e6;
        vsum += vlat[i];
        if (r) { fprintf(stderr, "verify failed\n"); return 1; }
    }

    double ssum = 0;
    for (unsigned long i = 0; i < sigs; i++) ssum += lat[i];
    qsort(lat, sigs, sizeof *lat, cmp);
    qsort(vlat, verifies ? verifies : 1, sizeof *vlat, cmp);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    unsigned long long rss = (unsigned long long)ru.ru_maxrss;
#ifndef __APPLE__
    rss *= 1024;
#endif
    printf("{\"impl\":\"%s\",\"params\":\"%s\",\"threads\":1,\"keygen_s\":%.4f,\"sigs\":%lu,"
           "\"sign_mean_us\":%.1f,\"sign_p50_us\":%.1f,\"sign_p99_us\":%.1f,\"sign_max_us\":%.1f,"
           "\"sign_throughput_per_s\":%.1f,\"verifies\":%lu,\"verify_mean_us\":%.1f,\"verify_p50_us\":%.1f,"
           "\"key_heap_bytes\":%llu,\"peak_rss_bytes\":%llu}\n",
           IMPL_NAME, name, keygen, sigs, sigs ? ssum / sigs : 0.0, sigs ? lat[sigs / 2] : 0.0,
           sigs ? lat[(unsigned long)((sigs - 1) * 0.99 + 0.5)] : 0.0, sigs ? lat[sigs - 1] : 0.0,
           sigs / sign_wall, verifies, verifies ? vsum / verifies : 0.0, verifies ? vlat[verifies / 2] : 0.0,
           (unsigned long long)(XMSS_OID_LEN + p.sk_bytes), rss);
    return 0;
}
