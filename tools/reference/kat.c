/*
 * Known-answer generator built on the XMSS reference implementation
 * (https://github.com/XMSS/xmss-reference, slow core).
 *
 * For each requested parameter set and index it derives a key from the
 * seed 0, 1, 2, ..., 3n-1, signs the message "XMSS KAT <idx>" at that index
 * and prints one line:
 *
 *   <name> <idx> <public key hex (root || PUB_SEED)> <SHA-256 of signature, hex>
 *
 * Usage: kat <name> <idx> [<idx> ...]
 *        kat --full <name> <idx>     (prints the whole signature in hex)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <CommonCrypto/CommonDigest.h>

#include "params.h"
#include "utils.h"
#include "xmss_core.h"

static void hex(const unsigned char *b, size_t n)
{
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
}

static int run(const char *name, unsigned long long idx, int full)
{
    xmss_params p;
    uint32_t oid;
    int mt = strncmp(name, "XMSSMT", 6) == 0;
    if (mt ? xmssmt_str_to_oid(&oid, name) : xmss_str_to_oid(&oid, name)) return 1;
    if (mt ? xmssmt_parse_oid(&p, oid) : xmss_parse_oid(&p, oid)) return 1;

    unsigned char *seed = malloc(3 * p.n);
    unsigned char *pk = malloc(p.pk_bytes);
    unsigned char *sk = malloc(p.sk_bytes);
    char msg[64];
    int mlen = snprintf(msg, sizeof msg, "XMSS KAT %llu", idx);
    unsigned char *sm = malloc(p.sig_bytes + mlen);
    unsigned long long smlen;

    for (unsigned i = 0; i < 3 * p.n; i++) seed[i] = (unsigned char)i;
    xmssmt_core_seed_keypair(&p, pk, sk, seed);
    ull_to_bytes(sk, p.index_bytes, idx);
    if (mt) xmssmt_core_sign(&p, sk, sm, &smlen, (unsigned char *)msg, mlen);
    else xmss_core_sign(&p, sk, sm, &smlen, (unsigned char *)msg, mlen);

    if (full) {
        hex(sm, p.sig_bytes);
        printf("\n");
    } else {
        unsigned char d[32];
        CC_SHA256(sm, (CC_LONG)p.sig_bytes, d);
        printf("%s %llu ", name, idx);
        hex(pk, p.pk_bytes);
        printf(" ");
        hex(d, 32);
        printf("\n");
    }
    fflush(stdout);
    free(seed); free(pk); free(sk); free(sm);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && strcmp(argv[1], "--full") == 0)
        return run(argv[2], strtoull(argv[3], 0, 0), 1);
    if (argc < 3) {
        fprintf(stderr, "usage: kat <name> <idx>... | kat --full <name> <idx>\n");
        return 2;
    }
    for (int i = 2; i < argc; i++)
        if (run(argv[1], strtoull(argv[i], 0, 0), 0)) {
            fprintf(stderr, "unknown parameter set %s\n", argv[1]);
            return 1;
        }
    return 0;
}
