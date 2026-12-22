/* Minimal stand-in for <openssl/sha.h> on macOS, backed by CommonCrypto
 * (corecrypto, which uses the ARMv8 SHA-2 instructions on Apple silicon).
 * The XMSS reference implementation only needs one-shot SHA256 and SHA512. */
#ifndef XMSS_SHIM_OPENSSL_SHA_H
#define XMSS_SHIM_OPENSSL_SHA_H

#include <stddef.h>
#include <CommonCrypto/CommonDigest.h>

static inline unsigned char *SHA256(const unsigned char *d, size_t n, unsigned char *md)
{
    CC_SHA256(d, (CC_LONG)n, md);
    return md;
}

static inline unsigned char *SHA512(const unsigned char *d, size_t n, unsigned char *md)
{
    CC_SHA512(d, (CC_LONG)n, md);
    return md;
}

#endif
