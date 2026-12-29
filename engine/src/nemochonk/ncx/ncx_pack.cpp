#include "ncx_pack.hpp"
#include "ncx_gguf_prior.hpp"
#include "../nc_gguf.hpp"  // shard resolution and the checked GGUF MXFP4_BLK -> OCP layout conversion

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <functional>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "zstd.h"

namespace ncx {

// ------------------------------- JSON -------------------------------
namespace {
struct P {
    const char* s;
    const char* e;
    std::string err;
    void ws() { while (s < e && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t')) ++s; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }
    bool lit(const char* w) {
        size_t n = std::strlen(w);
        if ((size_t)(e - s) >= n && std::memcmp(s, w, n) == 0) { s += n; return true; }
        return false;
    }
    bool str(std::string& out) {
        if (s >= e || *s != '"') return fail("string expected");
        ++s;
        out.clear();
        while (s < e && *s != '"') {
            if (*s == '\\') {
                ++s;
                if (s >= e) return fail("bad escape");
                switch (*s) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case '/': out += '/'; break;
                    case '\\': out += '\\'; break;
                    case '"': out += '"'; break;
                    case 'u': {
                        if (e - s < 5) return fail("bad \\u");
                        unsigned cp = (unsigned)std::strtoul(std::string(s + 1, 4).c_str(), nullptr, 16);
                        s += 4;
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
                        break;
                    }
                    default: out += *s;
                }
                ++s;
            } else out += *s++;
        }
        if (s >= e) return fail("unterminated string");
        ++s;
        return true;
    }
    bool val(Json& j) {
        ws();
        if (s >= e) return fail("eof");
        char c = *s;
        if (c == '{') {
            ++s; j.type = Json::Obj;
            ws();
            if (s < e && *s == '}') { ++s; return true; }
            while (true) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (s >= e || *s != ':') return fail("':' expected");
                ++s;
                Json v;
                if (!val(v)) return false;
                j.obj.emplace_back(std::move(k), std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == '}') { ++s; return true; }
                return fail("',' or '}' expected");
            }
        }
        if (c == '[') {
            ++s; j.type = Json::Arr;
            ws();
            if (s < e && *s == ']') { ++s; return true; }
            while (true) {
                Json v;
                if (!val(v)) return false;
                j.arr.push_back(std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == ']') { ++s; return true; }
                return fail("',' or ']' expected");
            }
        }
        if (c == '"') { j.type = Json::Str; return str(j.str); }
        if (lit("true")) { j.type = Json::Bool; j.b = true; return true; }
        if (lit("false")) { j.type = Json::Bool; j.b = false; return true; }
        if (lit("null")) { j.type = Json::Null; return true; }
        if (lit("NaN")) { j.type = Json::Num; j.num = 0; return true; }
        if (lit("Infinity")) { j.type = Json::Num; j.num = 1e300; return true; }
        if (lit("-Infinity")) { j.type = Json::Num; j.num = -1e300; return true; }
        char* endp = nullptr;
        double d = std::strtod(s, &endp);
        if (endp == s) return fail("number expected");
        s = endp;
        j.type = Json::Num; j.num = d;
        return true;
    }
};
}  // namespace

bool json_parse(const char* s, size_t n, Json& out, std::string& err) {
    P p{s, s + n, {}};
    out = Json();
    if (!p.val(out)) { err = "json: " + p.err; return false; }
    return true;
}

int code_from_name(const std::string& n) {
    if (n == "S2_K") return C_S2_K;
    if (n == "S3_K") return C_S3_K;
    if (n == "S4_K") return C_S4_K;
    if (n == "S5_K") return C_S5_K;
    if (n == "S6_K") return C_S6_K;
    if (n == "S2_E8P") return C_S2_E8P;
    if (n == "S8_K") return C_S8_K;
    if (n == "MXFP4") return C_MXFP4;
    if (n == "BF16") return C_BF16;
    if (n == "F32") return C_F32;
    if (n == "I32") return C_I32;
    if (n == "I16") return C_I16;
    if (n == "U16") return C_U16;
    if (n == "U8") return C_U8;
    if (n == "IQ1_S") return C_IQ1_S;
    if (n == "IQ1_M") return C_IQ1_M;
    if (n == "IQ2_XXS") return C_IQ2_XXS;
    if (n == "IQ2_XS") return C_IQ2_XS;
    if (n == "IQ2_S") return C_IQ2_S;
    if (n == "IQ3_XXS") return C_IQ3_XXS;
    if (n == "IQ3_S") return C_IQ3_S;
    if (n == "IQ4_XS") return C_IQ4_XS;
    if (n == "Q4_K") return C_Q4_K;
    if (n == "Q8_0") return C_Q8_0;
    return 0;
}

uint64_t matrix_bytes(int code, uint64_t rows, uint64_t cols) {
    const uint64_t n = rows * cols;
    switch (code) {
        case C_S2_K: case C_S2_E8P: return n / 256 * 70;
        case C_S3_K: return n / 256 * 102;
        case C_S4_K: return n / 256 * 134;
        case C_S5_K: return n / 256 * 166;
        case C_S6_K: return n / 256 * 198;
        case C_S8_K: return n / 256 * 262;
        case C_MXFP4: return n / 2 + n / 32;
        case C_BF16: case C_I16: case C_U16: return n * 2;
        case C_F32: case C_I32: return n * 4;
        case C_U8: return n;
        case C_IQ1_S:   return n / 256 * 50;
        case C_IQ1_M:   return n / 256 * 56;
        case C_IQ2_XXS: return n / 256 * 66;
        case C_IQ2_XS:  return n / 256 * 74;
        case C_IQ2_S:   return n / 256 * 82;
        case C_IQ3_XXS: return n / 256 * 98;
        case C_IQ3_S:   return n / 256 * 110;
        case C_IQ4_XS:  return n / 256 * 136;
        case C_Q4_K:    return n / 256 * 144;
        case C_Q8_0:    return n / 32 * 34;
#if defined(STRATA_USE_HIP)
        case C_R4_IQ3S:
        case C_R4_IQ3XXS:
        case C_R4_IQ2_32:
        case C_R4_IQ2_16:
        case C_R4_IQ1_16:
        case C_R4_IQ1_32: return n / 256 * 144;
#else
        case C_R4_IQ3S_32: case C_R4_IQ3XXS_32: case C_R4_IQ2_32:
        case C_R4_IQ1_32:  case C_R4_IQ2_16:    case C_R4_IQ1_16:
            return n / 256 * 144;
#endif
        default: return 0;
    }
}

static uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

#if defined(_WIN32)
// P27 Windows parallel multi-handle reader: calling ReadFile concurrently on a single synchronous HANDLE
// serializes inside the NT kernel file-object lock. Acquire an exclusive HANDLE per reader thread from
// Pack::win_pool (opened with FILE_FLAG_SEQUENTIAL_SCAN) and return it on exit.
static bool win_pread_handle(HANDLE hf, void* dst, uint64_t off, uint64_t n) {
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        const DWORD want = (DWORD)std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!::ReadFile(hf, d, want, &got, &ov) || got == 0) return false;
        d += got;
        off += got;
        n -= got;
    }
    return true;
}

struct WinHandleLease {
    const Pack* p;
    HANDLE hf = INVALID_HANDLE_VALUE;
    bool owned = false;
    explicit WinHandleLease(const Pack* pack) : p(pack) {
        {
            std::lock_guard<std::mutex> lk(p->win_pool_mu);
            if (!p->win_pool.empty()) {
                hf = (HANDLE)p->win_pool.back();
                p->win_pool.pop_back();
                owned = true;
                return;
            }
        }
        HANDLE h = ::CreateFileA(p->path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            hf = h;
            owned = true;
        } else {
            hf = (HANDLE)p->win_file;
            owned = false;
        }
    }
    ~WinHandleLease() {
        if (owned && hf != INVALID_HANDLE_VALUE) {
            std::lock_guard<std::mutex> lk(p->win_pool_mu);
            p->win_pool.push_back((void*)hf);
        }
    }
};

bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    WinHandleLease lease(this);
    return win_pread_handle(lease.hf, dst, off, n);
}
static void* anon_alloc(uint64_t n) { return ::VirtualAlloc(nullptr, (SIZE_T)n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
static void anon_free(void* p, uint64_t) { if (p) ::VirtualFree(p, 0, MEM_RELEASE); }
#else
static void* anon_alloc(uint64_t n) {
    void* m = mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}
static void anon_free(void* p, uint64_t n) { if (p) munmap(p, (size_t)n); }
bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        ssize_t r = ::pread(fd, d, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
}
#endif

bool Pack::pread_shard(int shard_idx, void* dst, uint64_t off, uint64_t n) const {
    if (shard_idx < 0 || (size_t)shard_idx >= shards.size()) return false;
    const Shard& s = shards[(size_t)shard_idx];
    if (off > s.size || n > s.size - off) return false;
#if defined(_WIN32)
    return win_pread_handle((HANDLE)s.win_file, dst, off, n);
#else
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        ssize_t r = ::pread(s.fd, d, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
#endif
}

const uint8_t* Pack::expert_ptr(const Expert& x, bool w2) const {
    if (x.gguf_mxfp4_blk) return nullptr;
    const int si = w2 ? x.w2_shard_idx : x.w1_shard_idx;
    const uint64_t off = w2 ? x.w2_file_off : x.off;
    if (si >= 0) {
        if ((size_t)si >= shards.size() || !shards[(size_t)si].map) return nullptr;
        return shards[(size_t)si].map + off;
    }
    return map + off;
}

bool Pack::pread_expert(const Expert& x, void* dst) const {
    auto read_part = [&](int shard_idx, uint64_t off, void* out, uint64_t n) -> bool {
        return shard_idx >= 0 ? pread_shard(shard_idx, out, off, n) : pread_all(out, off, n);
    };
    uint8_t* d = (uint8_t*)dst;
    if (x.gguf_mxfp4_blk) {
        if (x.c1 != C_MXFP4 || x.c2 != C_MXFP4) return false;
        std::vector<uint8_t> w1(x.w1_raw_bytes), w2(x.w2_raw_bytes);
        if (!read_part(x.w1_shard_idx, x.off, w1.data(), w1.size()) ||
            !read_part(x.w2_shard_idx, x.w2_file_off, w2.data(), w2.size())) return false;
        std::memset(d, 0, x.bytes);
        // Native OCP MXFP4 is [packed nibbles for all rows][UE8M0 scales for all rows].
        strata::nemochonk::nc_dq::convert_mxfp4_blk_to_ocp(w1.data(), d, d + (size_t)4096 * (768 / 2), 4096, 768);
        strata::nemochonk::nc_dq::convert_mxfp4_blk_to_ocp(w2.data(), d + x.w2off,
                                                           d + x.w2off + (size_t)768 * (4096 / 2), 768, 4096);
        return true;
    }
    if (!is_gguf) return pread_all(d, x.off, x.bytes);
    if (!read_part(x.w1_shard_idx, x.off, d, x.w1_raw_bytes)) return false;
    if (x.w2off > x.w1_raw_bytes) std::memset(d + x.w1_raw_bytes, 0, x.w2off - x.w1_raw_bytes);
    if (!read_part(x.w2_shard_idx, x.w2_file_off, d + x.w2off, x.w2_raw_bytes)) return false;
    const uint32_t tail = x.w2off + x.w2_raw_bytes;
    if (x.bytes > tail) std::memset(d + tail, 0, x.bytes - tail);
    return true;
}

bool Pack::read_sec1(std::string& err, int threads) {
    if (is_gguf) return true;
    if (sec1buf) return true;
    void* m = anon_alloc(sec_len[1]);
    if (m == nullptr) { err = "cannot allocate Section 1 buffer"; return false; }
    const uint64_t CH = 64ull << 20;
    std::vector<std::thread> th;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> ok{true};
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&]() {
            while (true) {
                const uint64_t o = next.fetch_add(CH);
                if (o >= sec_len[1]) break;
                const uint64_t n = std::min<uint64_t>(CH, sec_len[1] - o);
                if (!pread_all((uint8_t*)m + o, sec_off[1] + o, n)) ok = false;
            }
        });
    for (auto& x : th) x.join();
    if (!ok) { anon_free(m, sec_len[1]); err = "Section 1 read failed"; return false; }
    sec1buf = (uint8_t*)m;
    return true;
}

void Pack::release_sec1() {
    if (sec1buf) anon_free(sec1buf, sec_len[1]);
    sec1buf = nullptr;
}

void Pack::close() {
    release_sec1();
    synth_bufs.clear();
    const bool had_gguf = is_gguf;
    is_gguf = false;
#if defined(_WIN32)
    // Pooled handles belong to the legacy single-file path; never share them between GGUF shards.
    {
        std::lock_guard<std::mutex> lk(win_pool_mu);
        for (void* h : win_pool) if (h) ::CloseHandle((HANDLE)h);
        win_pool.clear();
    }
#endif
    if (had_gguf) {
        for (auto& s : shards) {
#if defined(_WIN32)
            if (s.map) ::UnmapViewOfFile(s.map);
            if (s.win_map) ::CloseHandle((HANDLE)s.win_map);
            if (s.win_file) ::CloseHandle((HANDLE)s.win_file);
#else
            if (s.map) munmap((void*)s.map, s.size);
            if (s.fd >= 0) ::close(s.fd);
#endif
        }
    } else {
#if defined(_WIN32)
        if (map) ::UnmapViewOfFile(map);
        if (win_map) ::CloseHandle((HANDLE)win_map);
        if (win_file) ::CloseHandle((HANDLE)win_file);
#else
        if (map) munmap((void*)map, size);
        if (fd >= 0) ::close(fd);
#endif
    }
    shards.clear();
    map = nullptr;
    size = 0;
    fd = -1;
    win_file = nullptr;
    win_map = nullptr;
    tensors.clear();
    index.clear();
    layer_ids.clear();
    moe_ids.clear();
    experts.clear();
    s5.clear();
    s5_blob = nullptr;
    s5_x_off = 0;
    have_e8p = false;
    sec_off[0] = sec_off[1] = sec_off[2] = sec_off[3] = sec_off[4] = sec_off[5] = 0;
    sec_len[0] = sec_len[1] = sec_len[2] = sec_len[3] = sec_len[4] = sec_len[5] = 0;
    manifest_text.clear();
    manifest = Json();
}

bool Pack::open(const std::string& p, std::string& err) {
    close();
    path = p;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) || strata::nemochonk::NcGgufDir::is_gguf_path(path)) {
        return open_gguf(err);
    }
#if defined(_WIN32)
    HANDLE hf = ::CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "cannot open " + p; return false; }
    win_file = hf;
    LARGE_INTEGER li;
    if (!::GetFileSizeEx(hf, &li)) { err = "stat failed"; return false; }
    size = (uint64_t)li.QuadPart;
    HANDLE hm = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) { err = "CreateFileMapping failed"; return false; }
    win_map = hm;
    void* m = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (m == nullptr) { err = "MapViewOfFile failed"; return false; }
    map = (const uint8_t*)m;
#else
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { err = "stat failed"; return false; }
    size = (uint64_t)st.st_size;
    void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { err = "mmap failed"; return false; }
    map = (const uint8_t*)m;
#if defined(POSIX_FADV_SEQUENTIAL)
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#elif defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#endif
#endif
    if (size >= 32 && std::memcmp(map, "GGUF", 4) == 0) {
        close();  // open_gguf maps every shard itself, including extensionless single-file inputs
        return open_gguf(err);
    }
    if (size < 16384 || std::memcmp(map, "STRATA\0\1", 8) != 0) { err = "not a .strata or .gguf file"; return false; }
    profile = rd16(map + 12);
    const int nsec = rd16(map + 14);
    if (nsec != 6 || rd64(map + 0x10) >= 4096) { err = "unexpected section table (nsec=" + std::to_string(nsec) + ")"; return false; }
    for (int i = 0; i < 6; ++i) {
        const uint8_t* e = map + 0x20 + 64 * i;
        sec_off[i] = rd64(e);
        sec_len[i] = rd64(e + 8);
        if (sec_off[i] + sec_len[i] > size) { err = "section " + std::to_string(i) + " beyond end of file"; return false; }
    }
    // Section 0: zstd manifest (+ skippable padding frame)
    {
        const uint8_t* s0 = map + sec_off[0];
        size_t csz = ZSTD_findFrameCompressedSize(s0, (size_t)sec_len[0]);
        if (ZSTD_isError(csz)) { err = "zstd frame size error"; return false; }
        unsigned long long dsz = ZSTD_getFrameContentSize(s0, csz);
        std::string out;
        if (dsz == ZSTD_CONTENTSIZE_UNKNOWN || dsz == ZSTD_CONTENTSIZE_ERROR) dsz = 64ull << 20;
        out.resize((size_t)dsz);
        size_t r = ZSTD_decompress(&out[0], out.size(), s0, csz);
        if (ZSTD_isError(r)) { err = std::string("zstd: ") + ZSTD_getErrorName(r); return false; }
        out.resize(r);
        manifest_text = std::move(out);
        if (!json_parse(manifest_text.data(), manifest_text.size(), manifest, err)) return false;
    }
    if (const Json* a = manifest.get("all_megatron_layer_ids")) for (auto& v : a->arr) layer_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("moe_layer_ids")) for (auto& v : a->arr) moe_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("num_experts_per_layer")) n_experts = (int)a->i64();
    else if (const Json* a2 = manifest.get("num_experts")) n_experts = (int)a2->i64();  // DMTP5 pack
    if (moe_ids.empty() && n_experts > 0 && sec_len[3] > 0) moe_ids.push_back(0);  // single MTP MoE block
    // Section 1 trunk tensors
    if (const Json* tt = manifest.get("trunk_tensors")) {
        for (auto& j : tt->arr) {
            Tensor t;
            if (const Json* v = j.get("name")) t.name = v->str;
            if (const Json* v = j.get("format")) t.fmt = v->str;
            t.code = code_from_name(t.fmt);
            if (const Json* v = j.get("shape")) for (auto& d : v->arr) t.shape.push_back(d.i64());
            if (const Json* v = j.get("offset")) t.off = sec_off[1] + (uint64_t)v->i64();
            if (const Json* v = j.get("bytes")) t.bytes = (uint64_t)v->i64();
            if (const Json* v = j.get("fwht128")) t.fwht = v->b;
            if (t.off + t.bytes > size) { err = "tensor " + t.name + " beyond end of file"; return false; }
            index[t.name] = (int)tensors.size();
            tensors.push_back(std::move(t));
        }
    }
    if (const Tensor* e8 = find("sq.e8p_tables")) {
        if (e8->bytes == sizeof(e8p)) { std::memcpy(e8p, map + e8->off, sizeof(e8p)); have_e8p = true; }
    }
    // Section 3 expert directory (32 B records) - only when the pack has routed experts
    if (n_experts > 0 && !moe_ids.empty() && sec_len[3] > 0) {
        const size_t n = moe_ids.size() * (size_t)n_experts;
        if (sec_len[3] < n * 32) { err = "expert directory too small"; return false; }
        experts.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* r = map + sec_off[3] + i * 32;
            Expert& x = experts[i];
            x.c1 = r[2]; x.c2 = r[3];
            x.flags = rd16(r + 6);
            x.off = sec_off[4] + rd64(r + 8);
            x.bytes = rd32(r + 0x10);
            x.w2off = rd32(r + 0x14);
            x.w2_file_off = x.off + x.w2off;
            x.w1_raw_bytes = x.w2off;
            x.w2_raw_bytes = x.bytes - x.w2off;
            x.lid = rd32(r + 0x18);
            uint32_t pb = rd32(r + 0x1C);
            std::memcpy(&x.p_hit, &pb, 4);
            if (x.off + x.bytes > sec_off[4] + sec_len[4]) { err = "expert slab beyond Section 4"; return false; }
        }
    }
    // nc-vast: the routing prior used for the residency order is the Section 2 blob `strp_prior_f32` (float32 [moe layers x experts],
    // listed in the manifest's section2_preknowing / section2_layout / section2_tensors); Section 3 bytes 0x18..0x1F are byte lengths,
    // not a probability. A bare float32[experts] Section 2 is the DMTP5 pack's prior.
    if (!experts.empty() && sec_len[2] > 0) {
        const uint64_t need = (uint64_t)experts.size() * 4;
        const Json* s2 = manifest.get("section2_preknowing");
        if (!s2) s2 = manifest.get("section2_layout");
        if (!s2) s2 = manifest.get("section2_tensors");
        bool done = false;
        auto try_blob = [&](const Json& item, const std::string& name) {
            if (name != "strp_prior_f32") return;
            const Json* of = item.get("offset");
            const Json* by = item.get("bytes");
            const uint64_t o = of ? (uint64_t)of->i64() : 0, nb = by ? (uint64_t)by->i64() : 0;
            if (nb != need || o + nb > sec_len[2]) return;
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + o + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        };
        if (s2) {
            if (s2->type == Json::Arr) {
                for (auto& item : s2->arr) if (const Json* nm = item.get("name")) try_blob(item, nm->str);
            } else if (s2->type == Json::Obj) {
                for (auto& kv : s2->obj) try_blob(kv.second, kv.first);
            }
        } else if (sec_len[2] >= need && n_experts > 0 && moe_ids.size() == 1) {
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        }
        std::fprintf(stderr, "[ncx] routing prior: %s\n", done ? "Section 2 strp_prior_f32" : "NOT FOUND (Section 3 aux field, unreliable)");
    }
    // Section 5: u32 json_len + json + blob
    if (sec_len[5] > 4) {
        const uint8_t* s5p = map + sec_off[5];
        uint32_t jl = rd32(s5p);
        if (jl > 0 && jl < sec_len[5]) {
            Json h;
            std::string e2;
            if (json_parse((const char*)s5p + 4, jl, h, e2)) {
                s5_blob = s5p + 4 + jl;
                if (const Json* x = h.get("x_offset")) s5_x_off = (uint64_t)x->i64();
                if (const Json* rs = h.get("records")) {
                    for (auto& r : rs->arr) {
                        S5Record s;
                        if (const Json* v = r.get("code")) s.code = v->str;
                        if (const Json* v = r.get("code_id")) s.code_id = (int)v->i64();
                        if (const Json* v = r.get("n_elems")) s.n_elems = (int)v->i64();
                        if (const Json* v = r.get("enc_offset")) s.enc_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("enc_bytes")) s.enc_bytes = (uint64_t)v->i64();
                        if (const Json* v = r.get("dec_f16_offset")) s.dec_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("dot_f32")) s.dot_f32 = v->num;
                        if (const Json* v = r.get("dot_fwht128")) s.dot_fwht = v->num;
                        s5.push_back(s);
                    }
                }
            }
        }
    }
    return true;
}

static int gguf_type_to_ncx_code(uint32_t gt) {
    switch (gt) {
        case 0:  return C_F32;
        case 8:  return C_Q8_0;
        case 12: return C_Q4_K;
        case 16: return C_IQ2_XXS;
        case 17: return C_IQ2_XS;
        case 18: return C_IQ3_XXS;
        case 19: return C_IQ1_S;
        case 21: return C_IQ3_S;
        case 22: return C_IQ2_S;
        case 23: return C_IQ4_XS;
        case 29: return C_IQ1_M;
        case 30: return C_BF16;
        case 39: return C_MXFP4;  // GGUF MXFP4_BLK; converted to native OCP layout by pread_expert
        default: return 0;
    }
}

static const char* ncx_code_name(int c) {
    switch (c) {
        case C_F32: return "F32";
        case C_BF16: return "BF16";
        case C_Q8_0: return "Q8_0";
        case C_MXFP4: return "MXFP4";
        case C_Q4_K: return "Q4_K";
        case C_IQ1_S: return "IQ1_S";
        case C_IQ1_M: return "IQ1_M";
        case C_IQ2_XXS: return "IQ2_XXS";
        case C_IQ2_XS: return "IQ2_XS";
        case C_IQ2_S: return "IQ2_S";
        case C_IQ3_XXS: return "IQ3_XXS";
        case C_IQ3_S: return "IQ3_S";
        case C_IQ4_XS: return "IQ4_XS";
        default: return "UNKNOWN";
    }
}

bool Pack::open_gguf(std::string& err) {
    is_gguf = true;
    // NcGgufDir resolves both directory inputs and -NNNNN-of-MMMMM.gguf patterns. We use its
    // metadata/path result, but keep ncx's codec mapping for every GGUF quantization type.
    strata::nemochonk::NcGgufDir dir;
    if (!dir.open(path, err)) return false;
    const std::vector<std::string>& paths = dir.shard_paths();
    if (paths.empty()) { err = "no GGUF shards found"; return false; }
    shards.resize(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        Shard& s = shards[i];
        s.path = paths[i];
#if defined(_WIN32)
        HANDLE hf = ::CreateFileA(s.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hf == INVALID_HANDLE_VALUE) { err = "cannot open " + s.path; close(); return false; }
        s.win_file = hf;
        LARGE_INTEGER li;
        if (!::GetFileSizeEx(hf, &li)) { err = "stat failed: " + s.path; close(); return false; }
        s.size = (uint64_t)li.QuadPart;
        HANDLE hm = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (hm == nullptr) { err = "CreateFileMapping failed: " + s.path; close(); return false; }
        s.win_map = hm;
        void* m = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (m == nullptr) { err = "MapViewOfFile failed: " + s.path; close(); return false; }
        s.map = (const uint8_t*)m;
#else
        s.fd = ::open(s.path.c_str(), O_RDONLY);
        if (s.fd < 0) { err = "cannot open " + s.path; close(); return false; }
        struct stat st;
        if (fstat(s.fd, &st) != 0) { err = "stat failed: " + s.path; close(); return false; }
        s.size = (uint64_t)st.st_size;
        void* m = mmap(nullptr, s.size, PROT_READ, MAP_SHARED, s.fd, 0);
        if (m == MAP_FAILED) { err = "mmap failed: " + s.path; close(); return false; }
        s.map = (const uint8_t*)m;
        posix_fadvise(s.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    // Keep the old fields as aliases for diagnostics and the single-shard GGUF paths.
    map = shards[0].map;
    size = shards[0].size;
    fd = shards[0].fd;
    win_file = shards[0].win_file;
    win_map = shards[0].win_map;

    int n_blocks = 40;
    n_experts = 512;
    if (const auto* v = dir.get_meta("nemochonk.block_count")) n_blocks = (int)v->as_i64(n_blocks);
    if (const auto* v = dir.get_meta("nemochonk.expert_count")) n_experts = (int)v->as_i64(n_experts);
    std::string arch;
    if (const auto* v = dir.get_meta("general.architecture")) arch = v->str;
    if (arch != "nemochonk") { err = "gguf general.architecture is not nemochonk (got '" + arch + "')"; return false; }

    struct RawT {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t gtype = 0;
        int code = 0;
        int shard_idx = -1;
        bool gguf_blk = false;
        uint64_t rel_off = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
    };
    std::vector<RawT> raws;
    std::unordered_map<std::string, int> rmap;
    raws.reserve(2048);
    rmap.reserve(4096);
    auto raw_ptr = [&](const RawT& r) -> const uint8_t* {
        if (r.shard_idx < 0 || (size_t)r.shard_idx >= shards.size()) return nullptr;
        return shards[(size_t)r.shard_idx].map + r.off;
    };

    for (size_t si = 0; si < shards.size(); ++si) {
        const Shard& s = shards[si];
        const uint8_t* smap = s.map;
        uint64_t pos = 0;
        auto need = [&](uint64_t n) -> bool {
            if (pos > s.size || n > s.size - pos) { err = "gguf truncated in " + s.path; return false; }
            return true;
        };
        auto r32 = [&](uint32_t& out) -> bool { if (!need(4)) return false; out = rd32(smap + pos); pos += 4; return true; };
        auto r64 = [&](uint64_t& out) -> bool { if (!need(8)) return false; out = rd64(smap + pos); pos += 8; return true; };
        auto rstr = [&](std::string& out) -> bool {
            uint64_t len = 0;
            if (!r64(len) || !need(len)) return false;
            out.assign(reinterpret_cast<const char*>(smap + pos), (size_t)len);
            pos += len;
            return true;
        };
        std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) -> bool {
            switch (vt) {
                case 0: case 1: case 7: return need(1) && ((pos += 1), true);
                case 2: case 3: return need(2) && ((pos += 2), true);
                case 4: case 5: case 6: return need(4) && ((pos += 4), true);
                case 10: case 11: case 12: return need(8) && ((pos += 8), true);
                case 8: { uint64_t len = 0; if (!r64(len) || !need(len)) return false; pos += len; return true; }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (!r32(et) || !r64(cnt)) return false;
                    if (et == 0 || et == 1 || et == 7) { if (!need(cnt)) return false; pos += cnt; return true; }
                    if (et == 2 || et == 3) { if (cnt > UINT64_MAX / 2 || !need(cnt * 2)) return false; pos += cnt * 2; return true; }
                    if (et == 4 || et == 5 || et == 6) { if (cnt > UINT64_MAX / 4 || !need(cnt * 4)) return false; pos += cnt * 4; return true; }
                    if (et == 10 || et == 11 || et == 12) { if (cnt > UINT64_MAX / 8 || !need(cnt * 8)) return false; pos += cnt * 8; return true; }
                    for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
                    return true;
                }
                default: err = "gguf unknown kv type " + std::to_string(vt) + " in " + s.path; return false;
            }
        };

        pos = 4;  // past "GGUF"
        uint32_t ver = 0;
        uint64_t ntens = 0, nkv = 0;
        // GGUF v2/v3 header: magic, uint32 version, uint64 tensor_count, uint64 kv_count.
        if (!r32(ver) || !r64(ntens) || !r64(nkv)) return false;
        if (ver != 2 && ver != 3) { err = "unsupported gguf version " + std::to_string(ver) + " in " + s.path; return false; }
        if (ntens > (1ull << 20) || nkv > (1ull << 20)) { err = "gguf header counts exceed safety caps in " + s.path; return false; }
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!rstr(k) || !r32(vt)) return false;
            if (k == "general.alignment" && (vt == 4 || vt == 5)) {
                uint32_t v = 0;
                if (!r32(v)) return false;
                if (v) alignment = v;
                continue;
            }
            if (!skip_val(vt)) return false;
        }
        // After the KV metadata comes the tensor info directory, then the tensor data. The directory size is
        // only known after it is parsed, so the data base (and the real tensor offsets) are fixed up below.
        const size_t raws_base = raws.size();
        for (uint64_t i = 0; i < ntens; ++i) {
            RawT t;
            t.shard_idx = (int)si;
            t.gguf_blk = false;
            uint32_t nd = 0;
            if (!rstr(t.name) || !r32(nd)) return false;
            if (nd > 4) { err = "too many GGUF tensor dimensions for " + t.name; return false; }
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) if (!r64(t.dims[d])) return false;
            if (!r32(t.gtype) || !r64(t.rel_off)) return false;
            t.code = gguf_type_to_ncx_code(t.gtype);
            t.gguf_blk = (t.gtype == 39);
            if (t.code == 0) { err = "unsupported gguf dtype " + std::to_string(t.gtype) + " for " + t.name + " in " + s.path; return false; }
            uint64_t cols = t.dims.empty() ? 1 : t.dims[0];
            uint64_t rows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) {
                if (t.dims[d] != 0 && rows > UINT64_MAX / t.dims[d]) { err = "gguf tensor dimensions overflow for " + t.name; return false; }
                rows *= t.dims[d];
            }
            t.bytes = matrix_bytes(t.code, rows, cols);
            if (t.bytes == 0) { err = "gguf tensor has invalid geometry for " + t.name; return false; }
            if (t.rel_off > s.size) { err = "gguf tensor " + t.name + " offset out of range in " + s.path; return false; }
            if (!rmap.emplace(t.name, (int)raws.size()).second) { err = "duplicate GGUF tensor across shards: " + t.name; return false; }
            raws.push_back(std::move(t));
        }
        // The tensor data section starts right after the tensor info directory, aligned to `alignment`.
        // rel_off is relative to this data base (the same convention as NcGgufDir::file_offset), not to the file start.
        const uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;
        if (data_base > s.size) { err = "gguf data base exceeds file size in " + s.path; return false; }
        for (size_t ri = raws_base; ri < raws.size(); ++ri) {
            RawT& t = raws[ri];
            t.off = data_base + t.rel_off;
            if (t.rel_off > s.size - data_base || t.bytes > s.size - t.off) {
                err = "gguf tensor " + t.name + " exceeds file size in " + s.path;
                return false;
            }
        }
    }
    if (const auto* v = dir.get_meta("split.tensors.count")) {
        const int64_t expected = v->as_i64(-1);
        if (expected > 0 && raws.size() != (size_t)expected) {
            err = "GGUF split tensor count mismatch: expected " + std::to_string(expected) + ", got " + std::to_string(raws.size());
            return false;
        }
    }

    auto find_raw = [&](const std::string& n) -> const RawT* {
        auto it = rmap.find(n);
        return it == rmap.end() ? nullptr : &raws[(size_t)it->second];
    };
    auto add_alias = [&](const std::string& dst_name, const RawT* r) {
        if (!r) return;
        if (r->gguf_blk) { err = "GGUF MXFP4_BLK is only supported for routed experts: " + r->name; return; }
        Tensor t;
        t.name = dst_name;
        t.code = r->code;
        t.fmt = ncx_code_name(r->code);
        t.off = r->off;
        t.bytes = r->bytes;
        t.shard_idx = r->shard_idx;
        t.fwht = false;
        t.synth_idx = -1;
        // GGUF dims are [cols, rows, ...]; ncx Tensor::shape is [rows, cols]
        if (r->dims.size() >= 2) t.shape = {(int64_t)r->dims[1], (int64_t)r->dims[0]};
        else if (r->dims.size() == 1) t.shape = {(int64_t)r->dims[0]};
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    };
    auto add_synth = [&](const std::string& dst_name, int code, std::vector<int64_t> shape, std::vector<uint8_t> data) {
        Tensor t;
        t.name = dst_name;
        t.code = code;
        t.fmt = ncx_code_name(code);
        t.shape = std::move(shape);
        t.bytes = data.size();
        t.fwht = false;
        t.synth_idx = (int)synth_bufs.size();
        synth_bufs.push_back(std::move(data));
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    };
    auto add_hc_mix_diag = [&](const std::string& dst_name, const RawT* r) -> bool {
        if (!r || r->code != C_F32 || r->bytes < 36) { err = "bad hc_mix tensor for " + dst_name; return false; }
        std::vector<uint8_t> buf(12);
        const float* m = reinterpret_cast<const float*>(raw_ptr(*r));
        float d3[3] = {m[0], m[4], m[8]};
        std::memcpy(buf.data(), d3, 12);
        add_synth(dst_name, C_F32, {3}, std::move(buf));
        return true;
    };
    // Permute rows [n_hh=3, H=24, D] -> [H=24, n_hh=3, D] without touching block interiors
    auto add_hh_permuted = [&](const std::string& dst_name, const RawT* r, int H_heads, int n_hh, int D_per) -> bool {
        if (!r || r->dims.size() < 2) { err = "missing/bad GDP tensor for " + dst_name; return false; }
        const uint64_t cols = r->dims[0];
        const uint64_t rows = r->dims[1];
        if (rows != (uint64_t)(H_heads * n_hh * D_per)) { err = "unexpected GDP rows in " + r->name; return false; }
        const size_t rb = (size_t)matrix_bytes(r->code, 1, cols);
        std::vector<uint8_t> buf((size_t)rows * rb);
        const uint8_t* src = raw_ptr(*r);
        for (int h = 0; h < H_heads; ++h) {
            for (int hh = 0; hh < n_hh; ++hh) {
                const size_t src_row0 = (size_t)(hh * H_heads + h) * (size_t)D_per;
                const size_t dst_row0 = (size_t)(h * n_hh + hh) * (size_t)D_per;
                std::memcpy(buf.data() + dst_row0 * rb, src + src_row0 * rb, (size_t)D_per * rb);
            }
        }
        add_synth(dst_name, r->code, {(int64_t)rows, (int64_t)cols}, std::move(buf));
        return true;
    };

    // Global tensors
    add_alias("tok_embeddings.weight", find_raw("token_embd.weight"));
    add_alias("output.weight", find_raw("output.weight"));
    add_alias("norm.weight", find_raw("output_norm.weight"));
    add_alias("wide_residual_readout.read_logit", find_raw("hc_head_read.weight"));

    sec_len[4] = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const std::string lp = "layers." + std::to_string(b) + ".";
        layer_ids.push_back(b);

        if (const RawT* an = find_raw(bp + "attn_norm.weight")) {
            add_alias(lp + "attention_norm.weight", an);
            add_alias(lp + "attention_connection.reader.read_logit", find_raw(bp + "hc_attn_read.weight"));
            add_alias(lp + "attention_connection.writer.write_logit", find_raw(bp + "hc_attn_write.weight"));
            if (!add_hc_mix_diag(lp + "attention_connection.writer.discount.retention_logit", find_raw(bp + "hc_attn_mix.weight"))) return false;

            if (const RawT* sa = find_raw(bp + "ssm_a.weight")) {
                // GDP block: convert neg_exp_a -> A_log, permute K/V/beta/conv1d from [3, 24, D] -> [24, 3, D]
                if (sa->code != C_F32 || sa->bytes != 24 * 4) { err = "bad ssm_a in " + bp; return false; }
                std::vector<uint8_t> alog_buf(24 * 4);
                const float* saf = reinterpret_cast<const float*>(raw_ptr(*sa));
                float* alf = reinterpret_cast<float*>(alog_buf.data());
                for (int h = 0; h < 24; ++h) alf[h] = (saf[h] < 0.0f) ? std::log(-saf[h]) : saf[h];
                add_synth(lp + "attention.decay.A_log", C_F32, {24}, std::move(alog_buf));
                add_alias(lp + "attention.decay.dt_bias", find_raw(bp + "ssm_dt.bias"));
                add_alias(lp + "attention.o_norm.weight", find_raw(bp + "ssm_norm.weight"));
                add_alias(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"));
                // Permute conv1d [16896, 4] F32: Q(3072) untouched, K(3*24*128)->(24*3*128), V(3*24*64)->(24*3*64)
                const RawT* cv = find_raw(bp + "ssm_conv1d.weight");
                if (!cv || cv->code != C_F32 || cv->bytes != 16896ull * 4 * 4) { err = "bad ssm_conv1d in " + bp; return false; }
                std::vector<uint8_t> cv_buf(cv->bytes);
                const uint8_t* cvs = raw_ptr(*cv);
                constexpr size_t cv_rb = 16;  // 4 x float32
                std::memcpy(cv_buf.data(), cvs, 3072 * cv_rb);
                for (int h = 0; h < 24; ++h) {
                    for (int hh = 0; hh < 3; ++hh) {
                        std::memcpy(cv_buf.data() + (3072 + (h * 3 + hh) * 128) * cv_rb,
                                    cvs + (3072 + (hh * 24 + h) * 128) * cv_rb, 128 * cv_rb);
                        std::memcpy(cv_buf.data() + (12288 + (h * 3 + hh) * 64) * cv_rb,
                                    cvs + (12288 + (hh * 24 + h) * 64) * cv_rb, 64 * cv_rb);
                    }
                }
                add_synth(lp + "attention.w_conv1d.weight", C_F32, {16896, 4}, std::move(cv_buf));
                add_alias(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"));
                if (!add_hh_permuted(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), 24, 3, 128)) return false;
                if (!add_hh_permuted(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), 24, 3, 64)) return false;
                add_alias(lp + "attention.wgate.weight", find_raw(bp + "attn_gate.weight"));
                add_alias(lp + "attention.wdecay.weight", find_raw(bp + "ssm_alpha.weight"));
                if (!add_hh_permuted(lp + "attention.wbeta.weight", find_raw(bp + "ssm_beta.weight"), 24, 3, 1)) return false;
            } else {
                // DSA block
                add_alias(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"));
                add_alias(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"));
                add_alias(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"));
                add_alias(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"));
                add_alias(lp + "attention.indexer.q_input_norm.weight", find_raw(bp + "indexer.q_norm.weight"));
                add_alias(lp + "attention.indexer.q_input_norm.bias", find_raw(bp + "indexer.q_norm.bias"));
                add_alias(lp + "attention.indexer.wq_b.weight", find_raw(bp + "indexer.attn_q_b.weight"));
                add_alias(lp + "attention.indexer.wk.weight", find_raw(bp + "indexer.attn_k.weight"));
                add_alias(lp + "attention.indexer.k_norm.weight", find_raw(bp + "indexer.k_norm.weight"));
                add_alias(lp + "attention.indexer.k_norm.bias", find_raw(bp + "indexer.k_norm.bias"));
                add_alias(lp + "attention.indexer.weights_proj.weight", find_raw(bp + "indexer.proj.weight"));
            }
        }

        if (const RawT* fn = find_raw(bp + "ffn_norm.weight")) {
            add_alias(lp + "ffn_norm.weight", fn);
            add_alias(lp + "ffn_connection.reader.read_logit", find_raw(bp + "hc_ffn_read.weight"));
            add_alias(lp + "ffn_connection.writer.write_logit", find_raw(bp + "hc_ffn_write.weight"));
            if (!add_hc_mix_diag(lp + "ffn_connection.writer.discount.retention_logit", find_raw(bp + "hc_ffn_mix.weight"))) return false;

            if (const RawT* du = find_raw(bp + "ffn_up.weight")) {
                add_alias(lp + "ffn.ffn.w1.weight", du);
                add_alias(lp + "ffn.ffn.w2.weight", find_raw(bp + "ffn_down.weight"));
            } else if (const RawT* eu = find_raw(bp + "ffn_up_exps.weight")) {
                const RawT* ed = find_raw(bp + "ffn_down_exps.weight");
                if (!ed) { err = "missing ffn_down_exps in " + bp; return false; }
                moe_ids.push_back(b);
                add_alias(lp + "shortcut_moe_reader.read_logit", find_raw(bp + "hc_moe_read.weight"));
                add_alias(lp + "shortcut_moe_pre_norm.weight", find_raw(bp + "ffn_pre_exp_norm.weight"));
                add_alias(lp + "gate.weight", find_raw(bp + "ffn_gate_inp.weight"));
                add_alias(lp + "router_biases", find_raw(bp + "exp_probs_b.bias"));
                add_alias(lp + "routed_expert_down_proj.weight", find_raw(bp + "ffn_latent_down.weight"));
                add_alias(lp + "routed_expert_up_proj.weight", find_raw(bp + "ffn_latent_up.weight"));
                if (const RawT* rn = find_raw(bp + "ffn_routed_norm.weight"))
                    add_alias(lp + "routed_expert_norm.weight", rn);
                add_alias(lp + "shared_experts.w1.weight", find_raw(bp + "ffn_up_shexp.weight"));
                add_alias(lp + "shared_experts.w2.weight", find_raw(bp + "ffn_down_shexp.weight"));

                const uint32_t w1_raw = (uint32_t)matrix_bytes(eu->code, 4096, 768);
                const uint32_t w2_raw = (uint32_t)matrix_bytes(ed->code, 768, 4096);
                if (w1_raw == 0 || w2_raw == 0 || eu->bytes != (uint64_t)w1_raw * (uint64_t)n_experts ||
                    ed->bytes != (uint64_t)w2_raw * (uint64_t)n_experts) {
                    err = "unexpected routed-expert geometry in " + bp;
                    return false;
                }
                const uint32_t w2off  = (w1_raw + 63u) & ~63u;
                const uint32_t sb_tot = w2off + ((w2_raw + 63u) & ~63u);
                for (int e = 0; e < n_experts; ++e) {
                    Expert x;
                    x.c1 = (uint8_t)eu->code;
                    x.c2 = (uint8_t)ed->code;
                    x.flags = 0;
                    x.off = eu->off + (uint64_t)e * (uint64_t)w1_raw;
                    x.w2_file_off = ed->off + (uint64_t)e * (uint64_t)w2_raw;
                    x.w1_shard_idx = eu->shard_idx;
                    x.w2_shard_idx = ed->shard_idx;
                    x.gguf_mxfp4_blk = eu->gguf_blk || ed->gguf_blk;
                    x.w1_raw_bytes = w1_raw;
                    x.w2_raw_bytes = w2_raw;
                    x.w2off = w2off;
                    x.bytes = sb_tot;
                    x.lid = (uint32_t)b;
                    x.p_hit = 1.0f / (float)n_experts;
                    experts.push_back(x);
                    sec_len[4] += sb_tot;
                }
            }
        }
    }
    bool used_strata_prior = false;
    if (n_blocks == 40 && moe_ids.size() == (size_t)kNemoChonkPriorLayers &&
        n_experts == kNemoChonkPriorExperts &&
        experts.size() == (size_t)(kNemoChonkPriorLayers * kNemoChonkPriorExperts)) {
        for (int l = 0; l < kNemoChonkPriorLayers; ++l) {
            for (int e = 0; e < kNemoChonkPriorExperts; ++e) {
                experts[(size_t)l * (size_t)kNemoChonkPriorExperts + (size_t)e].p_hit = nemochonk_gguf_prior(l, e);
            }
        }
        used_strata_prior = true;
    }
    if (!err.empty()) return false;
    std::fprintf(stderr, "[ncx] GGUF opened: %d blocks (%zu MoE x %d experts = %.2f GiB packed experts, routing prior: %s, %zu shards)\n",
                 n_blocks, moe_ids.size(), n_experts, sec_len[4] / 1073741824.0,
                 used_strata_prior ? "Strata 28x512" : "uniform fallback", shards.size());
    return true;
}

}  // namespace ncx
