#include "wav.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace {
uint32_t rd32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
uint16_t rd16(const unsigned char* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
void wr32(std::ofstream& f, uint32_t v) { char b[4] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)}; f.write(b, 4); }
void wr16(std::ofstream& f, uint16_t v) { char b[2] = {char(v), char(v >> 8)}; f.write(b, 2); }
}  // namespace

bool read_wav(const std::string& path, Audio& out, std::string& err) {
    // Read the whole file with one read() call. (The first version used istreambuf_iterator, which
    // copies one byte at a time; in the MPI batch runs reading took as long as all the processing.)
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    const std::streamoff size = f.tellg();
    if (size < 0) { err = "cannot read " + path; return false; }
    std::vector<unsigned char> buf((size_t)size);
    f.seekg(0);
    if (size > 0 && !f.read(reinterpret_cast<char*>(buf.data()), size)) { err = "cannot read " + path; return false; }
    if (buf.size() < 12 || std::memcmp(buf.data(), "RIFF", 4) || std::memcmp(buf.data() + 8, "WAVE", 4)) {
        err = path + " is not a WAV file"; return false;
    }
    int fmt = 0, ch = 0, bits = 0, sr = 0;
    const unsigned char* data = nullptr;
    size_t data_len = 0, pos = 12;
    while (pos + 8 <= buf.size()) {
        const unsigned char* c = buf.data() + pos;
        size_t len = rd32(c + 4);
        if (!std::memcmp(c, "fmt ", 4) && pos + 8 + 16 <= buf.size()) {
            fmt = rd16(c + 8); ch = rd16(c + 10); sr = (int)rd32(c + 12); bits = rd16(c + 22);
            if (fmt == 0xFFFE && len >= 26) fmt = rd16(c + 32);   // WAVE_FORMAT_EXTENSIBLE: real format in the sub-GUID
        } else if (!std::memcmp(c, "data", 4)) {
            data = c + 8;
            data_len = std::min(len, buf.size() - pos - 8);
        }
        pos += 8 + len + (len & 1);
    }
    if (!data || ch <= 0) { err = path + ": missing fmt or data chunk"; return false; }
    if (!((fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && bits == 32))) {
        err = path + ": unsupported WAV format"; return false;
    }
    int bps = bits / 8;
    size_t frames = data_len / (size_t)(bps * ch);
    out.sr = sr;
    out.x.assign(frames, 0.0f);
    if (fmt == 1 && bits == 16 && ch == 1) {   // the common case, same arithmetic as the general loop
        for (size_t n = 0; n < frames; ++n) out.x[n] = (int16_t)rd16(data + 2 * n) / 32768.0f;
        return true;
    }
    for (size_t n = 0; n < frames; ++n) {
        float s = 0.0f;
        for (int c = 0; c < ch; ++c) {
            const unsigned char* p = data + (n * ch + c) * bps;
            float v;
            if (fmt == 3) { float t; std::memcpy(&t, p, 4); v = t; }
            else if (bits == 16) v = (int16_t)rd16(p) / 32768.0f;
            else if (bits == 24) { int32_t t = (p[0] << 8) | (p[1] << 16) | ((uint32_t)p[2] << 24); v = (t >> 8) / 8388608.0f; }
            else v = (int32_t)rd32(p) / 2147483648.0f;
            s += v;
        }
        out.x[n] = s / ch;
    }
    return true;
}

bool write_wav(const std::string& path, const Audio& a, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot write " + path; return false; }
    uint32_t data_len = (uint32_t)(a.x.size() * 4);
    f.write("RIFF", 4); wr32(f, 36 + data_len); f.write("WAVE", 4);
    f.write("fmt ", 4); wr32(f, 16); wr16(f, 3); wr16(f, 1); wr32(f, (uint32_t)a.sr);
    wr32(f, (uint32_t)a.sr * 4); wr16(f, 4); wr16(f, 32);
    f.write("data", 4); wr32(f, data_len);
    f.write(reinterpret_cast<const char*>(a.x.data()), data_len);
    return (bool)f;
}

bool write_wav16(const std::string& path, const Audio& a, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot write " + path; return false; }
    uint32_t data_len = (uint32_t)(a.x.size() * 2);
    f.write("RIFF", 4); wr32(f, 36 + data_len); f.write("WAVE", 4);
    f.write("fmt ", 4); wr32(f, 16); wr16(f, 1); wr16(f, 1); wr32(f, (uint32_t)a.sr);
    wr32(f, (uint32_t)a.sr * 2); wr16(f, 2); wr16(f, 16);
    f.write("data", 4); wr32(f, data_len);
    std::vector<int16_t> s(a.x.size());
    for (size_t i = 0; i < a.x.size(); ++i) {
        float v = std::max(-1.0f, std::min(1.0f, a.x[i]));
        s[i] = (int16_t)std::lround(v * 32767.0f);
    }
    f.write(reinterpret_cast<const char*>(s.data()), data_len);
    return (bool)f;
}
