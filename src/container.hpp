// Read-only access to the supplied ZIP and the ISO9660 volume inside it.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::span<const uint8_t>;
[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error(m); }

template <class T> T rd(Bytes b, uint64_t o) {
  if (o > b.size() || b.size() - o < sizeof(T)) fail("read past end of data");
  T v; std::memcpy(&v, b.data() + o, sizeof(T)); return v;
}
inline Bytes slice(Bytes b, uint64_t o, uint64_t n) {
  if (o > b.size() || b.size() - o < n) fail("range past end of data");
  return b.subspan(o, n);
}

class MappedFile {
  void* p_ = MAP_FAILED; size_t n_ = 0;
 public:
  explicit MappedFile(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
      n_ = size_t(st.st_size);
      p_ = mmap(nullptr, n_, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    if (p_ == MAP_FAILED) fail("cannot map " + path);
  }
  MappedFile(const MappedFile&) = delete;
  ~MappedFile() { if (p_ != MAP_FAILED) munmap(p_, n_); }
  Bytes bytes() const { return {static_cast<const uint8_t*>(p_), n_}; }
};

struct ZipEntry { std::string name; uint64_t packed, size, header; uint32_t crc; uint16_t method, flags; };

inline std::vector<ZipEntry> zipEntries(Bytes z) {
  if (z.size() < 22) fail("file too small for ZIP");
  uint64_t low = z.size() > 65557 ? z.size() - 65557 : 0, e = z.size() - 22;
  while (rd<uint32_t>(z, e) != 0x06054b50) { if (e == low) fail("ZIP end record not found"); e--; }
  uint64_t count = rd<uint16_t>(z, e + 10), dir = rd<uint32_t>(z, e + 16);
  if (e >= 20 && rd<uint32_t>(z, e - 20) == 0x07064b50) {
    uint64_t e64 = rd<uint64_t>(z, e - 12);
    if (rd<uint32_t>(z, e64) != 0x06064b50) fail("bad ZIP64 end record");
    count = rd<uint64_t>(z, e64 + 32); dir = rd<uint64_t>(z, e64 + 48);
  }
  std::vector<ZipEntry> out;
  for (uint64_t i = 0; i < count; i++) {
    if (rd<uint32_t>(z, dir) != 0x02014b50) fail("bad ZIP directory entry");
    uint16_t nl = rd<uint16_t>(z, dir + 28), xl = rd<uint16_t>(z, dir + 30), cl = rd<uint16_t>(z, dir + 32);
    ZipEntry f{{}, rd<uint32_t>(z, dir + 20), rd<uint32_t>(z, dir + 24), rd<uint32_t>(z, dir + 42),
               rd<uint32_t>(z, dir + 16), rd<uint16_t>(z, dir + 10), rd<uint16_t>(z, dir + 8)};
    Bytes nm = slice(z, dir + 46, nl), x = slice(z, dir + 46 + nl, xl);
    f.name.assign(nm.begin(), nm.end());
    for (uint64_t o = 0; o + 4 <= x.size();) {
      uint16_t id = rd<uint16_t>(x, o), n = rd<uint16_t>(x, o + 2);
      if (id == 1) {
        uint64_t q = o + 4;
        for (uint64_t* v : {&f.size, &f.packed, &f.header})
          if (*v == 0xFFFFFFFF) { *v = rd<uint64_t>(x, q); q += 8; }
      }
      o += 4u + n;
    }
    out.push_back(f);
    dir += 46u + nl + xl + cl;
  }
  return out;
}

// Streams one entry to a caller-chosen path; the name stored in the archive is never used as a path.
inline void zipExtract(Bytes z, const ZipEntry& f, const std::string& path) {
  if (f.flags & 1) fail("ZIP entry is password protected; not supported");
  if (f.method != 0 && f.method != 8) fail("unsupported ZIP compression method " + std::to_string(f.method));
  if (rd<uint32_t>(z, f.header) != 0x04034b50) fail("bad ZIP local header");
  uint64_t at = f.header + 30 + rd<uint16_t>(z, f.header + 26) + rd<uint16_t>(z, f.header + 28);
  Bytes in = slice(z, at, f.packed);
  std::string tmp = path + ".partial";
  std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
  if (!os) fail("cannot write " + tmp);
  uint64_t total = 0; uLong crc = crc32(0, nullptr, 0);
  auto put = [&](const uint8_t* p, size_t n) {
    total += n;
    if (total > f.size) fail("ZIP entry larger than declared");
    if (n) crc = crc32(crc, p, uInt(n));
    os.write(reinterpret_cast<const char*>(p), std::streamsize(n));
    if (!os) fail("write failed (disk full?)");
  };
  constexpr size_t kChunk = 4u << 20;
  if (f.method == 0) {
    for (uint64_t o = 0; o < in.size(); o += kChunk) put(in.data() + o, std::min<uint64_t>(kChunk, in.size() - o));
  } else {
    std::vector<uint8_t> buf(kChunk);
    z_stream s{};
    if (inflateInit2(&s, -15) != Z_OK) fail("inflate init failed");
    struct End { z_stream* s; ~End() { inflateEnd(s); } } end{&s};
    uint64_t o = 0; int rc = Z_OK;
    while (rc != Z_STREAM_END) {
      if (!s.avail_in && o < in.size()) {
        s.next_in = const_cast<Bytef*>(in.data() + o);
        s.avail_in = uInt(std::min<uint64_t>(256u << 20, in.size() - o));
        o += s.avail_in;
      }
      s.next_out = buf.data(); s.avail_out = uInt(buf.size());
      rc = inflate(&s, Z_NO_FLUSH);
      if (rc != Z_OK && rc != Z_STREAM_END) fail("corrupt deflate stream");
      put(buf.data(), buf.size() - s.avail_out);
    }
  }
  os.close();
  if (!os || total != f.size || uint32_t(crc) != f.crc) { unlink(tmp.c_str()); fail("ZIP size or CRC mismatch"); }
  if (rename(tmp.c_str(), path.c_str())) fail("cannot rename " + tmp);
}

struct IsoFile { std::string path; uint32_t lba, size; };

class Iso {
  Bytes d_; uint32_t stride_ = 2048, skip_ = 0;
 public:
  std::string volume, system, created;
  uint32_t sectors = 0;
  std::vector<IsoFile> files;

  static std::string text(Bytes b) {
    std::string s(b.begin(), b.end());
    s.erase(std::find(s.begin(), s.end(), '\0'), s.end());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
  }
  Bytes sector(uint64_t n) const { return slice(d_, n * stride_ + skip_, 2048); }
  uint32_t stride() const { return stride_; }
  uint64_t imageSectors() const { return d_.size() / stride_; }

  explicit Iso(Bytes d) : d_(d) {
    bool ok = false;
    for (auto [st, sk] : {std::pair{2048u, 0u}, {2352u, 24u}, {2352u, 16u}}) {
      if (d.size() < uint64_t(17) * st) continue;
      if (!std::memcmp(d.data() + 16ull * st + sk + 1, "CD001", 5)) { stride_ = st; skip_ = sk; ok = true; break; }
    }
    if (!ok) fail("no ISO9660 volume descriptor");
    Bytes pvd;
    for (uint64_t n = 16; n < 64; n++) {
      Bytes s = sector(n);
      if (std::memcmp(&s[1], "CD001", 5) || s[0] == 255) break;
      if (s[0] == 1) { pvd = s; break; }
    }
    if (pvd.empty()) fail("no primary volume descriptor");
    if (rd<uint16_t>(pvd, 128) != 2048) fail("unexpected logical block size");
    system = text(slice(pvd, 8, 32)); volume = text(slice(pvd, 40, 32)); created = text(slice(pvd, 813, 16));
    sectors = rd<uint32_t>(pvd, 80);
    std::set<uint32_t> seen;
    walk(rd<uint32_t>(pvd, 158), rd<uint32_t>(pvd, 166), "", 0, seen);
  }

  std::vector<uint8_t> read(const IsoFile& f, uint64_t limit = ~0ull) const {
    uint64_t n = std::min<uint64_t>(f.size, limit);
    if (f.lba + (n + 2047) / 2048 > imageSectors()) fail("file extends past image: " + f.path);
    std::vector<uint8_t> out(n);
    for (uint64_t o = 0; o < n; o += 2048)
      std::memcpy(&out[o], sector(f.lba + o / 2048).data(), std::min<uint64_t>(2048, n - o));
    return out;
  }
  const IsoFile* find(std::string p) const {
    auto norm = [](std::string s) {
      if (auto k = s.find(';'); k != s.npos) s.resize(k);
      for (char& ch : s) ch = ch == '\\' ? '/' : char(toupper(uint8_t(ch)));
      s.erase(0, std::min(s.find_first_not_of('/'), s.size()));
      return s;
    };
    p = norm(p);
    for (auto& f : files) if (norm(f.path) == p) return &f;
    return nullptr;
  }

 private:
  void walk(uint32_t lba, uint32_t size, const std::string& base, int depth, std::set<uint32_t>& seen) {
    if (depth > 16 || !seen.insert(lba).second) fail("malformed directory tree");
    for (uint64_t s = 0; s < (uint64_t(size) + 2047) / 2048; s++) {
      Bytes b = sector(uint64_t(lba) + s);
      for (uint32_t o = 0; o < 2048 && b[o];) {
        uint32_t len = b[o];
        if (len < 34) fail("malformed directory record");
        Bytes r = slice(b, o, len);
        o += len;
        Bytes nm = slice(r, 33, r[32]);
        if (nm.size() == 1 && nm[0] < 2) continue;
        std::string name(nm.begin(), nm.end());
        uint32_t at = rd<uint32_t>(r, 2), n = rd<uint32_t>(r, 10);
        if (r[25] & 2) walk(at, n, base + name + "/", depth + 1, seen);
        else files.push_back({base + name, at, n});
      }
    }
  }
};

// Name, version and release strings of an IOP module. Metadata only: modules are never executed.
struct IopModule { std::string file, name; uint16_t version = 0; size_t size = 0; uint32_t memory = 0; std::set<std::string> releases; std::set<uint32_t> constants; };

inline IopModule iopModule(Bytes d, const std::string& file) {
  IopModule m{file, {}, 0, d.size(), 0, {}, {}};
  if (d.size() < 52 || std::memcmp(d.data(), "\x7f" "ELF", 4)) return m;
  uint32_t sh = rd<uint32_t>(d, 32), n = rd<uint16_t>(d, 48);
  uint64_t end = sh + uint64_t(n) * 40;  // the buffer may continue past the module
  for (uint32_t i = 0; sh && i < n; i++) {
    uint32_t o = sh + i * 40;
    if (rd<uint32_t>(d, o + 4) != 8) end = std::max<uint64_t>(end, uint64_t(rd<uint32_t>(d, o + 16)) + rd<uint32_t>(d, o + 20));
    if (rd<uint32_t>(d, o + 4) == 1 && (rd<uint32_t>(d, o + 8) & 4)) {  // code: `lui` completed by `ori` or `addiu` shortly after
      Bytes t = slice(d, rd<uint32_t>(d, o + 16), rd<uint32_t>(d, o + 20) & ~3u);
      for (size_t k = 0; k + 4 <= t.size(); k += 4) {
        uint32_t w = rd<uint32_t>(t, k);
        if (w >> 26 != 15) continue;
        m.constants.insert(w << 16);  // also usable on its own, as the base of a computed number
        for (size_t j = k + 4; j < k + 40 && j + 4 <= t.size(); j += 4) {
          uint32_t x = rd<uint32_t>(t, j), op = x >> 26;
          if ((op == 13 || op == 9) && (x >> 21 & 31) == (w >> 16 & 31)) { m.constants.insert((w << 16) + (op == 13 ? x & 0xFFFF : uint32_t(int32_t(int16_t(x))))); break; }
        }
      }
    }
    if (rd<uint32_t>(d, o + 4) == 1 && !(rd<uint32_t>(d, o + 8) & 4)) {  // initialised data
      Bytes t = slice(d, rd<uint32_t>(d, o + 16), rd<uint32_t>(d, o + 20) & ~3u);
      for (size_t k = 0; k + 4 <= t.size(); k += 4) m.constants.insert(rd<uint32_t>(t, k));
    }
    if (rd<uint32_t>(d, o + 4) != 0x70000080) continue;  // .iopmod
    uint32_t at = rd<uint32_t>(d, o + 16), size = rd<uint32_t>(d, o + 20);
    if (size > 26) m.memory = rd<uint32_t>(d, at + 12) + rd<uint32_t>(d, at + 16) + rd<uint32_t>(d, at + 20);  // text, data, bss
    if (size > 26) { m.version = rd<uint16_t>(d, at + 24); m.name = Iso::text(slice(d, at + 26, size - 26)); }
  }
  for (uint32_t i = 0, o = rd<uint32_t>(d, 28); i < rd<uint16_t>(d, 44); i++, o += 32)  // some modules leave uninitialised data out of .iopmod
    if (rd<uint32_t>(d, o) == 1) m.memory = std::max(m.memory, rd<uint32_t>(d, o + 8) + rd<uint32_t>(d, o + 20));
  d = d.first(size_t(std::min<uint64_t>(end, d.size())));
  m.size = d.size();
  // Library tags: "PsII", an eight-character library name and a four-digit release.
  for (size_t i = 0; i + 16 <= d.size(); i++) {
    if (std::memcmp(&d[i], "PsII", 4)) continue;
    bool ok = true;
    for (size_t k = 12; k < 16; k++) ok &= d[i + k] >= '0' && d[i + k] <= '9';
    if (ok) m.releases.insert(std::string(d.begin() + long(i) + 4, d.begin() + long(i) + 16));
  }
  return m;
}

// Modules inside an IOP replacement image: a RESET/ROMDIR table followed by 16-byte aligned files.
inline std::vector<IopModule> iopImage(Bytes d) {
  std::vector<IopModule> v;
  if (d.size() < 16 || std::memcmp(d.data(), "RESET\0", 6)) return v;
  uint32_t at = 0;
  for (uint32_t o = 0; o + 16 <= d.size() && d[o]; o += 16) {
    uint32_t size = rd<uint32_t>(d, o + 12);
    v.push_back(iopModule(slice(d, at, size), Iso::text(slice(d, o, 10))));
    at += (size + 15) & ~15u;
  }
  return v;
}

inline std::map<std::string, std::string> parseCnf(const std::vector<uint8_t>& b) {
  std::map<std::string, std::string> m;
  std::string line;
  auto trim = [](std::string s) {
    auto a = s.find_first_not_of(" \t\r"), z = s.find_last_not_of(" \t\r");
    return a == s.npos ? std::string() : s.substr(a, z - a + 1);
  };
  auto flush = [&] {
    if (auto k = line.find('='); k != line.npos) m[trim(line.substr(0, k))] = trim(line.substr(k + 1));
    line.clear();
  };
  for (uint8_t c : b) { if (c == '\n') flush(); else if (c) line += char(c); }
  flush();
  return m;
}
