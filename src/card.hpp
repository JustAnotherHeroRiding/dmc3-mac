// A virtual 8 MB memory card: a small tree kept in memory and mirrored to one host folder.
// Names from the game never reach the host file system directly. Paths are resolved inside the tree, and each component is escaped
// before it becomes a host name, so nothing outside the folder can be addressed.
#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ee_runtime.hpp"

namespace ee {
struct Card {
  enum : s32 { Changed = -1, Full = -3, NoEntry = -4, Denied = -5, NotEmpty = -6, TooMany = -7 };
  static constexpr u32 kClusters = 8000, kDir = 0x8427, kFile = 0x8497;  // usable kilobytes; default attributes
  struct Node { u32 attr = kFile; u64 made = 0, changed = 0; std::vector<u8> data; };
  struct Handle { std::string path; u32 at = 0, flags = 0; bool live = false; };
  std::map<std::string, Node> nodes;  // absolute virtual path without a trailing slash; the root is ""
  std::string cwd, listing;
  std::vector<Handle> open;
  std::string folder;        // host folder, empty for a card that is not saved
  std::set<std::string> dirty;
  bool present = false, persist = false, seen = false, saved = false;
  u64 written = 0, reads = 0, refused = 0, calls = 0;

  static bool under(const std::string& p, const std::string& dir) { return p.size() > dir.size() && p.compare(0, dir.size(), dir) == 0 && p[dir.size()] == '/'; }
  static std::string parent(const std::string& p) { return p.substr(0, p.rfind('/') == p.npos ? 0 : p.rfind('/')); }
  static std::string leaf(const std::string& p) { return p.substr(p.rfind('/') + 1); }
  bool isDir(const std::string& p) const { auto i = nodes.find(p); return p.empty() || (i != nodes.end() && i->second.attr & 0x20); }
  bool child(const std::string& p, const std::string& dir) const { return under(p, dir) && p.find('/', dir.size() + 1) == p.npos; }

  // Host names keep letters, digits, '_' and '-', and dots that are not leading; everything else becomes %XX.
  static std::string escape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
      const u8 ch = u8(s[i]);
      if ((ch < 128 && std::isalnum(ch)) || ch == '_' || ch == '-' || (ch == '.' && i)) o += char(ch);
      else { char b[4]; std::snprintf(b, sizeof b, "%%%02X", ch); o += b; }
    }
    return o;
  }
  static std::string unescape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) if (s[i] == '%' && i + 2 < s.size()) { o += char(std::stoi(s.substr(i + 1, 2), nullptr, 16)); i += 2; } else o += s[i];
    return o;
  }
  static bool valid(const std::string& n) {
    if (n.empty() || n.size() > 31 || n == "." || n == "..") return false;
    return std::none_of(n.begin(), n.end(), [](char x) { return u8(x) < 32 || x == '/' || x == '?' || x == '*'; });
  }
  std::filesystem::path host(const std::string& p) const {
    std::filesystem::path o = folder; size_t at = 0;
    while (at < p.size()) { size_t e = p.find('/', at + 1); o /= escape(p.substr(at + 1, (e == p.npos ? p.size() : e) - at - 1)); at = e == p.npos ? p.size() : e; }
    return o;
  }
  // Card names differ by case, host names usually do not, and one is taken by the index: such a new name would destroy another file.
  bool clashes(const std::string& p) const {
    auto fold = [](const std::string& s) { std::string o = index(s); for (char& x : o) if (x >= 'A' && x <= 'Z') x += 32; return o; };
    const std::string name = fold(p);
    return name == "/index.txt" || std::any_of(nodes.begin(), nodes.end(), [&](auto& n) { return n.first != p && fold(n.first) == name; });
  }
  // Resolves against the current directory. ".." stops at the root. The last component may be a pattern when `glob` is set.
  bool resolve(const std::string& in, std::string& out, bool glob = false) const {
    out = !in.empty() && in[0] == '/' ? "" : cwd;
    for (size_t at = 0; at <= in.size();) {
      size_t e = std::min(in.find('/', at), in.size()); std::string n = in.substr(at, e - at); at = e + 1;
      if (n.empty() || n == ".") continue;
      if (n == "..") { out = parent(out); continue; }
      if (!valid(n) && !(glob && at > in.size() && n.size() < 32)) return false;
      out += "/" + n;
    }
    return true;
  }
  static bool match(const char* p, const char* s) {
    if (!*p) return !*s;
    if (*p == '*') return match(p + 1, s) || (*s && match(p, s + 1));
    return *s && (*p == '?' || *p == *s) && match(p + 1, s + 1);
  }
  u32 used() const {  // in clusters: two directory records per cluster, contents rounded up
    std::map<std::string, u32> entries; u32 n = 0;
    for (auto& [p, f] : nodes) { entries[parent(p)]++; if (f.attr & 0x20) entries[p] += 2; else n += u32((f.data.size() + 1023) / 1024); }
    for (auto& [_, e] : entries) n += (e + 1) / 2;
    return n;
  }
  u32 room() const { return kClusters - std::min(kClusters, used()); }

  void load(const std::string& dir, bool save) {
    namespace fs = std::filesystem;
    folder = dir; persist = save; present = true;
    std::ifstream f(fs::path(dir) / "index.txt");
    for (std::string line; std::getline(f, line);) {
      std::istringstream l(line); Node n; std::string p; size_t size = 0;
      if (!(l >> std::hex >> n.attr >> n.made >> n.changed >> std::dec >> size >> p)) throw std::runtime_error("damaged memory card index in " + dir);
      p = unescape(p);
      std::string clean;
      if (!resolve(p, clean) || clean != p || p.empty() || !isDir(parent(p)) || size > kClusters * 1024) throw std::runtime_error("damaged memory card index in " + dir);
      if (!(n.attr & 0x20)) {
        const fs::path h = host(p);
        if (!fs::is_regular_file(fs::symlink_status(h)) || fs::file_size(h) != size) throw std::runtime_error("memory card file missing or changed: " + h.string());
        n.data.resize(size); std::ifstream d(h, std::ios::binary); d.read(reinterpret_cast<char*>(n.data.data()), std::streamsize(size));
      }
      nodes[p] = std::move(n);
    }
  }
  // Writes changed files and the index, each through a temporary name. The state found at start-up is copied aside first.
  void sync() {
    namespace fs = std::filesystem;
    if (!persist) { dirty.clear(); return; }
    fs::create_directories(folder);
    if (!saved && fs::exists(fs::path(folder) / "index.txt")) {
      for (int i = 1;; i++) { fs::path b = folder + ".before-" + std::to_string(i); if (!fs::exists(b)) { fs::copy(folder, b, fs::copy_options::recursive); break; } }
    }
    saved = true;
    auto put = [](const fs::path& p, const void* d, size_t n) {
      fs::path t = p; t += ".tmp%";
      { std::ofstream f(t, std::ios::binary | std::ios::trunc); f.write(static_cast<const char*>(d), std::streamsize(n)); if (!f) throw std::runtime_error("cannot write the memory card folder"); }
      fs::rename(t, p);
    };
    std::vector<std::string> gone;
    for (auto& p : dirty) {
      auto i = nodes.find(p);
      if (i == nodes.end()) { gone.push_back(p); continue; }
      if (i->second.attr & 0x20) fs::create_directories(host(p)); else { fs::create_directories(host(parent(p))); put(host(p), i->second.data.data(), i->second.data.size()); }
    }
    std::ostringstream o;
    for (auto& [p, n] : nodes) o << std::hex << n.attr << ' ' << n.made << ' ' << n.changed << std::dec << ' ' << n.data.size() << ' ' << index(p) << '\n';
    put(fs::path(folder) / "index.txt", o.str().data(), o.str().size());
    for (auto i = gone.rbegin(); i != gone.rend(); ++i) { std::error_code e; fs::remove(host(*i), e); }  // files, and directories that are empty
    dirty.clear();
  }
  static std::string index(const std::string& p) { std::string o; for (size_t at = 0; at < p.size();) { size_t e = std::min(p.find('/', at + 1), p.size()); o += "/" + escape(p.substr(at + 1, e - at - 1)); at = e; } return o; }

  Handle* handle(u32 fd) { return fd < open.size() && open[fd].live ? &open[fd] : nullptr; }
  s32 makeDir(const std::string& name, u64 now) {
    std::string p;
    if (!resolve(name, p) || p.empty()) { refused++; return Denied; }
    if (nodes.count(p) || !isDir(parent(p))) return NoEntry;
    if (clashes(p)) { refused++; return Denied; }
    if (room() < 3) return Full;
    nodes[p] = {kDir, now, now, {}}; dirty.insert(p); sync();
    return 0;
  }
  s32 openFile(const std::string& name, u32 flags, u64 now) {  // 1 read, 2 write, 0x200 create, 0x40 make a directory
    if (flags & 0x40) return makeDir(name, now);
    std::string p;
    if (!resolve(name, p) || p.empty()) { refused++; return Denied; }
    auto i = nodes.find(p);
    if (i == nodes.end()) {
      if (!(flags & 0x200) || !isDir(parent(p))) return NoEntry;
      if (clashes(p)) { refused++; return Denied; }
      if (room() < 2) return Full;
      nodes[p] = {kFile, now, now, {}}; dirty.insert(p);
    } else if (i->second.attr & 0x20) return Denied;
    else if ((flags & 1 && !(i->second.attr & 1)) || (flags & 2 && !(i->second.attr & 2))) return Denied;
    u32 fd = 0; while (fd < open.size() && open[fd].live) fd++;
    if (fd > 2) return TooMany;  // the driver allows three open files
    if (fd == open.size()) open.push_back({});
    open[fd] = {p, 0, flags, true};
    return s32(fd);
  }
  s32 closeFile(u32 fd) { auto h = handle(fd); if (!h) return Denied; h->live = false; if (h->flags & 0x202) sync(); return 0; }
  s32 flush(u32 fd) { if (!handle(fd)) return Denied; sync(); return 0; }
  s32 seek(u32 fd, s32 off, u32 origin) {
    auto h = handle(fd); if (!h || origin > 2) return Denied;
    s64 at = s64(off) + (origin == 1 ? h->at : origin == 2 ? s64(nodes[h->path].data.size()) : 0);
    if (at < 0 || at > s64(kClusters) * 1024) return Denied;
    return s32(h->at = u32(at));
  }
  s32 read(u32 fd, u32 n, std::vector<u8>& out) {
    auto h = handle(fd); if (!h || !(h->flags & 1)) return Denied;
    auto& d = nodes[h->path].data;
    n = std::min(n, u32(d.size()) - std::min(h->at, u32(d.size())));
    out.assign(d.begin() + h->at * (n != 0), d.begin() + h->at * (n != 0) + n); h->at += n; reads += n;
    return s32(n);
  }
  s32 write(u32 fd, const u8* p, u32 n, u64 now) {
    auto h = handle(fd); if (!h || !(h->flags & 2)) return Denied;
    auto& f = nodes[h->path];
    if (h->at + u64(n) > f.data.size()) {
      if ((h->at + u64(n) + 1023) / 1024 - (f.data.size() + 1023) / 1024 > room()) return Full;
      f.data.resize(h->at + n);
    }
    if (n) std::memcpy(&f.data[h->at], p, n);
    h->at += n; f.changed = now; written += n; dirty.insert(h->path);
    return s32(n);
  }
  s32 chdir(const std::string& name) { std::string p; if (!resolve(name, p) || !isDir(p)) return NoEntry; cwd = p; return 0; }
  s32 remove(const std::string& name) {
    std::string p;
    if (!resolve(name, p) || p.empty()) { refused++; return Denied; }
    if (!nodes.count(p)) return NoEntry;
    for (auto& [q, _] : nodes) if (under(q, p)) return NotEmpty;
    for (auto& h : open) if (h.live && h.path == p) return Denied;
    nodes.erase(p); dirty.insert(p); sync();
    return 0;
  }
  // 64-byte directory records: two times, size, attributes and a 32-byte name.
  static void record(u8* o, const std::string& name, const Node& n) {
    std::memset(o, 0, 64); std::memcpy(o, &n.made, 8); std::memcpy(o + 8, &n.changed, 8);
    u32 size = u32(n.data.size()); u16 attr = u16(n.attr);
    std::memcpy(o + 16, &size, 4); std::memcpy(o + 20, &attr, 2); std::memcpy(o + 32, name.data(), std::min<size_t>(name.size(), 31));
  }
  std::vector<std::pair<std::string, Node>> found; size_t next = 0;
  s32 list(const std::string& pattern, bool more, u32 max, std::vector<u8>& out) {
    if (!more) {
      std::string p; found.clear(); next = 0;
      if (!resolve(pattern, p, true)) { refused++; return Denied; }
      const std::string dir = parent(p), want = leaf(p);
      if (!isDir(dir)) return NoEntry;
      if (want.find_first_of("*?") != want.npos) {
        Node here = dir.empty() ? Node{kDir, 0, 0, {}} : nodes[dir];
        for (const char* n : {".", ".."}) if (match(want.c_str(), n)) found.push_back({n, here});
      }
      for (auto& [q, n] : nodes) if (child(q, dir) && match(want.c_str(), leaf(q).c_str())) {
        Node copy = n;
        if (n.attr & 0x20) copy.data.resize(2 + size_t(std::count_if(nodes.begin(), nodes.end(), [&](auto& x) { return child(x.first, q); })));  // entry count
        found.push_back({leaf(q), std::move(copy)});
      }
    }
    u32 n = u32(std::min<size_t>(max, found.size() - next));
    out.resize(n * 64);
    for (u32 i = 0; i < n; i++, next++) record(&out[i * 64], found[next].first, found[next].second);
    return s32(n);
  }
  s32 info(const std::string& name, u32 what, const u8* in) {  // 1 creation time, 2 change time, 4 attributes, 0x10 name
    std::string p; if (!resolve(name, p) || !nodes.count(p)) return NoEntry;
    auto& n = nodes[p];
    if (what & 1) std::memcpy(&n.made, in, 8);
    if (what & 2) std::memcpy(&n.changed, in + 8, 8);
    if (what & 4) { u16 a; std::memcpy(&a, in + 20, 2); n.attr = (n.attr & 0x8030) | (a & 0x7FCF); }
    dirty.insert(p);
    if (what & 0x10) {
      std::string to(reinterpret_cast<const char*>(in + 32), strnlen(reinterpret_cast<const char*>(in + 32), 32)), q = parent(p) + "/" + to;
      if (!valid(to) || nodes.count(q) || clashes(q)) return Denied;
      std::map<std::string, Node> kept;
      for (auto& [x, y] : nodes) if (x == p || under(x, p)) { dirty.insert(x); dirty.insert(q + x.substr(p.size())); kept[q + x.substr(p.size())] = std::move(y); } else kept[x] = std::move(y);
      nodes = std::move(kept);
    }
    sync();
    return 0;
  }
};

// Exercises persistence and hostile names in a scratch folder, which must not exist yet.
inline bool cardCheck(const std::string& scratch) {
  namespace fs = std::filesystem;
  if (fs::exists(scratch)) throw std::runtime_error("scratch folder already exists: " + scratch);
  bool ok = true;
  std::vector<u8> body(5000), out;
  for (size_t i = 0; i < body.size(); i++) body[i] = u8(i * 7);
  const std::string dir = scratch + "/card";
  {
    Card c; c.load(dir, true);
    ok &= c.room() == Card::kClusters && c.openFile("/SAVE/a", 1, 1) == Card::NoEntry && c.openFile("/SAVE", 0x40, 1) == 0 && c.openFile("SAVE", 0x40, 1) == Card::NoEntry;
    s32 fd = c.openFile("/SAVE/da:ta \x83.x", 0x203, 1);
    ok &= fd == 0 && c.write(0, body.data(), 5000, 2) == 5000 && c.seek(0, 100, 0) == 100 && c.write(0, body.data(), 4, 2) == 4 && c.closeFile(0) == 0 && c.room() < Card::kClusters - 5;
    // Escapes from the folder are resolved inside the card or refused.
    ok &= c.openFile("/../../../outside", 0x202, 1) >= 0 && c.closeFile(0) == 0 && c.nodes.count("/outside") && c.openFile("/SAVE/bad\nname", 0x202, 1) == Card::Denied;
    ok &= c.openFile("/.hidden", 0x202, 1) >= 0 && c.closeFile(0) == 0 && c.remove("/SAVE") == Card::NotEmpty && c.openFile("/SAVE", 3, 1) == Card::Denied;
    ok &= c.openFile("/INDEX.TXT", 0x202, 1) == Card::Denied && c.openFile("/save", 0x40, 1) == Card::Denied && c.openFile("/SAVE/DA:ta \x83.x", 0x202, 1) == Card::Denied;
    ok &= c.openFile("/big", 0x202, 1) == 0 && c.seek(0, 8000 * 1024, 0) > 0 && c.write(0, body.data(), 1024, 1) == Card::Full && c.closeFile(0) == 0 && c.remove("/big") == 0;
  }
  for (auto& e : fs::recursive_directory_iterator(scratch)) { std::string p = fs::relative(e.path(), scratch).string(); ok &= p.rfind("card", 0) == 0 && e.path().filename().string()[0] != '.'; }
  {
    Card c; c.load(dir, true);
    ok &= c.openFile("/SAVE/da:ta \x83.x", 1, 1) == 0 && c.read(0, 9000, out) == 5000;
    std::memcpy(&body[100], std::vector<u8>(body.begin(), body.begin() + 4).data(), 4);
    ok &= out == body && c.read(0, 10, out) == 0 && c.write(0, body.data(), 1, 1) == Card::Denied && c.closeFile(0) == 0;
    ok &= c.list("/SAVE/*", false, 10, out) == 3 && out.size() == 192 && c.list("/SAVE/da*", false, 10, out) == 1 && c.list("/SAVE/da*", true, 10, out) == 0;
    ok &= c.remove("/outside") == 0 && !fs::exists(dir + "/outside") && fs::exists(dir + ".before-1/outside");  // the earlier state was kept
  }
  fs::remove_all(scratch);
  return ok;
}
}  // namespace ee
