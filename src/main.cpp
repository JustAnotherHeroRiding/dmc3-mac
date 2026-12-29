// dmc3tool: disc inspection, extraction, code discovery and ahead-of-time translation. Prints metadata only.
#include <cstdio>

#include "emit.hpp"
#include "synthetic.hpp"

static void save(const std::string& path, Bytes b) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
  f.close();
  if (!f) fail("cannot write " + path);
}

static std::string bootPath(const Iso& iso, std::map<std::string, std::string>& cnf) {
  auto f = iso.find("SYSTEM.CNF");
  if (!f) fail("SYSTEM.CNF not found");
  cnf = parseCnf(iso.read(*f, 1 << 16));
  auto b = cnf.find("BOOT2");
  if (b == cnf.end()) fail("no BOOT2 entry: not a PS2 disc");
  auto k = b->second.find(':');
  return k == std::string::npos ? b->second : b->second.substr(k + 1);
}

static void archive(const std::string& path) {
  MappedFile m(path);
  for (auto& f : zipEntries(m.bytes()))
    std::printf("entry size=%llu packed=%llu method=%u crc32=%08x encrypted=%d name=%s\n", f.size, f.packed, f.method, f.crc, f.flags & 1, f.name.c_str());
}

static void extract(const std::string& path, const std::string& out) {
  MappedFile m(path);
  auto v = zipEntries(m.bytes());
  auto big = std::max_element(v.begin(), v.end(), [](auto& a, auto& b) { return a.size < b.size; });
  if (big == v.end()) fail("archive is empty");
  zipExtract(m.bytes(), *big, out);
  std::printf("extracted %llu bytes, CRC32 %08x verified\n", big->size, big->crc);
}

static void disc(const std::string& path) {
  MappedFile m(path);
  Iso iso(m.bytes());
  std::map<std::string, std::string> cnf;
  std::string boot = bootPath(iso, cnf);
  std::printf("volume=%s system=%s created=%s sector=%u image_sectors=%llu volume_sectors=%u files=%zu\n", iso.volume.c_str(), iso.system.c_str(),
              iso.created.c_str(), iso.stride(), iso.imageSectors(), iso.sectors, iso.files.size());
  for (auto& [k, v] : cnf) std::printf("%s=%s\n", k.c_str(), v.c_str());
  std::printf("boot file present: %s\n", iso.find(boot) ? "yes" : "NO");
  std::set<uint32_t> known;
  std::map<std::string, std::pair<uint32_t, uint64_t>> ext;
  uint32_t iop = 0;
  for (auto& f : iso.files) {
    auto stem = f.path.substr(0, f.path.find(';'));
    auto dot = stem.rfind('.');
    auto& e = ext[dot == stem.npos ? "(none)" : stem.substr(dot)];
    e.first++; e.second += f.size;
    auto head = iso.read(f, 52);
    if (!Elf::plausible(head)) continue;
    known.insert(f.lba);
    uint32_t type = rd<uint16_t>(head, 16), fl = rd<uint32_t>(head, 36);
    if (type == 2 && (fl & 0xFF0000) == 0x920000) std::printf("EE executable: %s size=%u entry=0x%08x\n", f.path.c_str(), f.size, rd<uint32_t>(head, 24));
    else iop++;
  }
  std::printf("other MIPS modules (mostly IOP drivers): %u\n", iop);
  uint32_t hidden = 0;
  for (uint64_t s = 0; s < iso.imageSectors(); s++) if (Elf::plausible(iso.sector(s)) && !known.count(uint32_t(s))) hidden++;
  std::printf("sector-aligned ELF images inside other files: %u\n", hidden);
  for (auto& [k, v] : ext) std::printf("  type %s: files=%u bytes=%llu\n", k.c_str(), v.first, v.second);
}

static void report(const Elf& e, const Analysis& a) {
  std::printf("elf type=%u flags=0x%08x ee=%s entry=0x%08x segments=%zu sections=%zu\n", e.type, e.flags, e.isEE() ? "yes" : "no", e.entry, e.segs.size(), e.secs.size());
  for (auto& s : e.segs) std::printf("  segment va=0x%08x file=%zu mem=%u flags=%u\n", s.va, s.data.size(), s.mem, s.flags);
  uint64_t range = 0;
  for (auto [lo, hi] : a.ranges) range += hi - lo;
  std::map<Op, uint32_t> hist;
  std::map<std::string, uint32_t> sub;
  uint64_t ok = 0;
  for (auto& [pc, i] : a.code) {
    uint32_t fn = i.raw & 63;
    if (i.op == Op::MMI_OTHER) sub[std::format("MMI fn={} sa={}", fn, i.sa())]++;
    if (i.op == Op::VU0_MACRO && !ee::vu0Known(i.raw)) sub[fn < 60 ? std::format("VU0 fn={}", fn) : std::format("VU0 ext={}", (fn & 3) | i.sa() << 2)]++;
    bool good = i.hasDelay() || i.op == Op::SYSCALL || i.op == Op::ERET || i.op == Op::BREAK || Emitter::stmt(i).has_value();
    ok += good;
    if (!good) hist[i.op]++;
  }
  std::printf("candidate code bytes=%llu reached=%zu instructions (%.1f%%) functions=%zu blocks=%zu\n", range, a.code.size(),
              range ? 400.0 * double(a.code.size()) / double(range) : 0, a.functions.size(), a.leaders.size());
  std::printf("pointer-discovered roots=%u indirect calls=%u jump tables=%zu unresolved indirect jumps=%zu bad targets=%zu\n", a.pointerRoots,
              a.indirectCalls, a.tables.size(), a.openJumps.size(), a.badTargets.size());
  std::printf("table targets: new roots=%u, reached before but not as a block=%u\n", a.tableRoots, a.tableLeaders);
  std::printf("translatable instructions=%llu (%.2f%%)\n", ok, a.code.empty() ? 0 : 100.0 * double(ok) / double(a.code.size()));
  for (auto& [op, n] : hist) std::printf("  not translated: %s x%u\n", opName(op), n);
  for (auto& s : e.secs) if (s.size) std::printf("  section %s va=0x%08x size=%u flags=0x%x type=%u\n", s.name.c_str(), s.va, s.size, s.flags, s.type);
  for (auto& r : a.rootNotes) std::printf("  %s\n", r.c_str());
  std::vector<std::pair<size_t, std::string>> refused;
  for (auto& [k, s] : a.refused) refused.push_back({s.size(), k});
  std::sort(refused.rbegin(), refused.rend());
  for (size_t k = 0; k < refused.size() && k < 12; k++) std::printf("  pointers after a return refused for %s: %zu\n", refused[k].second.c_str(), refused[k].first);
  for (auto& [k, n] : sub)std::printf("    %s x%u\n", k.c_str(), n);
}

int main(int argc, char** argv) try {
  std::vector<std::string> v(argv + 1, argv + argc);
  auto is = [&](const char* n, size_t k) { return !v.empty() && v[0] == n && v.size() > k; };
  if (is("archive", 1)) archive(v[1]);
  else if (is("extract", 2)) extract(v[1], v[2]);
  else if (is("disc", 1)) disc(v[1]);
  else if (is("boot", 2)) {
    MappedFile m(v[1]);
    Iso iso(m.bytes());
    std::map<std::string, std::string> cnf;
    auto f = iso.find(bootPath(iso, cnf));
    if (!f) fail("boot file missing");
    save(v[2], iso.read(*f));
    std::printf("boot executable %s size=%u\n", f->path.c_str(), f->size);
  } else if (is("analyze", 1) || is("translate", 2)) {
    bool emit = v[0] == "translate";
    MappedFile m(v[1]);
    Elf e(m.bytes());
    for (size_t k = 4; emit && k < v.size(); k++) e.relocate(v[k]);
    Analysis a(e, true);
    report(e, a);
    if (emit) {
      size_t limit = v.size() > 3 ? std::stoul(v[3]) : 0;
      Emitter em(a, limit ? limit : ~size_t(0));
      em.write(v[2], 200);
      std::printf("emitted functions=%zu instructions=%llu\n", em.count(), em.translated);
      for (auto& [k, n] : em.unsupported) std::printf("  emitted as explicit stop: %s x%u\n", k.c_str(), n);
    }
  } else if (is("synthetic", 1)) {
    save(v[1], Synthetic::zip(Synthetic::iso(Synthetic().elf())));
  } else {
    std::fprintf(stderr, "usage: dmc3tool archive <zip> | extract <zip> <iso> | disc <iso> | boot <iso> <elf> | analyze <elf> |\n"
                         "       translate <elf> <outdir> [max-functions|0 [src:dst:len ...]] | synthetic <zip>\n");
    return 64;
  }
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
