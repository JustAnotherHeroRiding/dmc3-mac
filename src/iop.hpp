// The sound processor. Runs the sound modules the game uploads from its own disc on an interpreter of the processor's instruction
// set, against a high-level model of the system libraries they import and the sound chip. Contains no firmware.
// Time is counted in processor cycles, assuming one per instruction. Unknown library calls are counted in `problems`.
#pragma once
#include <deque>
#include <functional>
#include <map>
#include <string>

#include "container.hpp"
#include "spu2.hpp"

namespace ee {
struct Iop {
  static constexpr u64 kHz = 36864000;
  static constexpr u32 kSize = 2u << 20, kFrame = kHz / 48000, kReturn = 0xBFC00000u, kExit = 0xBFC00004u, kServed = 0xBFC00008u, kIntStack = 0x17FF0;
  enum Status : u32 { Run = 1, Ready = 2, Wait = 4, Dormant = 16 };
  enum Why : u32 { None, Sleep, Delay, OnSema, OnEvent, OnBox, OnBlank, OnRpc };
  struct Regs { u32 r[32]{}, hi = 0, lo = 0, pc = 0, npc = 0; };
  struct Request { u32 sid, fn, size, recv, room, mode, packet, words[4]; };
  struct Thread {
    Regs regs; u32 status = 0, entry = 0, stack = 0, size = 0, gp = 0, attr = 0, option = 0, first = 0, prio = 0, wakeups = 0;
    u32 why = None, on = 0, bits = 0, mode = 0, to = 0; u64 due = ~0ull, order = 0; Request job{};
  };
  struct Event { u32 attr, option, init, bits; };
  struct Sema { u32 attr, option; s32 init, max, count; };
  struct Box { u32 attr, option; std::deque<u32> mail; };
  struct Handler { u32 fn = 0, arg = 0, gp = 0; };
  struct Timer { u32 unit = 1; Handler call; u64 period = 0, due = ~0ull; };
  struct Server { u32 fn, buffer, queue; };
  struct Dma { bool busy = false, stream = false; u32 at = 0, left = 0; u64 due = ~0ull; };

  std::vector<u8>& ram;
  std::function<u32(u32)> alloc;
  std::function<void(u32)> release;
  std::function<void(u32 dst, const u8*, u32)> toEe;
  std::function<void(u32 src, u8*, u32)> fromEe;
  std::function<void(const Request&, u32 result)> reply;

  Spu2 spu;
  Regs c;
  u64 now = 0, spuNext = kFrame, order = 1, steps = 0;
  std::vector<Thread> threads{1};  // index 0 unused
  std::map<u32, Event> events; std::map<u32, Sema> semas; std::map<u32, Box> boxes; std::vector<Timer> timers;
  u32 cur = 0, nextId = 1;
  u32 depth = 0; bool ints = true, look = false;
  std::map<u32, Handler> handlers; u64 enabled = 0, pending = 0;
  std::map<std::string, std::vector<u32>> exports;
  std::map<u32, Server> servers; std::map<u32, std::deque<Request>> queues;
  Dma dma[2]; u16 pad16 = 0; std::vector<u8> io = std::vector<u8>(0x1000), scratch = std::vector<u8>(0x400);
  std::map<std::string, u64> problems; bool dead = false; std::string fatal; u64 texts = 0;

  Iop(std::vector<u8>& memory, u64 at) : ram(memory), now(at), spuNext(at + kFrame) { spu.feed = [this](u32 n, u32 half) { return feed(n, half); }; }
  Iop(const Iop&) = delete;

  std::string problem(const char* f, u32 a = 0, u32 b = 0) { char s[120]; std::snprintf(s, sizeof s, f, a, b); problems[s]++; return s; }
  void die(const char* f, u32 a, u32 b = 0) { const std::string s = problem(f, a, b); if (!dead) fatal = s; dead = look = true; }
  // Moves the problems into `notes` and tells each kind once. False when the processor has stopped for good, for the reason in `fatal`.
  bool faults(std::map<std::string, u64>& notes, const std::function<void(const std::string&)>& tell) {
    for (auto& [what, n] : problems) { u64& seen = notes["sound processor: " + what]; if (!seen && tell) tell(what); seen += n; }
    problems.clear();
    return !dead;
  }
  static u32 reg(u32 at) { return 0x1F801000 + at; }

  // Memory --------------------------------------------------------------------------------------------------------------
  u8* at(u32 a, u32 n = 1) { a &= 0x1FFFFFFF; return u64(a) + n <= kSize ? &ram[a] : nullptr; }
  template <class T> T load(u32 a) {
    const u32 p = a & 0x1FFFFFFF; T v{};
    if (p < 0x800000) { std::memcpy(&v, &ram[p & (kSize - sizeof(T))], sizeof(T)); return v; }
    return T(ioRead(p, sizeof(T)));
  }
  template <class T> void store(u32 a, T v) {
    const u32 p = a & 0x1FFFFFFF;
    if (p < 0x800000) std::memcpy(&ram[p & (kSize - sizeof(T))], &v, sizeof(T)); else ioWrite(p, u32(v), sizeof(T));
  }
  u32 word(u32 a) { return load<u32>(a); }
  std::string text(u32 a) { std::string s; for (u8 ch; s.size() < 1024 && (ch = load<u8>(a++));) s += char(ch); return s; }
  u32 ioWord(u32 off) { u32 v; std::memcpy(&v, &io[off], 4); return v; }
  void ioSet(u32 off, u32 v) { std::memcpy(&io[off], &v, 4); }

  u32 ioRead(u32 p, u32 n) {
    if (p >= 0x1F900000 && p < 0x1F900800) { u32 v = spu.read(p); if (n == 4) v |= u32(spu.read(p + 2)) << 16; return v; }
    if (p >= 0x1F800000 && p < 0x1F800400) { u32 v = 0; std::memcpy(&v, &scratch[p & 0x3FF & ~(n - 1)], n); return v; }
    if (p >= 0x1F801000 && p < 0x1F802000) { u32 v = 0; std::memcpy(&v, &io[p & 0xFFF & ~(n - 1)], n); return v; }
    if (p != 0x1FFE0130) problem("read of unmodelled device address 0x%08x", p);
    return 0;
  }
  void ioWrite(u32 p, u32 v, u32 n) {
    if (p >= 0x1F900000 && p < 0x1F900800) { spu.write(p, u16(v)); if (n == 4) spu.write(p + 2, u16(v >> 16)); return; }
    if (p >= 0x1F800000 && p < 0x1F800400) { std::memcpy(&scratch[p & 0x3FF & ~(n - 1)], &v, n); return; }
    if (p >= 0x1F801000 && p < 0x1F802000) {
      std::memcpy(&io[p & 0xFFF & ~(n - 1)], &v, n);
      if ((p & ~3u) == 0x1F8010C8) transfer(0); else if ((p & ~3u) == 0x1F801508) transfer(1);
      return;
    }
    if (p != 0x1FFE0130) problem("write to unmodelled device address 0x%08x", p);
  }

  // Sound memory transfers. With the input stream on, the chip takes a kilobyte (256 frames, left then right) whenever half of its
  // buffer has been played, and the transfer ends when the last one is taken.
  static u32 channel(u32 n) { return n ? 0x500 : 0x0C0; }
  void transfer(u32 n) {
    const u32 b = channel(n), chcr = ioWord(b + 8), bcr = ioWord(b + 4); auto& d = dma[n]; auto& core = spu.core[n];
    if (!(chcr >> 24 & 1)) { d = {}; return; }
    const u32 size = (bcr & 0xFFFF) * std::max(bcr >> 16, 1u) * 4;
    d = {true, core.input.on && (chcr & 1), ioWord(b) & 0x1FFFFC, size, ~0ull};
    if (d.stream) return;
    spu.touch(core.tsa, size / 2);
    for (u32 i = 0; i < size; i += 2, core.tsa = (core.tsa + 1) & (Spu2::kWords - 1)) {
      u8* m = &ram[(d.at + i) & (kSize - 2)];
      if (chcr & 1) std::memcpy(&spu.mem[core.tsa], m, 2); else std::memcpy(m, &spu.mem[core.tsa], 2);
    }
    d.at += size; d.left = 0; d.due = now + 64 + size / 2;
  }
  bool feed(u32 n, u32 half) {
    auto& d = dma[n];
    if (!d.busy || !d.stream || !d.left) return false;
    for (u32 k = 0; k < 2; k++) for (u32 i = 0; i < 256; i++) std::memcpy(&spu.mem[0x2000 + n * 0x400 + k * 0x200 + half * 256 + i], &ram[(d.at + k * 512 + i * 2) & (kSize - 2)], 2);
    d.at += 1024; d.left -= std::min(d.left, 1024u); ioSet(channel(n), d.at);
    if (!d.left) d.due = now;
    return true;
  }

  // Scheduling ----------------------------------------------------------------------------------------------------------
  Thread* thread(u32 id) { if (!id) id = cur; return id && id < threads.size() && threads[id].status ? &threads[id] : nullptr; }
  void wake(Thread& t, u32 result) { t.regs.r[2] = result; t.why = None; t.due = ~0ull; t.status = Ready; t.order = order++; look = true; }
  // Blocks the running thread. Its registers already hold the state after the call.
  void block(u32 why, u32 on, u64 due = ~0ull) {
    if (depth || !cur) { problem("wait of kind %u outside a thread", why); return; }
    auto& t = threads[cur]; t.regs = c; t.status = Wait; t.why = why; t.on = on; t.due = due; ints = look = true;
  }
  void schedule() {
    if (depth || !ints) return;
    u32 best = 0;
    for (u32 i = 1; i < threads.size(); i++) {
      auto& t = threads[i];
      if (t.status != Ready && t.status != Run) continue;
      if (!best || t.prio < threads[best].prio || (t.prio == threads[best].prio && threads[best].status != Run && (t.status == Run || t.order < threads[best].order))) best = i;
    }
    if (best == cur && (!cur || threads[cur].status == Run)) return;
    if (cur && threads[cur].status == Run) { threads[cur].regs = c; threads[cur].status = Ready; }
    cur = best;
    if (best) { c = threads[best].regs; threads[best].status = Run; }
  }
  // Runs a handler to its end on the interrupt stack. Handlers cannot wait.
  u32 call(const Handler& h, u32 a0) {
    const Regs saved = c; const bool was = ints; depth++; ints = false;
    c.r[4] = a0; c.r[28] = h.gp; c.r[29] = kIntStack - 64 - depth * 0x800; c.r[31] = kReturn; c.pc = h.fn; c.npc = h.fn + 4;
    for (u32 n = 0; c.pc != kReturn && !dead; n++) { if (n > 20000000) { die("handler 0x%x does not return", h.fn); break; } step(); }
    const u32 v = c.r[2]; c = saved; ints = was; depth--; look = true;
    return v;
  }
  void raise(u32 irq) { if (irq < 32 || enabled >> irq & 1) pending |= 1ull << irq; }
  void interrupts() {
    while (ints && !depth && !dead && (pending & enabled)) {
      const u32 irq = u32(std::countr_zero(pending & enabled)); pending &= ~(1ull << irq);
      auto h = handlers.find(irq);
      if (h == handlers.end() || !call(h->second, h->second.arg)) enabled &= ~(1ull << irq);
    }
  }
  u64 next() const {
    u64 t = std::min({spuNext, dma[0].due, dma[1].due});
    for (auto& x : timers) t = std::min(t, x.due);
    for (auto& x : threads) t = std::min(t, x.due);
    return t;
  }
  void happen() {
    while (spuNext <= now) { spu.tick(); spuNext += kFrame; }
    if (spu.irq) { spu.irq = false; raise(9); }
    for (u32 n = 0; n < 2; n++)
      if (dma[n].due <= now) { dma[n] = {}; const u32 b = channel(n) + 8; ioSet(b, ioWord(b) & ~(1u << 24)); raise(n ? 0x28 : 0x24); }
    for (size_t i = 0; i < timers.size() && ints; i++)
      if (timers[i].due <= now) {
        const u32 again = call(timers[i].call, timers[i].call.arg); auto& t = timers[i];
        if (again) { t.period = u64(again) * t.unit; t.due = std::max(t.due + t.period, now + 1); } else t.due = ~0ull;
      }
    for (auto& t : threads) if (t.due <= now) wake(t, 0);
  }
  void run(u64 until) {
    while (now < until && !dead) {
      happen(); interrupts(); schedule(); look = false;
      const u64 stop = std::min(until, std::max(next(), now + 1));
      if (!cur) { now = stop; continue; }
      while (now < stop && !look) step();
    }
    now = std::max(now, until);
  }
  void blank() { for (auto& t : threads) if (t.status == Wait && t.why == OnBlank) wake(t, 0); }

  // Modules --------------------------------------------------------------------------------------------------------------
  static constexpr const char* kLibraries[] = {"sysmem", "loadcore", "intrman", "sifman", "sifcmd", "stdio", "sysclib", "thbase", "thevent", "thsemap", "thmsgbx", "timrman", "vblank"};
  enum Library : u32 { Sysmem, Loadcore, Intrman, Sifman, Sifcmd, Stdio, Sysclib, Thbase, Thevent, Thsemap, Thmsgbx, Timrman, Vblank };
  static std::string libraryName(const u8* p) { return std::string(reinterpret_cast<const char*>(p), strnlen(reinterpret_cast<const char*>(p), 8)); }
  // Places a relocatable module at `base`, links its imports and runs its start function. False when the start function fails.
  bool start(Bytes d, u32 base, u32 size, const std::string& args) {
    const u32 ph = rd<uint32_t>(d, 28), sh = rd<uint32_t>(d, 32); u32 gp = 0;
    std::memset(&ram[base], 0, size);
    for (u32 i = 0; i < rd<uint16_t>(d, 44); i++) {
      const u32 o = ph + i * 32;
      if (rd<uint32_t>(d, o) != 1) continue;
      const u32 va = rd<uint32_t>(d, o + 8), n = rd<uint32_t>(d, o + 16);
      if (u64(va) + n > size) return false;
      Bytes b = slice(d, rd<uint32_t>(d, o + 4), n); std::copy(b.begin(), b.end(), ram.begin() + base + va);
    }
    for (u32 i = 0; i < rd<uint16_t>(d, 48); i++) {
      const u32 o = sh + i * 40, type = rd<uint32_t>(d, o + 4), from = rd<uint32_t>(d, o + 16), n = rd<uint32_t>(d, o + 20);
      if (type == 0x70000080) gp = rd<uint32_t>(d, from + 8) + base;
      if (type != 9) continue;
      std::vector<u32> high;  // upper halves wait for the lower half that completes their address
      for (u32 j = 0; j + 8 <= n; j += 8) {
        const u32 where = rd<uint32_t>(d, from + j), kind = rd<uint32_t>(d, from + j + 4) & 255;
        if (where + 4 > size) return false;
        u32 w = word(base + where);
        if (kind == 2) store(base + where, w + base);
        else if (kind == 4) store(base + where, (w & 0xFC000000) | ((w + (base >> 2)) & 0x03FFFFFF));
        else if (kind == 5) high.push_back(where);
        else if (kind == 6) {
          const u32 low = u32(s32(s16(w)));
          for (u32 h : high) { const u32 v = word(base + h), full = (v << 16) + low + base; store(base + h, (v & 0xFFFF0000) | ((full + 0x8000) >> 16)); }
          high.clear(); store(base + where, (w & 0xFFFF0000) | ((low + base) & 0xFFFF));
        } else if (kind) { problem("module relocation of type %u", kind); return false; }
      }
    }
    for (u32 a = base; a + 20 <= base + size; a += 4) {
      if (word(a) != 0x41E00000 || word(a + 4)) continue;
      const std::string name = libraryName(&ram[a + 12]); auto real = exports.find(name);
      u32 lib = 0; while (lib < std::size(kLibraries) && name != kLibraries[lib]) lib++;
      for (u32 s = a + 20; s + 8 <= base + size && word(s) == 0x03E00008; s += 8) {
        const u32 n = word(s + 4) & 0xFFFF;
        if (real != exports.end() && n < real->second.size()) store(s, 0x08000000 | (real->second[n] >> 2 & 0x03FFFFFF));
        else store(s, 0xFC000000 | lib << 16 | n);
      }
    }
    const u32 id = create({0, 0, rd<uint32_t>(d, 24) + base, 0x2000, 8}, gp);
    if (!id) return false;
    auto& t = threads[id]; begin(id, 1);
    u32 top = t.stack, count = 1, list = top + 64;  // the arguments lie at the bottom of the stack, far from its use
    store(top, 0u); store(list, top);
    std::copy(args.begin(), args.end(), ram.begin() + top + 256);
    for (u32 i = 0; i < args.size() && count < 32; count++) { store(list + count * 4, top + 256 + i); i += u32(strnlen(args.data() + i, args.size() - i)) + 1; }
    t.regs.r[4] = count; t.regs.r[5] = list;
    for (const u64 limit = now + kHz; threads[id].status != Dormant && now < limit && !dead;) run(now + 1000);
    if (dead || threads[id].status != Dormant) return false;
    remove(id);
    return true;
  }
  void remove(u32 id) { threads[id].status = 0; release(threads[id].stack); }
  struct Plan { u32 attr, option, entry, stack, prio; };
  u32 create(const Plan& p, u32 gp) {
    Thread t; t.status = Dormant; t.attr = p.attr; t.option = p.option; t.entry = p.entry; t.size = (p.stack + 255) & ~255u; t.first = t.prio = p.prio; t.gp = gp;
    t.stack = alloc(t.size);
    if (!t.stack) return 0;
    u32 id = 1; while (id < threads.size() && threads[id].status) id++;
    if (id == threads.size()) threads.push_back(t); else threads[id] = t;
    return id;
  }
  void begin(u32 id, u32 arg) {
    auto& t = threads[id]; t.regs = {}; t.regs.r[4] = arg; t.regs.r[28] = t.gp; t.regs.r[29] = t.stack + t.size - 32; t.regs.r[31] = kExit;
    t.regs.pc = t.entry; t.regs.npc = t.entry + 4; t.prio = t.first; t.wakeups = 0; t.why = None; t.due = ~0ull; t.status = Ready; t.order = order++; look = true;
  }

  // Remote calls. A server thread stays inside its service loop and is sent into the service function for each request.
  bool request(const Request& q) {
    auto s = servers.find(q.sid);
    if (s == servers.end()) return false;
    queues[s->second.queue].push_back(q);
    for (auto& t : threads) if (t.status == Wait && t.why == OnRpc && t.on == s->second.queue) { const u32 v = t.regs.r[2]; wake(t, v); serve(t, t.regs); break; }
    return true;
  }
  void serve(Thread& t, Regs& r) {
    auto& q = queues[t.on];
    t.job = q.front(); q.pop_front();
    const auto s = servers[t.job.sid];
    r.r[4] = t.job.fn; r.r[5] = s.buffer; r.r[6] = t.job.size; r.r[31] = kServed; r.pc = s.fn; r.npc = s.fn + 4;
  }
  void loop(u32 queue) {
    auto& t = threads[cur]; t.on = queue;
    if (queues[queue].empty()) block(OnRpc, queue); else serve(t, c);
  }

  // Library functions, by library and ordinal ---------------------------------------------------------------------------
  u32 arg(u32 i) { return i < 4 ? c.r[4 + i] : word(c.r[29] + i * 4); }
  std::string format(const std::string& f, u32 first) {
    std::string o;
    for (size_t i = 0; i < f.size(); i++) {
      if (f[i] != '%') { o += f[i]; continue; }
      std::string s = "%"; i++;
      while (i < f.size() && std::strchr("-+ #0123456789.lh", f[i])) { if (f[i] != 'l' && f[i] != 'h') s += f[i]; i++; }
      if (i >= f.size()) break;
      if (f[i] == '%') { o += '%'; continue; }
      const u32 v = arg(first++); char b[300];
      if (f[i] == 's') std::snprintf(b, sizeof b, (s + "s").c_str(), text(v).c_str());
      else if (std::strchr("diuxXoc", f[i])) std::snprintf(b, sizeof b, (s + f[i]).c_str(), v);
      else if (f[i] == 'p') std::snprintf(b, sizeof b, "%08x", v);
      else { problem("text format %%%c", u32(f[i])); b[0] = 0; }
      o += b;
    }
    return o;
  }
  bool holds(Thread& t, Event& e) {
    if (t.mode & 1 ? !(e.bits & t.bits) : (e.bits & t.bits) != t.bits) return false;
    if (t.to) store(t.to, e.bits);
    if (t.mode & 0x10) e.bits = 0;
    return true;
  }
  void library(u32 lib, u32 n) {
    const u32 a0 = c.r[4], a1 = c.r[5], a2 = c.r[6], a3 = c.r[7]; u32& v = c.r[2];
    c.pc = c.r[31]; c.npc = c.pc + 4;
    auto copy = [&](u32 to, u32 from, u32 size) { u8 *p = at(to, size), *q = at(from, size); if (p && q) std::memmove(p, q, size); else problem("memory copy outside memory"); };
    switch (lib << 8 | n) {
      case Sysmem << 8 | 14: case Stdio << 8 | 4: texts++; v = 0; return;  // console text is counted, not shown
      case Loadcore << 8 | 4: case Loadcore << 8 | 5: return;
      case Loadcore << 8 | 6: {
        std::vector<u32> f; for (u32 p = a0 + 20, x; (x = word(p)); p += 4) f.push_back(x);
        if (u8* p = at(a0 + 12, 8)) exports[libraryName(p)] = f;
        v = 0; return;
      }
      case Intrman << 8 | 4: v = handlers.count(a0) ? u32(-104) : 0; if (!v) handlers[a0] = {a2, a3, c.r[28]}; return;
      case Intrman << 8 | 5: v = handlers.erase(a0) ? 0 : u32(-105); return;
      case Intrman << 8 | 6: enabled |= 1ull << (a0 & 63); v = 0; look = true; return;
      case Intrman << 8 | 7: v = enabled >> (a0 & 63) & 1 ? 0 : u32(-103); if (a1) store(a1, v ? v : a0); enabled &= ~(1ull << (a0 & 63)); return;
      case Intrman << 8 | 17: v = ints ? 0 : u32(-102); if (a0) store(a0, u32(ints)); ints = false; return;
      case Intrman << 8 | 18: v = 0; ints = a0 != 0; look = true; return;
      case Intrman << 8 | 23: v = depth != 0; return;
      case Sifman << 8 | 5: v = 0; return;
      case Sifman << 8 | 7: {  // the same transfer list as on the EE side: from, to, size, attributes
        for (u32 i = 0; i < a1; i++) { const u32 from = word(a0 + i * 16), size = word(a0 + i * 16 + 8); if (u8* p = at(from, size)) toEe(word(a0 + i * 16 + 4), p, size); else problem("transfer from outside memory"); }
        v = nextId++; return;
      }
      case Sifman << 8 | 8: v = u32(-1); return;  // done
      case Sifman << 8 | 29: v = 1; return;
      case Sifcmd << 8 | 14: return;
      case Sifcmd << 8 | 17: servers[a1] = {a2, a3, arg(6)}; v = 0; return;
      case Sifcmd << 8 | 19: queues[a0].clear(); v = 0; return;
      case Sifcmd << 8 | 22: loop(a0); return;
      case Sifcmd << 8 | 23: if (u8* p = at(a2, a3)) fromEe(a1, p, a3); else problem("transfer to outside memory"); v = 0; return;
      case Sifcmd << 8 | 24: case Sifcmd << 8 | 25: std::erase_if(servers, [&](auto& s) { return n == 25 && s.second.queue == a0; }); if (n == 25) queues.erase(a0); v = a0; return;
      case Sysclib << 8 | 8: { const u32 ch = a0 & 255; v = u32(ch - 'A' < 26) | u32(ch - 'a' < 26) << 1 | u32(ch - '0' < 10) << 2 | u32(ch - 9 < 5 || ch == ' ') << 3 | u32(ispunct(int(ch)) && ch < 128) << 4 | u32(ch < 32 || ch == 127) << 5 | u32(ch < 128 && isxdigit(int(ch))) << 6; return; }
      case Sysclib << 8 | 11: { u8 *p = at(a0, a2), *q = at(a1, a2); v = p && q ? u32(std::memcmp(p, q, a2)) : 1; return; }
      case Sysclib << 8 | 12: case Sysclib << 8 | 13: copy(a0, a1, a2); v = a0; return;
      case Sysclib << 8 | 14: if (u8* p = at(a0, a2)) std::memset(p, int(a1), a2); else problem("memory fill outside memory"); v = a0; return;
      case Sysclib << 8 | 17: if (u8* p = at(a0, a1)) std::memset(p, 0, a1); else problem("memory fill outside memory"); return;
      case Sysclib << 8 | 19: { const std::string s = format(text(a1), 2); for (u32 i = 0; i <= s.size(); i++) store(a0 + i, u8(s.c_str()[i])); v = u32(s.size()); return; }
      case Sysclib << 8 | 22: v = u32(text(a0).compare(text(a1))); return;
      case Sysclib << 8 | 23: { const std::string s = text(a1); for (u32 i = 0; i <= s.size(); i++) store(a0 + i, u8(s.c_str()[i])); v = a0; return; }
      case Sysclib << 8 | 27: v = u32(text(a0).size()); return;
      case Sysclib << 8 | 29: v = u32(std::strncmp(text(a0).c_str(), text(a1).c_str(), a2)); return;
      case Sysclib << 8 | 30: { const std::string s = text(a1); for (u32 i = 0; i < a2; i++) store(a0 + i, u8(i < s.size() ? s[i] : 0)); v = a0; return; }
      case Sysclib << 8 | 36: { const std::string s = text(a0); char* e; v = u32(std::strtol(s.c_str(), &e, int(a2))); if (a1) store(a1, a0 + u32(e - s.c_str())); return; }
      case Thbase << 8 | 4: { v = create({word(a0), word(a0 + 4), word(a0 + 8), word(a0 + 12), word(a0 + 16)}, c.r[28]); if (!v) v = u32(-400); return; }
      case Thbase << 8 | 5: if (auto t = thread(a0); t && a0 && t->status == Dormant) { remove(a0); v = 0; } else v = u32(-407); return;
      case Thbase << 8 | 6: if (auto t = thread(a0); t && a0 && t->status == Dormant) { begin(a0, a1); v = 0; } else v = u32(-407); return;
      case Thbase << 8 | 10: if (auto t = thread(a0); t && a0 != cur) { t->status = Dormant; t->why = None; t->due = ~0ull; v = 0; } else v = u32(-407); return;
      case Thbase << 8 | 14: if (auto t = thread(a0)) { t->prio = a1; v = 0; look = true; } else v = u32(-407); return;
      case Thbase << 8 | 20: v = depth ? u32(-100) : cur; return;
      case Thbase << 8 | 22: case Thbase << 8 | 23:
        if (auto t = thread(a0)) {
          const u32 w[] = {t->attr, t->option, t->status, t->entry, t->stack, t->size, t->gp, t->first, t->prio, t->why, t->on, t->wakeups, 0};
          for (u32 i = 0; i < std::size(w); i++) store(a1 + i * 4, w[i]);
          v = 0;
        } else v = u32(-407);
        return;
      case Thbase << 8 | 24: v = 0; if (threads[cur].wakeups) threads[cur].wakeups--; else block(Sleep, 0); return;
      case Thbase << 8 | 25: case Thbase << 8 | 26:
        if (auto t = thread(a0); t && a0 && t->status != Dormant) { if (t->status == Wait && t->why == Sleep) wake(*t, 0); else t->wakeups++; v = 0; } else v = u32(-407);
        return;
      case Thbase << 8 | 33: v = 0; block(Delay, 0, now + u64(a0) * kHz / 1000000); return;
      case Thbase << 8 | 34: store(a0, u32(now)); store(a0 + 4, u32(now >> 32)); v = 0; return;
      case Thbase << 8 | 39: { const u64 t = u64(a0) * kHz / 1000000; store(a1, u32(t)); store(a1 + 4, u32(t >> 32)); return; }
      case Thbase << 8 | 40: { const u64 t = word(a0) | u64(word(a0 + 4)) << 32; store(a1, u32(t / kHz)); store(a2, u32(t % kHz * 1000000 / kHz)); return; }
      case Thbase << 8 | 43: v = u32(now); return;
      case Thbase << 8 | 45:
        if (auto t = thread(a0)) { const u32 w[] = {t->status, t->prio, t->why, t->on, t->wakeups, 0}; for (u32 i = 0; i < std::size(w); i++) store(a1 + i * 4, w[i]); v = 0; } else v = u32(-407);
        return;
      case Thevent << 8 | 4: v = nextId++; events[v] = {word(a0), word(a0 + 4), word(a0 + 8), word(a0 + 8)}; return;
      case Thevent << 8 | 5: v = events.erase(a0) ? 0 : u32(-409); for (auto& t : threads) if (t.status == Wait && t.why == OnEvent && t.on == a0) wake(t, u32(-425)); return;
      case Thevent << 8 | 6: case Thevent << 8 | 7: {
        auto e = events.find(a0); v = e == events.end() ? u32(-409) : 0;
        if (v) return;
        e->second.bits |= a1;
        for (auto& t : threads) if (t.status == Wait && t.why == OnEvent && t.on == a0 && holds(t, e->second)) wake(t, 0);
        return;
      }
      case Thevent << 8 | 8: case Thevent << 8 | 9: { auto e = events.find(a0); v = e == events.end() ? u32(-409) : 0; if (!v) e->second.bits &= a1; return; }
      case Thevent << 8 | 10: case Thevent << 8 | 11: {
        auto e = events.find(a0); v = e == events.end() ? u32(-409) : 0;
        if (v) return;
        Thread probe; auto& t = depth || !cur ? probe : threads[cur]; t.bits = a1; t.mode = a2; t.to = a3;
        if (holds(t, e->second)) return;
        if (n == 11) v = u32(-421); else block(OnEvent, a0);
        return;
      }
      case Thevent << 8 | 13: case Thevent << 8 | 14: {
        auto e = events.find(a0); v = e == events.end() ? u32(-409) : 0;
        if (v) return;
        u32 waiting = 0; for (auto& t : threads) waiting += t.status == Wait && t.why == OnEvent && t.on == a0;
        const u32 w[] = {e->second.attr, e->second.option, e->second.init, e->second.bits, waiting, 0, 0};
        for (u32 i = 0; i < std::size(w); i++) store(a1 + i * 4, w[i]);
        return;
      }
      case Thsemap << 8 | 4: v = nextId++; semas[v] = {word(a0), word(a0 + 4), s32(word(a0 + 8)), s32(word(a0 + 12)), s32(word(a0 + 8))}; return;
      case Thsemap << 8 | 5: v = semas.erase(a0) ? 0 : u32(-408); for (auto& t : threads) if (t.status == Wait && t.why == OnSema && t.on == a0) wake(t, u32(-425)); return;
      case Thsemap << 8 | 6: case Thsemap << 8 | 7: {
        auto s = semas.find(a0); v = s == semas.end() ? u32(-408) : 0;
        if (v) return;
        if (Thread* t = waiter(OnSema, a0, s->second.attr & 1)) wake(*t, 0); else if (s->second.count < s->second.max) s->second.count++; else v = u32(-420);
        return;
      }
      case Thsemap << 8 | 8: case Thsemap << 8 | 9: {
        auto s = semas.find(a0); v = s == semas.end() ? u32(-408) : 0;
        if (v) return;
        if (s->second.count > 0) s->second.count--; else if (n == 9) v = u32(-419); else block(OnSema, a0);
        return;
      }
      case Thmsgbx << 8 | 4: v = nextId++; boxes[v] = {word(a0), word(a0 + 4), {}}; return;
      case Thmsgbx << 8 | 5: v = boxes.erase(a0) ? 0 : u32(-410); return;
      case Thmsgbx << 8 | 6: case Thmsgbx << 8 | 7: {
        auto b = boxes.find(a0); v = b == boxes.end() ? u32(-410) : 0;
        if (v) return;
        if (Thread* t = waiter(OnBox, a0, b->second.attr & 1)) { store(t->to, a1); wake(*t, 0); return; }
        auto& m = b->second.mail; auto spot = m.end();
        if (b->second.attr & 4) spot = std::find_if(m.begin(), m.end(), [&](u32 x) { return load<u8>(x + 4) > load<u8>(a1 + 4); });  // by message priority
        m.insert(spot, a1); return;
      }
      case Thmsgbx << 8 | 8: case Thmsgbx << 8 | 9: {
        auto b = boxes.find(a1); v = b == boxes.end() ? u32(-410) : 0;
        if (v) return;
        if (!b->second.mail.empty()) { store(a0, b->second.mail.front()); b->second.mail.pop_front(); }
        else if (n == 9) v = u32(-424); else { block(OnBox, a1); if (cur) threads[cur].to = a0; }
        return;
      }
      case Timrman << 8 | 4: timers.push_back({unit(a0, a2), {}, 0, ~0ull}); v = u32(timers.size()); return;
      case Timrman << 8 | 20: if (auto t = timer(a0)) { t->call = {a2, a3, c.r[28]}; t->period = u64(a1) * t->unit; v = 0; } else v = u32(-151); return;
      case Timrman << 8 | 22: if (auto t = timer(a0)) { t->period = t->period / t->unit * unit(a1, a3); t->unit = unit(a1, a3); v = 0; } else v = u32(-151); return;
      case Timrman << 8 | 23: if (auto t = timer(a0); t && t->call.fn) { t->due = now + std::max<u64>(t->period, 1); v = 0; } else v = u32(-151); return;
      case Timrman << 8 | 24: if (auto t = timer(a0)) { t->due = ~0ull; v = 0; } else v = u32(-151); return;
      case Vblank << 8 | 5: v = 0; block(OnBlank, 0); return;
    }
    char s[80]; std::snprintf(s, sizeof s, "library function %s %u not implemented", lib < std::size(kLibraries) ? kLibraries[lib] : "unknown", n);
    problems[s]++; v = 0;
  }
  Thread* waiter(u32 why, u32 on, bool byPriority) {
    Thread* best = nullptr;
    for (auto& t : threads) if (t.status == Wait && t.why == why && t.on == on && (!best || (byPriority && t.prio != best->prio ? t.prio < best->prio : t.order < best->order))) best = &t;
    return best;
  }
  Timer* timer(u32 id) { return id && id <= timers.size() ? &timers[id - 1] : nullptr; }
  static u32 unit(u32 source, u32 scale) { return (source == 4 ? 2359 : source == 2 ? 3 : 1) * std::max(scale, 1u); }  // cycles per count: system clock, pixels (13.5 MHz, rounded), PAL lines

  // Instructions --------------------------------------------------------------------------------------------------------
  void special(u32 where) {
    if (where == kExit) {
      if (!cur) { die("return to nowhere", 0); return; }
      threads[cur].status = Dormant; look = true; c.npc = kExit;  // stays here should it be stepped again before the switch
    } else if (where == kServed) { reply(threads[cur].job, c.r[2]); loop(threads[cur].on); }
    else die("jump to 0x%08x", where);
  }
  void step() {
    const u32 here = c.pc, p = here & 0x1FFFFFFF; now++; steps++;
    if (here >= kReturn && here <= kServed) { special(here); return; }
    if (p >= kSize || here & 3) { die("jump to 0x%08x", here); return; }
    u32 w; std::memcpy(&w, &ram[p], 4);
    c.pc = c.npc; c.npc += 4;
    u32* r = c.r;
    const u32 rs = w >> 21 & 31, rt = w >> 16 & 31, d = w >> 11 & 31, sh = w >> 6 & 31, imm = w & 0xFFFF, se = u32(s32(s16(imm))), a = r[rs] + se;
    auto branch = [&](bool take) { if (take) c.npc = here + 4 + (se << 2); };
    switch (w >> 26) {
      case 0:
        switch (w & 63) {
          case 0: r[d] = r[rt] << sh; break;
          case 2: r[d] = r[rt] >> sh; break;
          case 3: r[d] = u32(s32(r[rt]) >> sh); break;
          case 4: r[d] = r[rt] << (r[rs] & 31); break;
          case 6: r[d] = r[rt] >> (r[rs] & 31); break;
          case 7: r[d] = u32(s32(r[rt]) >> (r[rs] & 31)); break;
          case 8: c.npc = r[rs]; break;
          case 9: { const u32 to = r[rs]; r[d] = here + 8; c.npc = to; break; }
          case 16: r[d] = c.hi; break;
          case 17: c.hi = r[rs]; break;
          case 18: r[d] = c.lo; break;
          case 19: c.lo = r[rs]; break;
          case 24: { const s64 v = s64(s32(r[rs])) * s32(r[rt]); c.lo = u32(v); c.hi = u32(u64(v) >> 32); break; }
          case 25: { const u64 v = u64(r[rs]) * r[rt]; c.lo = u32(v); c.hi = u32(v >> 32); break; }
          case 26:
            if (!r[rt]) { c.lo = s32(r[rs]) < 0 ? 1 : ~0u; c.hi = r[rs]; }
            else if (r[rs] == 0x80000000 && r[rt] == ~0u) { c.lo = 0x80000000; c.hi = 0; }
            else { c.lo = u32(s32(r[rs]) / s32(r[rt])); c.hi = u32(s32(r[rs]) % s32(r[rt])); }
            break;
          case 27: if (r[rt]) { const u32 x = r[rs], y = r[rt]; c.lo = x / y; c.hi = x % y; } else { c.lo = ~0u; c.hi = r[rs]; } break;
          case 32: case 33: r[d] = r[rs] + r[rt]; break;
          case 34: case 35: r[d] = r[rs] - r[rt]; break;
          case 36: r[d] = r[rs] & r[rt]; break;
          case 37: r[d] = r[rs] | r[rt]; break;
          case 38: r[d] = r[rs] ^ r[rt]; break;
          case 39: r[d] = ~(r[rs] | r[rt]); break;
          case 42: r[d] = s32(r[rs]) < s32(r[rt]); break;
          case 43: r[d] = r[rs] < r[rt]; break;
          default: die("instruction 0x%08x at 0x%08x", w & 63, here);
        }
        break;
      case 1: { const bool neg = s32(r[rs]) < 0; if (rt & 16) r[31] = here + 8; branch(rt & 1 ? !neg : neg); break; }
      case 3: r[31] = here + 8; [[fallthrough]];
      case 2: c.npc = (here & 0xF0000000) | (w & 0x03FFFFFF) << 2; break;
      case 4: branch(r[rs] == r[rt]); break;
      case 5: branch(r[rs] != r[rt]); break;
      case 6: branch(s32(r[rs]) <= 0); break;
      case 7: branch(s32(r[rs]) > 0); break;
      case 8: case 9: r[rt] = a; break;
      case 10: r[rt] = s32(r[rs]) < s32(se); break;
      case 11: r[rt] = r[rs] < se; break;
      case 12: r[rt] = r[rs] & imm; break;
      case 13: r[rt] = r[rs] | imm; break;
      case 14: r[rt] = r[rs] ^ imm; break;
      case 15: r[rt] = imm << 16; break;
      case 32: r[rt] = u32(s32(load<s8>(a))); break;
      case 33: r[rt] = u32(s32(load<s16>(a))); break;
      case 34: { const u32 m = load<u32>(a & ~3u), k = (a & 3) * 8; r[rt] = (r[rt] & (0x00FFFFFFu >> k)) | m << (24 - k); break; }
      case 35: r[rt] = load<u32>(a); break;
      case 36: r[rt] = load<u8>(a); break;
      case 37: r[rt] = load<u16>(a); break;
      case 38: { const u32 m = load<u32>(a & ~3u), k = (a & 3) * 8; r[rt] = k ? (r[rt] & (0xFFFFFFFFu << (32 - k))) | m >> k : m; break; }
      case 40: store(a, u8(r[rt])); break;
      case 41: store(a, u16(r[rt])); break;
      case 42: { const u32 m = load<u32>(a & ~3u), k = (a & 3) * 8; store(a & ~3u, k == 24 ? r[rt] : (m & (0xFFFFFF00u << k)) | r[rt] >> (24 - k)); break; }
      case 43: store(a, r[rt]); break;
      case 46: { const u32 m = load<u32>(a & ~3u), k = (a & 3) * 8; store(a & ~3u, k ? (m & (0xFFFFFFFFu >> (32 - k))) | r[rt] << k : r[rt]); break; }
      case 63: library(w >> 16 & 255, w & 0xFFFF); break;
      default: die("instruction of class %u at 0x%08x", w >> 26, here);
    }
    r[0] = 0;
  }
};

// Self-authored check: a relocated module that divides, calls a library, starts a thread and answers a remote call.
inline bool iopCheck() {
  std::vector<u8> ram(Iop::kSize); Iop p(ram, 0); bool ok = true;
  u32 heap = 0x80000; p.alloc = [&](u32 n) { const u32 a = heap; heap += n; return a; };
  u32 sent = 0, got = 0; p.toEe = [&](u32 dst, const u8* s, u32) { sent = dst; std::memcpy(&got, s, 4); };
  u32 answer = 0; p.reply = [&](const Iop::Request& q, u32 v) { answer = q.recv + v; };
  auto put = [&](u32 at, std::initializer_list<u32> w) { for (u32 x : w) { p.store(at, x); at += 4; } };
  auto lib = [](u32 l, u32 n) { return 0xFC000000 | l << 16 | n; };
  // thread: a queue and a server for 0x77 are registered from here; its body waits 100 us, then enters the service loop
  p.threads.push_back({}); auto& t = p.threads[1]; t.status = Iop::Dormant; t.entry = 0x1000; t.stack = 0x3000; t.size = 0x1000; t.first = 20;
  put(0x2000, {lib(Iop::Thbase, 33)}); put(0x2008, {lib(Iop::Sifcmd, 22)}); put(0x2010, {lib(Iop::Sifman, 7)});
  put(0x1000, {0x27BDFFE8, 0x0C000800, 0x24040064, 0x0C000802, 0x24045000});  // wait(100); loop(0x5000)
  // service: unsigned remainder of the first two words of the buffer, sent to the EE, function number returned
  put(0x1100, {0x8CA80000, 0x8CA90004, 0x27BDFFE8, 0xAFBF0014, 0x0109001B, 0x00805021, 0x00005810, 0xACAB0010, 0xACAA0014,
               0x24A40020, 0x0C000804, 0x24050001, 0x8FBF0014, 0x240202A0, 0x03E00008, 0x27BD0018});
  put(0x6000, {1000003, 1000}); put(0x6020, {0x6010, 0x00123450, 16, 0});
  p.servers[0x77] = {0x1100, 0x6000, 0x5000};
  p.begin(1, 0);
  p.run(2000); ok &= p.threads[1].why == Iop::Delay;
  p.run(6000); ok &= p.threads[1].why == Iop::OnRpc;
  ok &= p.request({0x77, 5, 8, 0x100, 4, 1, 0, {}}); p.run(8000);
  ok &= answer == 0x3A0 && sent == 0x123450 && got == 3 && p.word(0x6014) == 5 && p.threads[1].why == Iop::OnRpc && !p.dead && p.problems.empty();
  // unaligned store and load
  put(0x1200, {0x3C081122, 0x35083344, 0xA8880004, 0xB8880001, 0x88890004, 0x98890001, 0x03E00008, 0x01201021});
  ok &= p.call({0x1200, 0, 0}, 0x7000) == 0x11223344 && p.word(0x7000) == 0x22334400 && p.word(0x7004) == 0x11;
  return ok;
}
}  // namespace ee
