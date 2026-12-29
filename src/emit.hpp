// Ahead-of-time translation of discovered R5900 functions to C++.
#pragma once
#include <format>

#include "../runtime/ee_runtime.hpp"
#include "program.hpp"

class Emitter {
  const Analysis& a_;
  std::set<uint32_t> chosen_;
 public:
  std::map<std::string, uint32_t> unsupported;
  uint64_t translated = 0;

  explicit Emitter(const Analysis& a, size_t limit) : a_(a) {
    // Breadth-first from the entry so that a limited build still covers start-up.
    std::deque<uint32_t> q;
    auto take = [&](uint32_t f) { if (a.functions.count(f) && chosen_.size() < limit && chosen_.insert(f).second) q.push_back(f); };
    take(a.elf.entry);
    while (!q.empty()) {
      auto& fn = a.functions.at(q.front()); q.pop_front();
      for (uint32_t pc : fn.code) a.flow(pc, a.code.at(pc), [&](uint32_t t) { if (!fn.code.count(t)) take(t); }, take);
    }
    for (auto& [f, _] : a.functions) take(f);
    // Never cut a plain fallthrough into the next function, whatever the limit.
    std::vector<uint32_t> w(chosen_.begin(), chosen_.end());
    while (!w.empty()) {
      auto& fn = a.functions.at(w.back()); w.pop_back();
      for (uint32_t pc : fn.code)
        if (!a.code.at(pc).hasDelay() && !fn.code.count(pc + 4) && a.functions.count(pc + 4) && chosen_.insert(pc + 4).second) w.push_back(pc + 4);
    }
  }
  size_t count() const { return chosen_.size(); }

  static std::string name(uint32_t f) { return std::format("f_{:08x}", f); }

  // Statement for a non-control instruction; nullopt when there is no translation yet.
  static std::optional<std::string> stmt(Insn i) {
    using enum Op;
    uint32_t s = i.rs(), t = i.rt(), d = i.rd(), sa = i.sa(), fs = d, ft = t, fd = sa;
    auto G = [](uint32_t n) { return n ? std::format("c.r[{}].d[0]", n) : std::string("u64(0)"); };
    auto G32 = [](uint32_t n) { return n ? std::format("c.r[{}].w[0]", n) : std::string("0u"); };
    auto W = [](uint32_t n, const std::string& e) { return n ? std::format("c.r[{}].d[0]={};", n, e) : std::string(); };
    auto W32 = [&](uint32_t n, const std::string& e) { return W(n, "sx(" + e + ")"); };
    auto WQ = [](uint32_t n, const std::string& e) { return n ? std::format("c.r[{}]={};", n, e) : std::string(); };
    auto A = [&] { return std::format("{}+0x{:x}u", G32(s), uint32_t(i.simm())); };
    auto SI = [&] { return std::format("0x{:x}ull", uint64_t(int64_t(i.simm()))); };
    auto L = [&](const char* ty, bool sign) {
      std::string e = std::format("c.load<{}>({})", ty, A());
      if (!t) return e + ";";  // the access itself can still fault
      return std::format("c.r[{}].d[0]={}{}{};", t, sign ? "u64(s64(" : "u64((", e, "))");
    };
    auto bin = [&](const char* op) { return W(d, G(s) + op + G(t)); };
    auto bin32 = [&](const char* op) { return W32(d, G32(s) + op + G32(t)); };
    auto lanes = [&](const char* k, const char* ty, const char* e) {
      return WQ(d, std::format("lanes{}(c.r[{}],c.r[{}],[]({} a,{} b){{return {};}})", k, s, t, ty, ty, e));
    };
    auto shiftL = [&](const char* k, const char* ty, const char* e, uint32_t m) {
      return WQ(d, std::format("lanes{}(c.r[{}],c.r[{}],[]({} a,{}){{return {}{};}})", k, t, t, ty, ty, e, m));
    };
    auto F = [&](const char* fn, const std::string& dst) { return std::format("{}={}(c.f[{}],c.f[{}]);", dst, fn, fs, ft); };
    std::string fdn = std::format("c.f[{}]", fd);
    auto Fd = [&](const std::string& e) { return fdn + "=" + e + ";"; };
    auto mac = [&](const char* op) { return std::format("{}(c.acc,fmul(c.f[{}],c.f[{}]))", op, fs, ft); };
    auto cmp = [&](const char* op) { return std::format("fcond(c,fin(c.f[{}]){}fin(c.f[{}]));", fs, op, ft); };
    auto unal = [&](const char* fn) { return std::format("{}(c,{},{});", fn, t, A()); };
    switch (i.op) {
      case NOP: case SYNC: case PREF: case CACHE: return "";
      case SLL: return W32(d, std::format("{}<<{}", G32(t), sa));
      case SRL: return W32(d, std::format("{}>>{}", G32(t), sa));
      case SRA: return W32(d, std::format("u32(s32({})>>{})", G32(t), sa));
      case SLLV: return W32(d, std::format("{}<<({}&31)", G32(t), G32(s)));
      case SRLV: return W32(d, std::format("{}>>({}&31)", G32(t), G32(s)));
      case SRAV: return W32(d, std::format("u32(s32({})>>({}&31))", G32(t), G32(s)));
      case DSLL: return W(d, std::format("{}<<{}", G(t), sa));
      case DSRL: return W(d, std::format("{}>>{}", G(t), sa));
      case DSRA: return W(d, std::format("u64(s64({})>>{})", G(t), sa));
      case DSLL32: return W(d, std::format("{}<<{}", G(t), sa + 32));
      case DSRL32: return W(d, std::format("{}>>{}", G(t), sa + 32));
      case DSRA32: return W(d, std::format("u64(s64({})>>{})", G(t), sa + 32));
      case DSLLV: return W(d, std::format("{}<<({}&63)", G(t), G32(s)));
      case DSRLV: return W(d, std::format("{}>>({}&63)", G(t), G32(s)));
      case DSRAV: return W(d, std::format("u64(s64({})>>({}&63))", G(t), G32(s)));
      case MOVZ: return d ? std::format("if(!{}){}", G(t), W(d, G(s))) : "";
      case MOVN: return d ? std::format("if({}){}", G(t), W(d, G(s))) : "";
      case MFHI: return W(d, "c.hi[0]"); case MFLO: return W(d, "c.lo[0]");
      case MFHI1: return W(d, "c.hi[1]"); case MFLO1: return W(d, "c.lo[1]");
      case MTHI: return "c.hi[0]=" + G(s) + ";"; case MTLO: return "c.lo[0]=" + G(s) + ";";
      case MTHI1: return "c.hi[1]=" + G(s) + ";"; case MTLO1: return "c.lo[1]=" + G(s) + ";";
      case MULT: case MULT1: case MULTU: case MULTU1:
        return std::format("setHiLo(c,{},{},{}({},{}));", int(i.op == MULT1 || i.op == MULTU1), d,
                           i.op == MULT || i.op == MULT1 ? "mulS" : "mulU", G32(s), G32(t));
      case MADD: case MADD1: case MADDU: case MADDU1: {
        int p = i.op == MADD1 || i.op == MADDU1;
        return std::format("setHiLo(c,{},{},accum(c,{})+{}({},{}));", p, d, p, i.op == MADD || i.op == MADD1 ? "mulS" : "mulU", G32(s), G32(t));
      }
      case DIV: case DIV1: return std::format("divS(c,{},{},{});", int(i.op == DIV1), G32(s), G32(t));
      case DIVU: case DIVU1: return std::format("divU(c,{},{},{});", int(i.op == DIVU1), G32(s), G32(t));
      case ADD: case ADDU: return bin32("+");
      case SUB: case SUBU: return bin32("-");
      case DADD: case DADDU: return bin("+");
      case DSUB: case DSUBU: return bin("-");
      case AND: return bin("&"); case OR: return bin("|"); case XOR: return bin("^");
      case NOR: return W(d, "~(" + G(s) + "|" + G(t) + ")");
      case SLT: return W(d, std::format("s64({})<s64({})", G(s), G(t)));
      case SLTU: return W(d, G(s) + "<" + G(t));
      case MFSA: return W(d, "c.sa"); case MTSA: return "c.sa=" + G32(s) + "&15;";
      case MTSAB: return std::format("c.sa=({}^{})&15;", G32(s), i.imm());
      case MTSAH: return std::format("c.sa=(({}^{})&7)*2;", G32(s), i.imm());
      case ADDI: case ADDIU: return W32(t, A());
      case DADDI: case DADDIU: return W(t, G(s) + "+" + SI());
      case SLTI: return W(t, std::format("s64({})<s64({})", G(s), SI()));
      case SLTIU: return W(t, G(s) + "<" + SI());
      case ANDI: return W(t, std::format("{}&0x{:x}u", G(s), i.imm()));
      case ORI: return W(t, std::format("{}|0x{:x}u", G(s), i.imm()));
      case XORI: return W(t, std::format("{}^0x{:x}u", G(s), i.imm()));
      case LUI: return W32(t, std::format("0x{:x}u", i.imm() << 16));
      case LB: return L("s8", true); case LBU: return L("u8", false);
      case LH: return L("s16", true); case LHU: return L("u16", false);
      case LW: return L("s32", true); case LWU: return L("u32", false); case LD: return L("u64", false);
      case SB: return std::format("c.store<u8>({},u8({}));", A(), G32(t));
      case SH: return std::format("c.store<u16>({},u16({}));", A(), G32(t));
      case SW: return std::format("c.store<u32>({},{});", A(), G32(t));
      case SD: return std::format("c.store<u64>({},{});", A(), G(t));
      case LWL: return unal("lwl"); case LWR: return unal("lwr"); case LDL: return unal("ldl"); case LDR: return unal("ldr");
      case SWL: return unal("swl"); case SWR: return unal("swr"); case SDL: return unal("sdl"); case SDR: return unal("sdr");
      case LQ: return std::format("lq(c,c.r[{}],{},{});", t, A(), t ? "true" : "false");
      case SQ: return std::format("sq(c,c.r[{}],{});", t, A());
      case LQC2: return std::format("lq(c,c.vf[{}],{},{});", t, A(), t ? "true" : "false");
      case SQC2: return std::format("sq(c,c.vf[{}],{});", t, A());
      case LWC1: return std::format("c.f[{}]=c.load<u32>({});", t, A());
      case SWC1: return std::format("c.store<u32>({},c.f[{}]);", A(), t);
      case MFC0: return W32(t, std::format("mfc0(c,{})", d));
      case MTC0: return std::format("c.cop0[{}]={};", d, G32(t));
      case EI: return "c.cop0[12]|=0x10000u;"; case DI: return "c.cop0[12]&=~0x10000u;";
      case MFC1: return W32(t, std::format("c.f[{}]", fs));
      case MTC1: return std::format("c.f[{}]={};", fs, G32(t));
      case CFC1: return W32(t, fs == 31 ? "c.fcr31" : fs == 0 ? "0x2e30u" : "0u");
      case CTC1: return fs == 31 ? "c.fcr31=(" + G32(t) + "&0x83c078u)|0x1000001u;" : "";
      case QMFC2: return WQ(t, std::format("c.vf[{}]", fs));
      case QMTC2: return fs ? std::format("c.vf[{}]=c.r[{}];", fs, t) : "";
      case CFC2: return W32(t, std::format("c.vi[{}]", fs));
      case CTC2: return fs ? std::format("c.vi[{}]={};", fs, G32(t)) : "";
      case ADD_S: return F("fadd", fdn); case SUB_S: return F("fsub", fdn);
      case MUL_S: return F("fmul", fdn); case DIV_S: return F("fdiv", fdn); case RSQRT_S: return F("frsqrt", fdn);
      case ADDA_S: return F("fadd", "c.acc"); case SUBA_S: return F("fsub", "c.acc"); case MULA_S: return F("fmul", "c.acc");
      case SQRT_S: return Fd(std::format("fsqrt(c.f[{}])", ft));
      case ABS_S: return Fd(std::format("c.f[{}]&0x7fffffffu", fs));
      case NEG_S: return Fd(std::format("c.f[{}]^0x80000000u", fs));
      case MOV_S: return Fd(std::format("c.f[{}]", fs));
      case MADD_S: return Fd(mac("fadd")); case MSUB_S: return Fd(mac("fsub"));
      case MADDA_S: return "c.acc=" + mac("fadd") + ";"; case MSUBA_S: return "c.acc=" + mac("fsub") + ";";
      case CVT_W: return Fd(std::format("fcvtw(c.f[{}])", fs)); case CVT_S: return Fd(std::format("fcvts(c.f[{}])", fs));
      case MAX_S: return Fd(std::format("fin(c.f[{0}])>=fin(c.f[{1}])?c.f[{0}]:c.f[{1}]", fs, ft));
      case MIN_S: return Fd(std::format("fin(c.f[{0}])<=fin(c.f[{1}])?c.f[{0}]:c.f[{1}]", fs, ft));
      case C_F: return "fcond(c,false);"; case C_EQ: return cmp("=="); case C_LT: return cmp("<"); case C_LE: return cmp("<=");
      case PLZCW: return W(d, "plzcw(" + G(s) + ")");
      case PADDW: return lanes("W", "u32", "a+b"); case PSUBW: return lanes("W", "u32", "a-b");
      case PADDH: return lanes("H", "u16", "a+b"); case PSUBH: return lanes("H", "u16", "a-b");
      case PADDB: return lanes("B", "u8", "a+b"); case PSUBB: return lanes("B", "u8", "a-b");
      case PCGTW: return lanes("W", "u32", "s32(a)>s32(b)?~0u:0u"); case PCEQW: return lanes("W", "u32", "a==b?~0u:0u");
      case PMAXW: return lanes("W", "u32", "s32(a)>s32(b)?a:b"); case PMINW: return lanes("W", "u32", "s32(a)<s32(b)?a:b");
      case PAND: return lanes("W", "u32", "a&b"); case POR: return lanes("W", "u32", "a|b");
      case PXOR: return lanes("W", "u32", "a^b"); case PNOR: return lanes("W", "u32", "~(a|b)");
      case PSLLW: return shiftL("W", "u32", "a<<", sa); case PSRLW: return shiftL("W", "u32", "a>>", sa);
      case PSRAW: return shiftL("W", "u32", "s32(a)>>", sa);
      case PSLLH: return shiftL("H", "u16", "a<<", sa & 15); case PSRLH: return shiftL("H", "u16", "a>>", sa & 15);
      case PSRAH: return shiftL("H", "u16", "s16(a)>>", sa & 15);
      case PCPYLD: return WQ(d, std::format("Q{{{{c.r[{}].d[0],c.r[{}].d[0]}}}}", t, s));
      case PCPYUD: return WQ(d, std::format("Q{{{{c.r[{}].d[1],c.r[{}].d[1]}}}}", s, t));
      case PCPYH: return WQ(d, std::format("Q{{{{c.r[{0}].h[0]*0x0001000100010001ull,c.r[{0}].h[4]*0x0001000100010001ull}}}}", t));
      case QFSRV: return WQ(d, std::format("qfsrv(c.r[{}],c.r[{}],c.sa)", s, t));
      case PEXTLW: case PEXTUW: case PPACW: {
        if (!d) return "";
        static const int lane[3][4] = {{0, 0, 1, 1}, {2, 2, 3, 3}, {0, 2, 0, 2}};
        auto& x = lane[i.op == PEXTLW ? 0 : i.op == PEXTUW ? 1 : 2];
        bool pack = i.op == PPACW;
        uint32_t src[4] = {t, pack ? t : s, pack ? s : t, s};
        std::string o = "{Q o;";
        for (int k = 0; k < 4; k++) o += std::format("o.w[{}]=c.r[{}].w[{}];", k, src[k], x[k]);
        return o + std::format("c.r[{}]=o;}}", d);
      }
      case PEXTLH: case PPACH: case PEXTLB: {
        if (!d) return "";
        const char* e = i.op == PEXTLB ? "b" : "h";
        bool pack = i.op == PPACH;
        std::string o = "{Q o;";
        for (int k = 0; k < (i.op == PEXTLB ? 16 : 8); k++) {
          uint32_t src = pack ? (k < 4 ? t : s) : (k & 1 ? s : t);
          o += std::format("o.{}[{}]=c.r[{}].{}[{}];", e, k, src, e, pack ? (k & 3) * 2 : k / 2);
        }
        return o + std::format("c.r[{}]=o;}}", d);
      }
      case VU0_MACRO: return ee::vu0Known(i.raw) ? std::optional(std::format("vu0(c,0x{:x}u);", i.raw)) : std::nullopt;
      case COP0_OTHER: return ee::tlbKnown(i.raw) ? std::optional(std::format("tlbOp(c,0x{:x}u);", i.raw)) : std::nullopt;
      case PADDUW: return lanes("W", "u32", "a+b<a?~0u:a+b"); case PADDUB: return lanes("B", "u8", "a+b>255?255:a+b");
      case PADDSW: return lanes("W", "u32", "satw(s64(s32(a))+s32(b))"); case PCGTH: return lanes("H", "u16", "s16(a)>s16(b)?0xffff:0");
      case PMAXH: return lanes("H", "u16", "s16(a)>s16(b)?a:b"); case PMINH: return lanes("H", "u16", "s16(a)<s16(b)?a:b");
      case PROT3W: return WQ(d, std::format("prot3w(c.r[{}])", t));
      case PPACB: return WQ(d, std::format("ppacb(c.r[{}],c.r[{}])", s, t));
      case PEXTUB: return WQ(d, std::format("pextub(c.r[{}],c.r[{}])", s, t));
      default: return {};
    }
  }

  static std::string condition(Insn i) {
    auto G = [](uint32_t n) { return std::format("c.r[{}].d[0]", n); };
    std::string s = "s64(" + G(i.rs()) + ")";
    switch (i.op) {
      case Op::BEQ: case Op::BEQL: return G(i.rs()) + "==" + G(i.rt());
      case Op::BNE: case Op::BNEL: return G(i.rs()) + "!=" + G(i.rt());
      case Op::BLEZ: case Op::BLEZL: return s + "<=0";
      case Op::BGTZ: case Op::BGTZL: return s + ">0";
      case Op::BLTZ: case Op::BLTZL: case Op::BLTZAL: case Op::BLTZALL: return s + "<0";
      case Op::BGEZ: case Op::BGEZL: case Op::BGEZAL: case Op::BGEZALL: return s + ">=0";
      case Op::BC1F: case Op::BC1FL: return "!(c.fcr31&0x800000u)";
      default: return "(c.fcr31&0x800000u)!=0";
    }
  }

  std::string function(const Function& fn) {
    std::string o = std::format("void {}(Ctx& c){{\nD: switch(c.pc){{", name(fn.entry));
    for (uint32_t pc : fn.code) if (a_.leaders.count(pc)) o += std::format("case 0x{0:x}u:goto L_{0:x};", pc);
    o += "default:return;}\n";
    auto go = [&](uint32_t t) {
      if (fn.code.count(t)) return std::format("goto L_{:x};", t);
      if (chosen_.count(t)) return std::format("{{c.pc=0x{:x}u;[[clang::musttail]] return {}(c);}}", t, name(t));
      return std::format("{{c.pc=0x{:x}u;return;}}", t);
    };
    auto after = [&](uint32_t ret) { return std::format("if(c.stop!=Stop::None||c.pc!=0x{:x}u)return;", ret) + go(ret); };
    auto call = [&](uint32_t t, uint32_t ret) {
      return chosen_.count(t) ? std::format("{{c.pc=0x{:x}u;{}(c);{}}}", t, name(t), after(ret))
                              : std::format("{{c.pc=0x{:x}u;return;}}", t);
    };
    auto plain = [&](uint32_t pc, Insn i) -> std::string {
      if (auto s = stmt(i); s && !i.hasDelay()) { translated++; return *s; }
      unsupported[opName(i.op)]++;
      return std::format("{{c.halt(Stop::Unsupported,0x{:x}u,{});return;}}", pc, int(i.op));
    };
    for (uint32_t pc : fn.code) {
      Insn i = a_.code.at(pc);
      if (a_.leaders.count(pc)) o += std::format("L_{0:x}: if(!c.block(0x{0:x}u))return;\n", pc);
      if (!i.hasDelay()) {
        if (i.op == Op::SYSCALL) {
          translated++;
          o += std::format("eeSyscall(c,0x{:x}u);if(c.stop!=Stop::None||c.pc!=0x{:x}u)return;", pc, pc + 4) + go(pc + 4) + "\n";
          continue;
        }
        if (i.op == Op::ERET) { translated++; o += "eret(c);return;\n"; continue; }
        if (i.op == Op::BREAK) { translated++; o += std::format("c.halt(Stop::Break,0x{:x}u);return;\n", pc); continue; }
        o += plain(pc, i) + "\n";
        if (stmt(i) && !fn.code.count(pc + 4)) o += go(pc + 4) + "\n";
        continue;
      }
      translated++;
      auto slot = a_.code.find(pc + 4);
      std::string ds = slot == a_.code.end() ? std::format("{{c.halt(Stop::Unsupported,0x{:x}u);return;}}", pc + 4) : plain(pc + 4, slot->second);
      uint32_t ret = pc + 8;
      std::string retv = std::format("0x{:x}ull;", uint64_t(int64_t(int32_t(ret)))), link = "c.r[31].d[0]=" + retv;
      switch (i.op) {
        case Op::J: o += ds + go(i.jump(pc)); break;
        case Op::JAL: o += link + ds + call(i.jump(pc), ret); break;
        case Op::JR:
          o += std::format("{{u32 t=c.r[{}].w[0];{}c.pc=t;{}}}", i.rs(), ds, a_.tables.count(pc) ? "goto D;" : "return;");
          break;
        case Op::JALR:
          o += std::format("{{u32 t=c.r[{}].w[0];", i.rs());
          if (i.rd()) o += std::format("c.r[{}].d[0]=", i.rd()) + retv;
          o += ds + "c.pc=t;Fn f=ee_lookup(t);if(!f)return;f(c);" + after(ret) + "}";
          break;
        default: {
          std::string taken = i.isLinkBranch() ? call(i.branch(pc), ret) : go(i.branch(pc));
          o += "{bool b=" + condition(i) + ";" + (i.isLinkBranch() ? link : "");
          if (i.isLikely()) o += "if(b){" + ds + taken + "}" + go(ret) + "}";
          else o += ds + "if(b)" + taken + go(ret) + "}";
        }
      }
      o += "\n";
    }
    return o + "}\n";
  }

  void write(const std::string& dir, size_t perFile) {
    auto open = [&](const std::string& n) {
      std::ofstream f(dir + "/" + n, std::ios::trunc);
      if (!f) fail("cannot write into " + dir);
      f << "#include \"ee_runtime.hpp\"\n#include \"decls.hpp\"\nusing namespace ee;\n";
      return f;
    };
    std::ofstream h(dir + "/decls.hpp", std::ios::trunc);
    h << "#pragma once\n";
    for (uint32_t f : chosen_) h << "void " << name(f) << "(ee::Ctx&);\n";
    size_t n = 0; std::ofstream part;
    std::map<uint32_t, uint32_t> owner;
    for (uint32_t f : chosen_) {
      if (n % perFile == 0) part = open(std::format("part{:04}.cpp", n / perFile));
      auto& fn = a_.functions.at(f);
      part << function(fn);
      if (!part) fail("write failed in " + dir);
      owner[f] = f;
      for (uint32_t pc : fn.code) if (a_.leaders.count(pc)) owner.try_emplace(pc, f);
      n++;
    }
    auto t = open("table.cpp");
    t << "const EeEntry ee_table[]={\n";
    for (auto [pc, f] : owner) t << std::format("{{0x{:x}u,{}}},\n", pc, name(f));
    t << std::format("}};\nconst uint32_t ee_table_size={}u,ee_entry_pc=0x{:x}u;\nconst uint32_t ee_functions[]={{", owner.size(), a_.elf.entry);
    for (uint32_t f : chosen_) t << std::format("0x{:x}u,", f);
    t << std::format("}};\nconst uint32_t ee_function_count={}u;\n", chosen_.size());
    t << "Fn ee_lookup(uint32_t pc){uint32_t a=0,b=ee_table_size;while(a<b){uint32_t m=(a+b)/2;"
         "if(ee_table[m].pc<pc)a=m+1;else b=m;}return a<ee_table_size&&ee_table[a].pc==pc?ee_table[a].fn:nullptr;}\n";
    if (!t || !h) fail("write failed in " + dir);
  }
};
