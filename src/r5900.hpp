// R5900 instruction decoder.
#pragma once
#include <cstdint>

#define EE_OPS(X) \
  X(INVALID) X(NOP) X(SLL) X(SRL) X(SRA) X(SLLV) X(SRLV) X(SRAV) X(JR) X(JALR) X(MOVZ) X(MOVN) X(SYSCALL) X(BREAK) X(SYNC) \
  X(MFHI) X(MTHI) X(MFLO) X(MTLO) X(DSLLV) X(DSRLV) X(DSRAV) X(MULT) X(MULTU) X(DIV) X(DIVU) X(ADD) X(ADDU) X(SUB) X(SUBU) \
  X(AND) X(OR) X(XOR) X(NOR) X(MFSA) X(MTSA) X(SLT) X(SLTU) X(DADD) X(DADDU) X(DSUB) X(DSUBU) X(TRAP) \
  X(DSLL) X(DSRL) X(DSRA) X(DSLL32) X(DSRL32) X(DSRA32) \
  X(BLTZ) X(BGEZ) X(BLTZL) X(BGEZL) X(BLTZAL) X(BGEZAL) X(BLTZALL) X(BGEZALL) X(MTSAB) X(MTSAH) \
  X(J) X(JAL) X(BEQ) X(BNE) X(BLEZ) X(BGTZ) X(ADDI) X(ADDIU) X(SLTI) X(SLTIU) X(ANDI) X(ORI) X(XORI) X(LUI) \
  X(BEQL) X(BNEL) X(BLEZL) X(BGTZL) X(DADDI) X(DADDIU) X(LDL) X(LDR) X(LQ) X(SQ) \
  X(LB) X(LH) X(LWL) X(LW) X(LBU) X(LHU) X(LWR) X(LWU) X(SB) X(SH) X(SWL) X(SW) X(SDL) X(SDR) X(SWR) X(CACHE) \
  X(LWC1) X(PREF) X(LQC2) X(LD) X(SWC1) X(SQC2) X(SD) \
  X(MFC0) X(MTC0) X(EI) X(DI) X(ERET) X(COP0_OTHER) \
  X(MFC1) X(CFC1) X(MTC1) X(CTC1) X(BC1F) X(BC1T) X(BC1FL) X(BC1TL) \
  X(ADD_S) X(SUB_S) X(MUL_S) X(DIV_S) X(SQRT_S) X(ABS_S) X(MOV_S) X(NEG_S) X(RSQRT_S) X(ADDA_S) X(SUBA_S) X(MULA_S) \
  X(MADD_S) X(MSUB_S) X(MADDA_S) X(MSUBA_S) X(CVT_W) X(MAX_S) X(MIN_S) X(C_F) X(C_EQ) X(C_LT) X(C_LE) X(CVT_S) \
  X(QMFC2) X(CFC2) X(QMTC2) X(CTC2) X(BC2) X(VU0_MACRO) \
  X(MADD) X(MADDU) X(PLZCW) X(MFHI1) X(MTHI1) X(MFLO1) X(MTLO1) X(MULT1) X(MULTU1) X(DIV1) X(DIVU1) X(MADD1) X(MADDU1) \
  X(PADDW) X(PSUBW) X(PADDH) X(PSUBH) X(PADDB) X(PSUBB) X(PEXTLW) X(PPACW) X(PEXTUW) X(PEXTLH) X(PPACH) X(PEXTLB) \
  X(PCPYLD) X(PCPYUD) X(PCPYH) X(PAND) X(PXOR) X(POR) X(PNOR) X(QFSRV) X(PCGTW) X(PCEQW) X(PMAXW) X(PMINW) \
  X(PADDUW) X(PADDUB) X(PEXTUB) X(PMINH) X(PADDSW) X(PPACB) X(PCGTH) X(PMAXH) X(PROT3W) \
  X(PSLLW) X(PSRLW) X(PSRAW) X(PSLLH) X(PSRLH) X(PSRAH) X(MMI_OTHER)

enum class Op : uint16_t {
#define X(n) n,
  EE_OPS(X)
#undef X
  COUNT
};
inline const char* opName(Op o) {
  static const char* n[] = {
#define X(n) #n,
      EE_OPS(X)
#undef X
  };
  return o < Op::COUNT ? n[int(o)] : "?";
}

struct Insn {
  Op op; uint32_t raw;
  uint32_t rs() const { return raw >> 21 & 31; }
  uint32_t rt() const { return raw >> 16 & 31; }
  uint32_t rd() const { return raw >> 11 & 31; }
  uint32_t sa() const { return raw >> 6 & 31; }
  uint32_t imm() const { return raw & 0xFFFF; }
  int32_t simm() const { return int16_t(raw); }
  uint32_t branch(uint32_t pc) const { return pc + 4 + uint32_t(simm()) * 4; }
  uint32_t jump(uint32_t pc) const { return ((pc + 4) & 0xF0000000) | (raw & 0x3FFFFFF) << 2; }

  bool isLikely() const {
    switch (op) {
      case Op::BEQL: case Op::BNEL: case Op::BLEZL: case Op::BGTZL: case Op::BLTZL: case Op::BGEZL:
      case Op::BLTZALL: case Op::BGEZALL: case Op::BC1FL: case Op::BC1TL: return true;
      default: return false;
    }
  }
  bool isBranch() const {
    switch (op) {
      case Op::BEQ: case Op::BNE: case Op::BLEZ: case Op::BGTZ: case Op::BLTZ: case Op::BGEZ: case Op::BLTZAL:
      case Op::BGEZAL: case Op::BC1F: case Op::BC1T: return true;
      default: return isLikely();
    }
  }
  bool isLinkBranch() const { return op == Op::BLTZAL || op == Op::BGEZAL || op == Op::BLTZALL || op == Op::BGEZALL; }
  bool isJump() const { return op == Op::J || op == Op::JAL || op == Op::JR || op == Op::JALR; }
  bool hasDelay() const { return isBranch() || isJump(); }
};

inline Op decodeOp(uint32_t w) {
  using enum Op;
  if (!w) return NOP;
  uint32_t fn = w & 63, rs = w >> 21 & 31, rt = w >> 16 & 31, sa = w >> 6 & 31;
  switch (w >> 26) {
    case 0: {
      static const Op t[64] = {
          SLL, INVALID, SRL, SRA, SLLV, INVALID, SRLV, SRAV, JR, JALR, MOVZ, MOVN, SYSCALL, BREAK, INVALID, SYNC,
          MFHI, MTHI, MFLO, MTLO, DSLLV, INVALID, DSRLV, DSRAV, MULT, MULTU, DIV, DIVU, INVALID, INVALID, INVALID, INVALID,
          ADD, ADDU, SUB, SUBU, AND, OR, XOR, NOR, MFSA, MTSA, SLT, SLTU, DADD, DADDU, DSUB, DSUBU,
          TRAP, TRAP, TRAP, TRAP, TRAP, INVALID, TRAP, INVALID, DSLL, INVALID, DSRL, DSRA, DSLL32, INVALID, DSRL32, DSRA32};
      return t[fn];
    }
    case 1:
      switch (rt) {
        case 0: return BLTZ; case 1: return BGEZ; case 2: return BLTZL; case 3: return BGEZL;
        case 8: case 9: case 10: case 11: case 12: case 14: return TRAP;
        case 16: return BLTZAL; case 17: return BGEZAL; case 18: return BLTZALL; case 19: return BGEZALL;
        case 24: return MTSAB; case 25: return MTSAH; default: return INVALID;
      }
    case 16:
      if (rs == 0) return MFC0;
      if (rs == 4) return MTC0;
      if (rs == 16) return fn == 56 ? EI : fn == 57 ? DI : fn == 24 ? ERET : COP0_OTHER;
      return rs == 8 ? COP0_OTHER : INVALID;
    case 17:
      switch (rs) {
        case 0: return MFC1; case 2: return CFC1; case 4: return MTC1; case 6: return CTC1;
        case 8: { static const Op b[] = {BC1F, BC1T, BC1FL, BC1TL}; return rt < 4 ? b[rt] : INVALID; }
        case 20: return fn == 32 ? CVT_S : INVALID;
        case 16:
          switch (fn) {
            case 0: return ADD_S; case 1: return SUB_S; case 2: return MUL_S; case 3: return DIV_S; case 4: return SQRT_S;
            case 5: return ABS_S; case 6: return MOV_S; case 7: return NEG_S; case 22: return RSQRT_S;
            case 24: return ADDA_S; case 25: return SUBA_S; case 26: return MULA_S; case 28: return MADD_S;
            case 29: return MSUB_S; case 30: return MADDA_S; case 31: return MSUBA_S; case 36: return CVT_W;
            case 40: return MAX_S; case 41: return MIN_S; case 48: return C_F; case 50: return C_EQ;
            case 52: return C_LT; case 54: return C_LE; default: return INVALID;
          }
        default: return INVALID;
      }
    case 18:
      switch (rs) {
        case 1: return QMFC2; case 2: return CFC2; case 5: return QMTC2; case 6: return CTC2; case 8: return BC2;
        default: return rs >= 16 ? VU0_MACRO : INVALID;
      }
    case 28:
      switch (fn) {
        case 0: return MADD; case 1: return MADDU; case 4: return PLZCW; case 16: return MFHI1; case 17: return MTHI1;
        case 18: return MFLO1; case 19: return MTLO1; case 24: return MULT1; case 25: return MULTU1; case 26: return DIV1;
        case 27: return DIVU1; case 32: return MADD1; case 33: return MADDU1; case 48: case 49: return MMI_OTHER;
        case 52: return PSLLH; case 54: return PSRLH; case 55: return PSRAH; case 60: return PSLLW; case 62: return PSRLW;
        case 63: return PSRAW;
        case 8: switch (sa) {
          case 0: return PADDW; case 1: return PSUBW; case 2: return PCGTW; case 3: return PMAXW; case 4: return PADDH;
          case 5: return PSUBH; case 8: return PADDB; case 9: return PSUBB; case 18: return PEXTLW; case 19: return PPACW;
          case 22: return PEXTLH; case 23: return PPACH; case 26: return PEXTLB;
          case 6: return PCGTH; case 7: return PMAXH; case 16: return PADDSW; case 27: return PPACB;
          case 10: case 17: case 20: case 21: case 24: case 25: case 30: case 31: return MMI_OTHER;
          default: return INVALID; }
        case 40: switch (sa) {
          case 2: return PCEQW; case 3: return PMINW; case 18: return PEXTUW; case 27: return QFSRV;
          case 7: return PMINH; case 16: return PADDUW; case 24: return PADDUB; case 26: return PEXTUB;
          case 1: case 4: case 5: case 6: case 10: case 17: case 20: case 21: case 22: case 25:
            return MMI_OTHER;
          default: return INVALID; }
        case 9: switch (sa) {
          case 14: return PCPYLD; case 18: return PAND; case 19: return PXOR;
          case 0: case 2: case 3: case 4: case 8: case 9: case 10: case 12: case 13: case 16: case 17: case 20: case 21:
          case 26: case 27: case 28: case 29: case 30: return MMI_OTHER;
          case 31: return PROT3W;
          default: return INVALID; }
        case 41: switch (sa) {
          case 14: return PCPYUD; case 18: return POR; case 19: return PNOR; case 27: return PCPYH;
          case 0: case 3: case 8: case 9: case 10: case 12: case 13: case 26: case 30: return MMI_OTHER;
          default: return INVALID; }
        default: return INVALID;
      }
    default: {
      static const Op t[64] = {
          INVALID, INVALID, J, JAL, BEQ, BNE, BLEZ, BGTZ, ADDI, ADDIU, SLTI, SLTIU, ANDI, ORI, XORI, LUI,
          INVALID, INVALID, INVALID, INVALID, BEQL, BNEL, BLEZL, BGTZL, DADDI, DADDIU, LDL, LDR, INVALID, INVALID, LQ, SQ,
          LB, LH, LWL, LW, LBU, LHU, LWR, LWU, SB, SH, SWL, SW, SDL, SDR, SWR, CACHE,
          INVALID, LWC1, INVALID, PREF, INVALID, INVALID, LQC2, LD, INVALID, SWC1, INVALID, INVALID, INVALID, INVALID, SQC2, SD};
      return t[w >> 26];
    }
  }
}
inline Insn decode(uint32_t w) { return {decodeOp(w), w}; }
