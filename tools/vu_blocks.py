"""Writes vu_blocks.inc, the busiest VU1 programs of the game, from your own boot.elf.

    python3 tools/vu_blocks.py data/game/boot.elf data/game/vu_blocks.inc

The PS2 has a second vector processor, VU1, that transforms and lights the 3D geometry with small programs the game uploads to it.
The app can interpret those, but compiling the ones that run most is faster. src/vu_blocks.cpp does that with the file written here.

The programs belong to the game, so this holds only where they are, not what they are. The list was picked by profiling mission 1 and
boss fights, and is the same for everyone with this release. Other releases need their own list; without one everything is interpreted.
"""
import hashlib
import struct
import sys

BOOT = "831dcc241074aecdc2254eac5d65e50cffe87494e6a87fc891f69c4bb9e8e667"  # SHA-256 of SLES_530.38, version 1.01

# VU1 address : offset in boot.elf : instruction pairs. The first two are hexadecimal.
BLOCKS = """
0:412108:40 140:412248:39 278:412380:48 3e8:4124f0:2 3f8:412500:4 418:412520:3 430:412538:2
440:412548:9 478:412580:2 488:412500:4 4a8:4125b0:3 4c0:4125c8:2 4d0:4125d8:9 508:412610:2
518:412500:4 538:412640:3 550:412658:2 560:412668:9 598:4126a0:2 5a8:412500:4 5c8:4126d0:3
5e0:4126e8:2 5f0:4126f8:9 628:412730:2 638:412500:4 658:412760:2 668:412770:5 690:412238:2
6a0:4127a8:9 6e8:4127f0:17 770:412878:4 790:4127e0:2 7a0:4128a8:2 7b0:4128b8:6 7e0:4128e8:4
800:412910:2 810:412920:9 858:412968:6 888:412998:10 8c8:4129d8:2 8d8:4129e8:6 908:412a18:29
9f0:412b00:10 a40:412b50:27 a60:412b70:23 b18:412c28:8 b58:412b48:1 b60:412c70:5 b88:412c98:24
d00:412d60:20 da0:412e00:60 e50:412eb0:38 f80:412fe0:5 fa8:413008:3 fc0:413020:3 fd8:413038:3
ff0:413050:3 1008:413068:3 1020:413080:2 1030:413090:15 10a8:413108:2 10b8:413118:12 1118:413178:2
1128:413188:1 1130:412df0:2 1140:4131a0:2 1150:4131b0:7 1188:412df0:2 1198:4131f8:2 1240:412d60:20
12e0:4132b0:54 1390:413360:32 1490:413460:13 14a0:413470:11 14f8:413178:2 1508:413188:1 1510:412df0:2
1520:4134f0:2 1530:4131b0:7 1568:412df0:2 1578:413548:2 1600:413560:25 16c8:413628:28 17a8:413708:49
1820:413780:34 18d0:413830:12 1930:413890:28 1990:4138f0:16 1a10:413970:9 1a20:413980:7 1a58:4139b8:2
1a68:413188:1 1a70:412df0:2 1a80:4139e0:2 1a90:4139f0:5 1c08:413b08:29 1cf0:413bf0:52 1e18:413d18:15
1e90:413d90:29 1ef0:413df0:17 1f78:413e78:9 1f88:413e88:7 20c0:413f48:15 2138:413fc0:64 2338:4141c0:6
2368:4141f0:22 2370:4141f8:21 2418:4142a0:3 2420:4142a8:2 2430:4142b8:21 24d8:414360:3 24e0:414368:2
24f0:414378:21 2598:414420:3 25a0:414428:2 25b0:414438:21 2658:4144e0:7 2660:4144e8:6 2690:412df0:2
26a0:414528:2 27c0:414600:29 28a8:4146e8:52 29d0:414810:15 2a48:414888:29 2aa8:4148e8:17 2b30:413e78:9
2b40:413e88:7 2cb0:4150b8:30 2e98:4152a0:28 2f78:415380:30 2fd8:4153e0:18 3068:415470:12 3078:415480:10
3540:416810:66 3598:416868:55 3750:416a20:8 38e8:416508:65 3b80:415ff8:16 3c10:416088:93 3c78:4160f0:64
3e78:4162f0:16 3ef8:416370:11
"""


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: vu_blocks.py <boot.elf> <vu_blocks.inc>")
    with open(sys.argv[1], "rb") as f:
        elf = f.read()
    if hashlib.sha256(elf).hexdigest() != BOOT:
        print("VU1 blocks: not the European release SLES-53038 1.01, so none were written")
        return
    lines = ["// Private and generated: made from local programs, never to be published."]
    for n, entry in enumerate(BLOCKS.split()):
        at, offset, pairs = entry.split(":")
        words = struct.unpack_from("<%dI" % (2 * int(pairs)), elf, int(offset, 16))
        lines.append("VU1_BLOCK(%d,0x%X,%s)" % (n, int(at, 16), ",".join("0x%X" % w for w in words)))
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(lines) + "\n")
    print("VU1 blocks: wrote %d" % (len(lines) - 1))


main()
