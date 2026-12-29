# DMC3 Mac

## What is this?

An attempt to recompile and optimize Devil May Cry 3's PS2 version to run natively on a mac, with a native Metal renderer and upscaled resolution.
Bring your own DMC3 game files in order to play it.

**Only the European PAL release works for now** (SLES-53038, version 1.01). See [Using a different version](#using-a-different-version) for what other releases need.

This repo has the recompiler, the runtime that stands in for the PS2 hardware, and the renderer. It has no game files and no translated game code. Those are made on your Mac from your own disc.

## Build

You need an Apple Silicon Mac with macOS 14 or later, the Xcode Command Line Tools (`xcode-select --install`), and an ISO of your own disc.

1. Zip your ISO and put it at `data/original.zip`. The build only reads zips.

   ```sh
   git clone https://github.com/JustAnotherHeroRiding/dmc3-mac.git
   cd dmc3-mac
   mkdir -p data
   zip data/original.zip /path/to/your.iso
   ```

2. Translate the game to C++, compile it and check it against an interpreter. This is the slow step, and you only need it once.

   ```sh
   make game
   ```

3. Build the app and open it.

   ```sh
   make app
   open DMC3.app
   ```

If you change the app or the renderer, only `make app` is needed. The app reads the game from `data/game` next to it, so if you move it, move the whole project folder.

Saves are in `data/game/cards/main`.

## Controls

Use a controller connected to your Mac, or the keyboard:

| Keyboard | PS2 |
| --- | --- |
| W A S D | Left stick |
| T F G H | Right stick |
| Arrows | D-pad |
| K or Space / L / J / I | Cross / Circle / Square / Triangle |
| Q / E | L1 / R1 |
| 1 / 3 | L2 / R2 |
| Z / X | L3 / R3 |
| Return / Tab | Start / Select |

⌘1 to ⌘4 switch between the original PS2 resolution and the upscaled modes. ⌃⌘F toggles full screen.

## How it works

1. `make game` pulls the main executable out of the ISO, finds the functions in it and translates them from PS2 machine code to C++ (`src/main.cpp`, `src/program.hpp`, `src/emit.hpp`). The result goes to `data/game/gen`.
2. That code is compiled together with replacements for the PS2 kernel, sound, video, controllers and memory card (`runtime/`, `src/kernel.hpp` and the files around it).
3. The game's graphics commands are drawn with Metal (`src/gs_renderer.hpp`, `src/gs_hires.hpp`).

### VU1 blocks

The PS2 has a second vector processor, VU1, which transforms and lights the 3D geometry. The game uploads small programs to it while running, so they aren't translated with the rest of the code. The app can interpret them, but compiling the ones that run most is faster.

`tools/vu_blocks.py` takes care of that during `make game`. It has a list of where the 142 busiest pieces are in the game's executable, found by profiling mission 1 and boss fights. It copies them from your own disc into `data/game/vu_blocks.inc`, and `make app` compiles that file. The list is the same for everyone with this release, but the programs themselves are part of the game, so they aren't in the repo.

## Using a different version

Other releases (US, Japanese, Special Edition) are untested. Their code is at different addresses, so expect to work through these:

1. **Start without the PAL addresses.** Delete `data/game` if you built another version before, since its ISO is reused. It also has your saves, so back up `data/game/cards` first. Then run:

   ```sh
   make game GAME_RELOC=
   ```

2. **Fill in `GAME_RELOC` in the `Makefile`.** It lists code that the translator can't find by itself. There are two kinds of entry, all in hexadecimal:
   - `source:destination:length` is code the game copies somewhere else at startup and runs there.
   - `@address` is a function that is only reached through a pointer.

   When one is missing, the game stops with `undiscovered jump target at 0x...`. If the address is inside the game's own code, add it as `@address`. If it is a kernel address like `0x80076000`, find where the game copies that code from and add a `source:destination:length` entry. Run `make game` again after each change.

3. **Change the timing for NTSC (60 Hz) releases.** PAL's 50 Hz is built in:
   - `src/kernel.hpp`: `kFrame` (the `50` becomes `59.94`) and the last value of `kTimerDiv` (cycles per line, about `18743` for NTSC).
   - `src/pace.hpp`: the `20000` microseconds per field in `Schedule` (about `16683`).
   - `src/play.cpp`: the `20` milliseconds per field, only used by `make play`.

4. **VU1 blocks are optional.** `tools/vu_blocks.py` skips other releases and the app interprets those programs instead, which is slower but should behave the same. To get the speed back, profile which blocks run most in your version, then replace the `BLOCKS` list and the `BOOT` checksum.

## License

Do whatever you want with the code in this repo. The game itself belongs to Capcom.
