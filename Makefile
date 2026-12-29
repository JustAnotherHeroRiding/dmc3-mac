# make check                      full pipeline on a self-authored synthetic disc
# make game                       same pipeline on data/original.zip, translating every discovered function
# make game LIMIT=400             translate only the first 400 functions reached from the entry point
# make run DIR=data/game          relink and rerun without translating again
# make app                        DMC3.app, the game in a window, from the translated game
CXX := xcrun clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -arch arm64 -mmacosx-version-min=14.0
GENFLAGS := -std=c++20 -O3 -w -frounding-math -fwrapv -arch arm64 -mmacosx-version-min=14.0 -Iruntime
ARCHIVE ?= data/original.zip
LIMIT ?= 0
FUZZ ?= 400
BUDGET ?= 8000000
# Kernel extensions the game copies out of its own data at start-up (source:destination:length), and indirect targets
# static discovery missed (@address). Both were reported by a run.
GAME_RELOC := 517d20:80076000:740 518460:82000:28 516ee8:80075000:330 @5a8400
TOOL := build/dmc3tool
HEADERS := $(wildcard src/*.hpp runtime/*.hpp)

.PHONY: all check game module run clean
all: $(TOOL)

$(TOOL): src/main.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp -lz -o $@

# Translate, compile and validate one executable: DIR holds boot.elf.
module: $(TOOL)
	@rm -rf "$(DIR)/gen" && mkdir -p "$(DIR)/gen"
	$(TOOL) translate "$(DIR)/boot.elf" "$(DIR)/gen" $(LIMIT) $(RELOC)
	@ls "$(DIR)"/gen/*.cpp | xargs -P 8 -I{} $(CXX) $(GENFLAGS) -I"$(DIR)/gen" -c {} -o {}.o
	@$(MAKE) --no-print-directory run DIR="$(DIR)"

# Relink the runtime against already translated code and run it. Kernel or device changes only need this step.
run:
	@$(CXX) $(GENFLAGS) -Isrc -O2 src/validate.cpp "$(DIR)"/gen/*.o -lz -o "$(DIR)/validate"
	"$(DIR)/validate" "$(DIR)/boot.elf" $(BUDGET) $(FUZZ) $(or $(EXPECT),-) "$(DIR)/gs.bin" "$(DIR)/disc.iso"

.PHONY: runner devices play
runner:
	@mkdir -p "$(DIR)/play"
	@$(CXX) $(GENFLAGS) -Isrc -O2 -fobjc-arc src/play.cpp src/gamepad.mm "$(DIR)"/gen/*.o -lz -framework Foundation -framework GameController -o "$(DIR)/play/run"

# Self-authored checks of the device models. Needs a translated module to link against, but runs none of it.
devices: runner
	"$(DIR)/play/run" check "$(DIR)/play/scratch"

# Checks of the sound path, the pacing and the smoke run's verdict with made-up input. Links and runs no game code.
.PHONY: soundcheck
soundcheck:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -frounding-math -fwrapv -Iruntime -Isrc src/soundcheck.cpp -lz -framework AudioToolbox -o build/soundcheck
	build/soundcheck

# Native run without the reference: FIELDS is the last display field, INPUT a timed controller script, SHOTS the fields to draw.
# CARD=<folder> plugs in a memory card, PAD=1 adds a controller connected to the Mac, BRANCH compares inputs (src/branch.hpp).
FIELDS ?= 1000
play: runner
	"$(DIR)/play/run" "$(DIR)/boot.elf" "$(DIR)/disc.iso" $(FIELDS) "$(DIR)/play" "$(INPUT)" "$(SHOTS)"

# The game in a window: DMC3.app in the project folder, made from an already translated game. `make app`, then open it in Finder.
# `make smoke` starts it for a limited number of fields, plays through a software controller on a card of its own, reports and quits.
.PHONY: app smoke
GAME := data/game
SMOKE_FIELDS ?= 3500
SMOKE_INPUT ?= 260:cross,400:cross,600:left,640:cross,900-1700/60:start,1900:cross,1980:cross,2060:cross,2200:left,2240:cross,2500:cross,2800*100:lx=0,2950*100:ly=0,3080:square,3300*60:lx=255,3400:cross
APPFLAGS := $(GENFLAGS) -Isrc -O2 -fobjc-arc
app:
	@mkdir -p build/app DMC3.app/Contents/MacOS
	$(CXX) $(APPFLAGS) -I"$(GAME)" -c src/vu_blocks.cpp -o build/app/vu_blocks.o
	$(CXX) $(APPFLAGS) -c src/game.cpp -o build/app/game.o
	$(CXX) $(APPFLAGS) -c src/gamepad.mm -o build/app/gamepad.o
	$(CXX) $(APPFLAGS) -c src/app.mm -o build/app/app.o
	@$(CXX) -arch arm64 -mmacosx-version-min=14.0 build/app/*.o "$(GAME)"/gen/*.o -lz -framework Cocoa -framework QuartzCore -framework Metal -framework GameController -framework AudioToolbox -o DMC3.app/Contents/MacOS/DMC3
	@sed 's|@DATA@|$(CURDIR)/$(GAME)|' src/Info.plist > DMC3.app/Contents/Info.plist
	codesign --force --sign - DMC3.app

smoke:
	cd / && "$(CURDIR)/DMC3.app/Contents/MacOS/DMC3" --smoke $(SMOKE_FIELDS) --card "$(CURDIR)/build/smoke-card" --input "$(SMOKE_INPUT)" $(SMOKE_FLAGS)

check: $(TOOL)
	@mkdir -p data/synthetic
	$(TOOL) synthetic data/synthetic/disc.zip
	$(TOOL) archive data/synthetic/disc.zip
	$(TOOL) extract data/synthetic/disc.zip data/synthetic/disc.iso
	$(TOOL) disc data/synthetic/disc.iso
	$(TOOL) boot data/synthetic/disc.iso data/synthetic/boot.elf
	@$(MAKE) --no-print-directory module DIR=data/synthetic EXPECT=600df00d

game: $(TOOL)
	@mkdir -p data/game
	$(TOOL) archive "$(ARCHIVE)"
	@test -f data/game/disc.iso || $(TOOL) extract "$(ARCHIVE)" data/game/disc.iso
	$(TOOL) disc data/game/disc.iso
	$(TOOL) boot data/game/disc.iso data/game/boot.elf
	python3 tools/vu_blocks.py data/game/boot.elf data/game/vu_blocks.inc
	@$(MAKE) --no-print-directory module DIR=data/game RELOC="$(GAME_RELOC)"

# Offscreen Metal renderer: `metal` checks it with self-authored packets, `frame` redraws the fields the last run recorded.
.PHONY: metal frame
build/gs_metal: src/gs_metal.mm $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -fobjc-arc -Iruntime src/gs_metal.mm -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

metal: build/gs_metal
	build/gs_metal

frame: build/gs_metal
	build/gs_metal "$(DIR)/gs.bin" "$(DIR)/frame.png"

# What a recorded stream draws to and reads from, without any pixels.
.PHONY: state
state: build/gs_metal
	@build/gs_metal "$(STREAM)" state $(or $(N),2)

# Draws a recorded stream in both resolutions, with the same input: checks, likeness, timing and a pair of pictures OUT-*.png.
.PHONY: compare
compare: build/gs_metal
	@build/gs_metal "$(STREAM)" compare "$(OUT)" $(SIZE)

build/look: src/look.mm
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -fobjc-arc src/look.mm -framework Vision -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

# Draw the fields captured by `play` and name the generic menu words on them. SHOTS as given to `play`.
comma := ,
.PHONY: shots
shots: build/gs_metal build/look
	@$(foreach f,$(subst $(comma), ,$(SHOTS)),echo "== $(f)"; build/gs_metal "$(DIR)/play/$(f).bin" "$(DIR)/play/$(f).png" fast | grep -E "device|image:|by field|NOT DRAWN";) true
	@build/look $(foreach f,$(subst $(comma), ,$(SHOTS)),"$(DIR)/play/$(f).png")

# Draw one captured field into a named milestone with the full provenance checks. Never replaces an existing one.
.PHONY: keep
keep: build/gs_metal
	@mkdir -p "$(DIR)/milestones"
	@test ! -e "$(DIR)/milestones/$(NAME).png" || { echo "$(NAME) already exists"; exit 1; }
	build/gs_metal "$(DIR)/play/$(SHOT).bin" "$(DIR)/milestones/$(NAME).png"

# The full picture of a captured field, both halves joined as the window shows it. Never replaces an existing one.
.PHONY: full
full: build/gs_metal
	@mkdir -p "$(DIR)/evidence"
	@test ! -e "$(DIR)/evidence/$(NAME).png" || { echo "$(NAME) already exists"; exit 1; }
	build/gs_metal "$(DIR)/play/$(SHOT).bin" "$(DIR)/play/$(SHOT).png" "$(DIR)/evidence/$(NAME).png"

clean:
	rm -rf build
