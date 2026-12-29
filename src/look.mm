// Tells which screen a rendered frame shows without revealing it: text is recognised on this machine and only words from the generic
// list below are reported, with position and colour. Other text is counted, never printed.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static const std::set<std::string> kWords = {
    "start", "press", "button", "new", "game", "load", "save", "continue", "option", "options", "memory", "card", "slot", "ps2", "yes", "no", "ok", "easy", "normal", "hard", "mode",
    "difficulty", "select", "controller", "connect", "port", "language", "english", "french", "german", "spanish", "italian", "exit", "quit", "resume", "mission", "style", "loading",
    "now", "data", "create", "created", "insert", "inserted", "free", "space", "failed", "file", "empty", "without", "saving", "confirm", "cancel", "back", "next", "skip", "warning",
    "copyright", "rights", "reserved", "gallery", "sound", "screen", "display", "vibration", "items", "status", "equip", "tutorial", "attack", "jump", "customize", "shop", "restart",
    "retry", "enter", "device", "formatted", "found", "autosave", "movie", "credits", "tutorials", "training", "view", "50hz", "60hz", "hz", "progressive", "score", "orbs", "time", "want", "check", "checking", "level",
    "begin", "proceed", "skill", "skills", "weapon", "weapons", "gun", "guns", "arms", "equipment", "action", "actions", "change", "point", "points", "price", "total", "return", "title", "menu", "main", "stage", "briefing", "select", "decide", "power", "up", "upgrade", "purchase", "buy", "item",
    "corrupt", "corrupted", "damaged", "invalid", "error", "is", "not", "cannot", "in", "on", "the", "for", "this", "loaded", "complete", "completed", "successful", "different", "delete", "deleted", "of", "to", "be", "please", "remove", "do"};

int main(int argc, char** argv) {
  @autoreleasepool {
    for (int a = 1; a < argc; a++) {
      NSURL* url = [NSURL fileURLWithPath:@(argv[a])];
      CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
      CGImageRef im = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
      if (!im) { std::printf("%s: cannot read\n", argv[a]); if (src) CFRelease(src); continue; }
      const size_t w = CGImageGetWidth(im), h = CGImageGetHeight(im), W = w * 3, H = h * 4;  // enlarged and brought near 4:3 for recognition
      std::vector<uint8_t> px(W * H * 4);
      CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
      CGContextRef g = CGBitmapContextCreate(px.data(), W, H, 8, W * 4, cs, uint32_t(kCGImageAlphaNoneSkipLast));
      CGContextSetInterpolationQuality(g, kCGInterpolationHigh);
      CGContextDrawImage(g, CGRectMake(0, 0, double(W), double(H)), im);
      CGImageRef big = CGBitmapContextCreateImage(g);
      VNRecognizeTextRequest* rq = [VNRecognizeTextRequest new];
      rq.recognitionLevel = VNRequestTextRecognitionLevelAccurate; rq.recognitionLanguages = @[ @"en-US" ]; rq.usesLanguageCorrection = NO; rq.minimumTextHeight = 0.02f;
      NSError* err = nil;
      [[[VNImageRequestHandler alloc] initWithCGImage:big options:@{}] performRequests:@[ rq ] error:&err];
      std::printf("%s: %lu text lines%s\n", argv[a], (unsigned long)rq.results.count, err ? " (recognition failed)" : "");
      for (VNRecognizedTextObservation* o in rq.results) {
        NSString* s = [o topCandidates:1].firstObject.string.lowercaseString;
        const CGRect b = o.boundingBox;
        std::string known; size_t words = 0;
        for (NSString* t in [s componentsSeparatedByCharactersInSet:NSCharacterSet.alphanumericCharacterSet.invertedSet]) {
          if (!t.length) continue;
          words++; if (kWords.count(t.UTF8String)) { known += ' '; known += t.UTF8String; }
        }
        // Average colour of the brightest quarter of the box, which is the lettering on dark backgrounds.
        std::vector<std::pair<int, size_t>> lum;
        for (size_t y = size_t((1 - b.origin.y - b.size.height) * double(H)); y < size_t((1 - b.origin.y) * double(H)) && y < H; y++)
          for (size_t x = size_t(b.origin.x * double(W)); x < size_t((b.origin.x + b.size.width) * double(W)) && x < W; x++) {
            size_t at = (y * W + x) * 4; lum.push_back({px[at] * 2 + px[at + 1] * 5 + px[at + 2], at});
          }
        std::sort(lum.rbegin(), lum.rend()); double c[3]{}; const size_t n = std::max<size_t>(1, lum.size() / 4);
        for (size_t i = 0; i < n && i < lum.size(); i++) for (int k = 0; k < 3; k++) c[k] += px[lum[i].second + size_t(k)];
        std::printf("  at x=%.2f y=%.2f width=%.2f words=%zu colour=%.0f,%.0f,%.0f known:%s\n", b.origin.x + b.size.width / 2, 1 - b.origin.y - b.size.height / 2, b.size.width, words,
                    c[0] / double(n), c[1] / double(n), c[2] / double(n), known.c_str());
      }
      CGImageRelease(big); CGContextRelease(g); CGColorSpaceRelease(cs); CGImageRelease(im); CFRelease(src);
    }
  }
}
