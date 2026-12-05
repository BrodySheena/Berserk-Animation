"""
void_animation.py

Plays clip.mp4 redrawn entirely in tiny colored text characters (the same
"letter" style as gods_hand), in a 1280 x 720 window on the main monitor.

Every frame of the clip becomes 160 x 72 characters. Each character is picked
by how bright its spot is and drawn in one solid color taken from the clip.

Animation:
  start        the letters glitch in as scrambled noise and lock into the first
               frame from the top down, each flashing white as it settles
  playback     the clip plays in letters with a soft glow; on every scene cut the
               letters glitch, slices of the picture jump sideways and settle
  end          the picture breaks apart into drifting dust, fades to black,
               and the whole thing starts again

Run:   python void_animation.py
Quit:  close the window or press Esc
"""

import os
import queue
import subprocess
import sys
import threading


def _ensure(module, pip_name):
    """Install a missing package the first time the script runs."""
    try:
        __import__(module)
        return
    except ImportError:
        pass
    print("Installing %s (one time only)..." % pip_name)
    cmd = [sys.executable, "-m", "pip", "install", pip_name]
    try:
        subprocess.check_call(cmd + ["--user"])
    except subprocess.CalledProcessError:
        subprocess.check_call(cmd)  # e.g. inside a virtual environment
    import importlib
    import site
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()


_ensure("pygame", "pygame-ce")
_ensure("numpy", "numpy")
_ensure("imageio_ffmpeg", "imageio-ffmpeg")   # brings its own ffmpeg to read the clip

import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_PATH = os.path.join(HERE, "clip.mp4")

W, H = 1280, 720                 # window, same as the other animations
VID_W, VID_H = 960, 720          # the clip is 4:3, centered with black sides
VID_X = (W - VID_W) // 2
CLIP_FPS = 30.0
FPS = 60
CELL_W, CELL_H = 6, 10           # size of one character in screen pixels (160 x 72 letters)
GLYPHS = " .,:;-~=+*xoO#%@"             # emptiest to fullest, like the Christmas animation
MONO_FONTS = ["consolas", "cascadiamono", "lucidaconsole", "couriernew", "menlo", "dejavusansmono"]

INTRO = 2.2                      # letters lock into the first frame
CUT_GLITCH = 0.35                # length of the glitch on a scene cut
CUT_THRESHOLD = 28.0             # how different two frames must be to count as a cut
DUST = 1.4                       # picture breaks into dust at the end
BLACK = 0.6                      # pause on black before it starts again


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def load_mono_font(size):
    for name in MONO_FONTS:
        path = pygame.font.match_font(name, bold=True)
        if path:
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.Font(None, int(size * 1.3))


# ---------------------------------------------------------------------------
# Reading and preparing the clip in the background so playback never stutters
# ---------------------------------------------------------------------------
COLS, ROWS = VID_W // CELL_W, VID_H // CELL_H


def prepare_frame(img):
    """Average one clip frame (rows, cols, 3 as decoded) into one color per character cell."""
    cells = img.reshape(ROWS, CELL_H, COLS, CELL_W, 3).mean(axis=(1, 3), dtype=np.float32)
    base = np.ascontiguousarray(cells.transpose(1, 0, 2))                  # (cols, rows, 3)
    lum = base @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # strong reds/oranges count as bright too, so they get dense letters (like the Christmas one)
    lum = np.maximum(lum, np.maximum(base[..., 0], base[..., 1]) * 0.85)
    return base, lum


class ClipReader:
    """Decodes clip.mp4 on a background thread into a small queue of frames."""

    def __init__(self, path):
        self.path = path
        self.frames = queue.Queue(maxsize=12)
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        self.close()
        self.frames = queue.Queue(maxsize=12)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(self.frames, self.stop), daemon=True)
        self.thread.start()

    def _run(self, frames, stop):
        gen = imageio_ffmpeg.read_frames(self.path, output_params=["-s", "%dx%d" % (VID_W, VID_H)])
        try:
            next(gen)                                   # first item is the clip's metadata
            for raw in gen:
                if stop.is_set():
                    break
                img = prepare_frame(np.frombuffer(raw, np.uint8).reshape(VID_H, VID_W, 3))
                while not stop.is_set():
                    try:
                        frames.put(img, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        finally:
            gen.close()
            frames.put(None)                             # end of clip

    def next(self):
        """The next frame, None at the end of the clip, or False if it isn't ready yet."""
        try:
            return self.frames.get_nowait()
        except queue.Empty:
            return False

    def first(self):
        return self.frames.get()

    def close(self):
        if self.thread is not None:
            self.stop.set()
            try:
                while True:
                    self.frames.get_nowait()
            except queue.Empty:
                pass
            self.thread.join(timeout=1.0)
            self.thread = None


# ---------------------------------------------------------------------------
# Letters
# ---------------------------------------------------------------------------
class GlyphAtlas:
    """Crisp character sprites at cell size, sorted from emptiest to fullest."""

    def __init__(self):
        font = load_mono_font(CELL_H + 2)
        sprites, coverage = [], []
        for ch in GLYPHS:
            cell = pygame.Surface((CELL_W, CELL_H))
            cell.fill((0, 0, 0))
            img = font.render(ch, True, (255, 255, 255))
            cell.blit(img, ((CELL_W - img.get_width()) // 2, (CELL_H - img.get_height()) // 2))
            sprites.append(pygame.surfarray.array_red(cell).astype(np.float32))   # (cw, ch)
            coverage.append(sprites[-1].mean())
        order = np.argsort(coverage, kind="stable")
        self.sprites = np.array([sprites[i] for i in order], dtype=np.float32) / 255.0
        self.count = len(order)
        n = self.count - 1
        v = np.arange(256)
        # brightness -> character, with a curve so dark areas stay sparse and black stays empty
        self.lut = np.where(v > 14, np.minimum(n, ((v / 255.0) ** 0.6 * n * 1.25).astype(int)), 0)

    def pick(self, lum):
        return self.lut[np.clip(lum, 0, 255).astype(np.int32)]


class LetterVideo:
    """Turns clip frames into letters and adds the glitch, flash, glow and dust effects."""

    def __init__(self):
        self.cols, self.rows = VID_W // CELL_W, VID_H // CELL_H
        self.size = (self.cols * CELL_W, self.rows * CELL_H)
        self.atlas = GlyphAtlas()
        self.rng = np.random.default_rng()
        self.out = np.empty((self.cols, CELL_W, self.rows, CELL_H, 3), dtype=np.float32)
        self.surface = pygame.Surface(self.size)
        self.glow_small = pygame.Surface((self.cols, self.rows))
        self.glow = pygame.Surface(self.size)
        self.glow_on = False
        self.frame_no = 0
        y = np.arange(self.rows, dtype=np.float32)[None, :] / self.rows
        self.y = y
        self.order = self.rng.random((self.cols, self.rows)).astype(np.float32)
        self.prev_base = None
        self.dirty = True
        self.set_frame(prepare_frame(np.zeros((VID_H, VID_W, 3), np.uint8)))

    def set_frame(self, frame):
        """Use a prepared clip frame. Returns True if it is a scene cut."""
        self.base, self.lum = frame
        cut = False
        if self.prev_base is not None:
            cut = float(np.abs(self.base - self.prev_base).mean()) > CUT_THRESHOLD
        self.prev_base = self.base
        self.dirty = True
        return cut

    def render(self, target, intro_t, glitch_t, dust_t, fade):
        """intro_t: seconds since the intro began (None when done); glitch_t: seconds
        since the last scene cut (None if none); dust_t: seconds into the ending."""
        self.frame_no += 1
        busy = intro_t is not None or dust_t is not None or (glitch_t is not None and glitch_t < CUT_GLITCH)
        if not (busy or self.dirty or self.frame_no % 2 == 0):
            # nothing changed: reuse the last drawing (letters still shimmer 30 times a second)
            target.blit(self.surface, (VID_X, 0))
            target.blit(self.glow, (VID_X, 0), special_flags=pygame.BLEND_RGB_ADD)
            return
        self.dirty = False
        atlas = self.atlas
        rgb = self.base
        idx = atlas.pick(self.lum)
        # a few letters shimmer to a neighbouring character every frame
        sh = (self.rng.random(idx.shape) < 0.003) & (idx > 0)
        idx = np.where(sh, np.clip(idx + self.rng.integers(-2, 3, idx.shape), 1, atlas.count - 1), idx)

        # each letter is one solid color: the clip's color there, brightened so it reads on black
        peak = np.maximum(rgb.max(axis=-1, keepdims=True), 1.0)
        tint = np.clip(rgb * np.minimum(2.6, 0.55 * 255.0 / peak + 1.0) + 10, 0, 255)
        lit = atlas.sprites[idx].transpose(0, 2, 1, 3)                      # (cols, cw, rows, ch)
        np.multiply(lit[..., None], tint[:, None, :, None, :], out=self.out)

        hidden = flash = None
        if intro_t is not None:
            # letters lock in from the top down, with jitter
            reveal = 0.2 + self.y * 1.3 + self.order * 0.6
            hidden = intro_t < reveal
            flash = np.clip(1 - (intro_t - reveal) / 0.25, 0, 1) * (intro_t >= reveal)
        if glitch_t is not None and glitch_t < CUT_GLITCH:
            g = 1 - glitch_t / CUT_GLITCH
            gh = self.order < 0.18 * g
            hidden = gh if hidden is None else (hidden | gh)
            gf = np.clip(1 - glitch_t / 0.12, 0, 1) * (self.order < 0.35)
            flash = gf if flash is None else np.maximum(flash, gf)
            # slices of the picture jump sideways
            band = (np.arange(self.rows) // 6) % 7 == int(glitch_t * 40) % 7
            shift = int(self.rng.integers(-6, 7) * g)
            if shift:
                self.out[:, :, band] = np.roll(self.out[:, :, band], shift, axis=0)
        if hidden is not None:
            # scrambled noise letters, then a white flash as each one settles
            rnd = self.rng.integers(atlas.count // 3, atlas.count, idx.shape)
            noise_on = self.rng.random(idx.shape) < 0.35 + 0.45 * (self.lum > 20)
            scr = np.where(noise_on, rnd, 0)
            scr_lit = atlas.sprites[scr].transpose(0, 2, 1, 3)[..., None]
            noise_col = np.clip(rgb * 1.5 + 45, 0, 255)[:, None, :, None, :]
            h5 = hidden[:, None, :, None, None]
            self.out[:] = np.where(h5, noise_col * scr_lit, self.out)
        if flash is not None:
            f5 = flash[:, None, :, None, None] * 0.85
            self.out += (255 * lit[..., None] - self.out) * f5

        if dust_t is not None:
            # the picture breaks into dust: cells go one by one, brightest first,
            # leaving pale specks that drift upward and fade
            p = dust_t / DUST
            gone = self.order * 0.75 + (1 - self.lum / 255.0) * 0.25 < p
            fresh = gone & (self.order * 0.75 + (1 - self.lum / 255.0) * 0.25 > p - 0.12)
            self.out[gone[:, None, :, None, None].repeat(CELL_W, 1).repeat(CELL_H, 3)
                     .reshape(self.cols, CELL_W, self.rows, CELL_H)] = 0
            ys = np.where(fresh)
            if len(ys[0]):
                lift = int(p * 18)
                yy = np.clip(ys[1] - lift - (self.order[ys] * 6).astype(int), 0, self.rows - 1)
                speck = atlas.sprites[2][None, :, :, None]
                col = np.clip(rgb[ys] * 1.4 + 60, 0, 255)[:, None, None, :] * (1 - p)
                self.out[ys[0], :, yy, :, :] = np.maximum(self.out[ys[0], :, yy, :, :], speck * col)

        if fade < 1.0:
            self.out *= fade
        np.minimum(self.out, 255, out=self.out)
        pygame.surfarray.blit_array(self.surface,
                                    self.out.reshape(self.size[0], self.size[1], 3).astype(np.uint8))
        target.blit(self.surface, (VID_X, 0))

        # soft glow around the bright letters, like gods_hand
        if self.frame_no % 4 == 0:
            shown = self.out.mean(axis=(1, 3))
            pygame.surfarray.blit_array(self.glow_small, np.clip(shown * 0.9, 0, 255).astype(np.uint8))
            pygame.transform.smoothscale(self.glow_small, self.size, self.glow)
        target.blit(self.glow, (VID_X, 0), special_flags=pygame.BLEND_RGB_ADD)


def main():
    if not os.path.exists(CLIP_PATH):
        print("Could not find clip.mp4 next to this script:\n  " + CLIP_PATH)
        sys.exit(1)
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")    # center the window...
    pygame.init()
    screen = pygame.display.set_mode((W, H), display=0)  # ...on the main (primary) monitor
    pygame.display.set_caption("Void")
    video = LetterVideo()
    reader = ClipReader(CLIP_PATH)
    clock = pygame.time.Clock()

    def restart():
        reader.start()
        first = reader.first()
        if first is not None:
            video.prev_base = None
            video.set_frame(first)
        return {"t": 0.0, "clip_t": 0.0, "frame": 0, "cut": None, "end": None}

    state = restart()
    clock.tick()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        dt = min(clock.tick(FPS) / 1000.0, 1 / 20)
        s = state
        s["t"] += dt
        if s["end"] is None and s["t"] > INTRO:
            # advance the clip at its own frame rate
            s["clip_t"] += dt
            while s["frame"] < int(s["clip_t"] * CLIP_FPS):
                img = reader.next()
                if img is False:          # decoder a little behind: keep showing this frame
                    break
                s["frame"] += 1
                if img is None:           # clip finished: break into dust
                    s["end"] = s["t"]
                    break
                if video.set_frame(img):
                    s["cut"] = s["t"]
        intro_t = s["t"] if s["t"] < INTRO + 0.3 else None
        glitch_t = s["t"] - s["cut"] if s["cut"] is not None else None
        dust_t, fade = None, 1.0
        if s["end"] is not None:
            e = s["t"] - s["end"]
            dust_t = min(e, DUST)
            fade = clamp(1 - (e - DUST * 0.6) / (DUST * 0.4))
            if e > DUST + BLACK:
                state = restart()
                continue
        screen.fill((0, 0, 0))
        video.render(screen, intro_t, glitch_t, dust_t, fade)
        pygame.display.flip()
    reader.close()
    pygame.quit()


if __name__ == "__main__":
    main()
