/**
 * nv2a_gl.c - the pushbuffer executor's OpenGL 3.3 back end, for the hosts
 * where nv2a_d3d11.c has no Direct3D: Linux now, macOS later. nv2a_d3d11.c
 * forwards its entry points here there, so the executor is unchanged.
 *
 * Stage 1, what this file holds so far:
 *   - a context of its own, made on the executor's thread (the window's is
 *     on the main thread; the two share nothing);
 *   - colour surfaces as textures and depth/stencil surfaces as
 *     renderbuffers, keyed by guest address like nv2a_d3d11.c's;
 *   - clears;
 *   - the flip, which reads the frame back and hands it to the window
 *     (xbox_FramebufferWindowPresentArgb).
 * Draws are counted and dropped: they come next, with nv2a_glsl_* for the
 * shaders. Off unless RECOMP_GPU=gl.
 *
 * Rows: the GLSL shaders flip y, so row 0 of every target is the top, as in
 * guest memory. Scissor rectangles take the guest's y unchanged and
 * glReadPixels returns the top row first.
 *
 * Under WSLg, GALLIUM_DRIVER=d3d12 puts GL on the GPU; Mesa's default there
 * is llvmpipe, on the CPU.
 */
#if !defined(_WIN32)

#include "nv2a_d3d11.h"
#include "nv2a_hlsl.h"
#include "overlay_source.h"       /* g_xbox_overlay_source */
#include "../d3d/d3d8_swizzle.h"
#include "../input/touch_input.h"   /* the on-screen controls */

#include <SDL.h>
#if defined(__ANDROID__)
#include <SDL_syswm.h>              /* the window's EGL surface */
#endif
#include <epoxy/gl.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

extern void xbox_FramebufferWindowPresentArgb(const void *px, uint32_t w,
                                              uint32_t h, uint32_t row_pitch);
extern ptrdiff_t xbox_GetMemoryOffset(void);
extern uint32_t g_xbox_contig_size, g_xbox_ram_top;   /* kernel.h: 64 or 128 MB */
/* nv2a_pb_exec.c: a texture level as A8R8G8B8, and the size of a texel --
 * the software sampler's decoder, so the paths agree on every format. */
extern int nv2a_pb_decode_level(uint32_t color, const uint8_t *src, uint32_t w,
                                uint32_t h, uint32_t pitch, uint32_t *out);
extern uint32_t nv2a_pb_texel_bytes(uint32_t color);

#define GL_SURFACES 16

typedef struct {
    uint32_t va, w, h;
    GLuint   obj;            /* texture (colour) or renderbuffer (depth) */
    uint32_t used;           /* LRU tick */
    uint32_t drawn;          /* last frame drawn or cleared into */
    int      bars_due;       /* shown since it was last drawn into (clear_wide_bars) */
} GlSurface;

static int        s_state;   /* 0 not tried, 1 up, -1 off or failed */
static pthread_t  s_thread;
static SDL_Window *s_win;
static SDL_GLContext s_ctx;
static GLuint     s_fbo;
static GlSurface  s_color[GL_SURFACES], s_depth[GL_SURFACES];
/* What s_fbo has attached (bind_targets). Invalid after anything that may
 * have changed it: a surface made or deleted (GL reuses names), the flip. */
static int        s_att_valid, s_att_complete;
static GLuint     s_att_color, s_att_depth;
static uint32_t   s_vp_w, s_vp_h;
static uint32_t   s_tick;
static uint64_t   s_draws, s_clears, s_flips, s_other_thread;
static uint32_t   s_frame;   /* flips so far */
/* Where the time goes, for the [GL] report: nanoseconds in draws (all of
 * it), in texture checks and uploads (part of the draws), in flips. */
static uint64_t   s_ns_draw, s_ns_tex, s_ns_flip, s_rep_flips;
static uint64_t   s_rep_draw, s_rep_tex, s_rep_flip;
/* RECOMP_GL_PROFILE=1: the draw split into sections (prepare and program,
 * targets, vertices, indices, uniforms, textures, state, the draw call). */
static uint64_t   s_ns_part[8], s_rep_part[8];
static uint64_t   s_ns_ring_wait, s_rep_ring_wait;   /* in fence waits (part of the draws) */
static uint64_t   s_vb_bytes, s_rep_vb_bytes;         /* vertex data streamed */
static int        s_profile = -1;

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* A surface's size, as nv2a_d3d11.c works it out (there inside its _WIN32
 * block): swizzled surfaces carry their size in the format, linear ones
 * have the pitch and the clip rectangle. Shared code once the renderer is
 * split (PLAN Phase 12). */
static void surface_dims(const Nv2aHwDraw *d, uint32_t pitch, uint32_t bpp,
                         uint32_t *w, uint32_t *h)
{
    uint32_t right = d->clip_x + d->clip_w, bottom = d->clip_y + d->clip_h;

    if (((d->format >> 8) & 0xFu) == 2u) {
        *w = 1u << ((d->format >> 16) & 0xFFu);
        *h = 1u << ((d->format >> 24) & 0xFFu);
    } else {
        *w = bpp && pitch ? pitch / bpp : right;
        *h = bottom;
    }
    if (*w < right) *w = right;
    if (*h < bottom) *h = bottom;
    if (*w > 4096) *w = 4096;
    if (*h > 4096) *h = 4096;
}

static uint32_t color_bpp(uint32_t format)
{
    switch (format & 0xFu) {
    case 1: case 2: case 3: case 0xA: return 2;
    case 9: return 1;
    default: return 4;
    }
}

/* RECOMP_GPU_SCALE=<n>, as in nv2a_d3d11.c: every colour and depth surface
 * is n times the guest's size in each direction, with viewports, scissors,
 * clears, the frame read back for the window and the video overlay scaled
 * to match. GlSurface keeps the guest's size -- texture coordinates of
 * surfaces sampled as textures (render to texture, shadow maps) work in
 * it -- and only the GL textures are larger. Nothing here writes rendered
 * pixels back into guest memory, so the title cannot tell. 1 (default) to 8.
 * The frame goes to the window through the CPU, so each step up costs
 * read-back bandwidth: 2 is 14.7 MB a frame at 1280x720.
 *
 * Fractional scales work too (2026-12-05), as in nv2a_d3d11.c: 1.5 is
 * 1920x1080 for a 1280x720 title. Sizes and rectangles go through gpu_px,
 * which rounds, so surfaces, viewports and scissors agree to the pixel. */
static float gpu_scale(void)
{
    static float sc = 0.0f;
    if (sc == 0.0f) {
        const char *e = getenv("RECOMP_GPU_SCALE");
        float v = e && *e ? (float)atof(e) : 1.0f;
        if (!(v >= 1.0f)) v = 1.0f;         /* also catches NaN */
        if (v > 8.0f) v = 8.0f;
        sc = v;
    }
    return sc;
}

/* A guest size or coordinate in scaled pixels. */
static uint32_t gpu_px(uint32_t v)
{
    return (uint32_t)((double)v * gpu_scale() + 0.5);
}

static int draw_init(void);

/* OpenGL ES 3.2 instead of desktop GL 3.3 core (RECOMP_GL_ES=1; the
 * default on Android). The same back end, with these differences:
 * - shaders get a GLSL ES 3.20 header with precision statements;
 * - 32-bit colour goes up and comes back as RGBA bytes (ES has no BGRA
 *   8_8_8_8_REV): uploads are swizzled red/blue by the texture, and the
 *   frame read back for presenting is swapped on the CPU;
 * - occlusion queries can only say "any sample passed", so a visibility
 *   test reports 0 or VIS_ES_ANY;
 * - no depth clamp (an extension on ES);
 * - glDrawBuffers and glClearDepthf in place of their desktop forms. */
static int s_no_vis;        /* the driver can't do visibility tests, see do_zpass */
static int s_es;
#define VIS_ES_ANY 0x10000u
#define GL_RGBA8_FMT  (s_es ? GL_RGBA : GL_BGRA)
#define GL_RGBA8_TYPE (s_es ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT_8_8_8_8_REV)

/* Under ES, a texture filled with BGRA data uploaded as RGBA reads its red
 * and blue swapped back by the sampler. */
static void es_bgra_swizzle(GLenum target)
{
    if (s_es) {
        glTexParameteri(target, GL_TEXTURE_SWIZZLE_R, GL_BLUE);
        glTexParameteri(target, GL_TEXTURE_SWIZZLE_B, GL_RED);
    }
}

/* One window (RECOMP_GL_ONE_WINDOW=1; the default on Android, which has
 * only one): the back end makes its context on the presenter's window
 * (fb_present_sdl.c, g_xbox_host_window) instead of a hidden window of its
 * own, and presents each flip itself -- the frame blitted to the window's
 * framebuffer and swapped -- instead of reading it back for the
 * presenter's SDL renderer. While the video overlay (movies) is on, flips
 * are read back and composed on the CPU as in the two-window mode, and the
 * result is uploaded and drawn to the window (one_window_present_px).
 * RECOMP_GL_SHOT still reads frames back, for tests. */
extern SDL_Window *g_xbox_host_window;
static int s_one_window, s_own_win;

int xbox_GlOneWindow(void)
{
    const char *g = getenv("RECOMP_GPU"), *e = getenv("RECOMP_GL_ONE_WINDOW");
    if (!g || strcmp(g, "gl") != 0)
        return 0;
#if defined(__ANDROID__)
    return !(e && *e == '0');
#else
    return e && *e && *e != '0';
#endif
}

/* The context the back end asks for, set before a window is made: on EGL
 * (Android) the window's surface is chosen for it. */
void xbox_GlWindowAttributes(void)
{
    const char *es = getenv("RECOMP_GL_ES");
#if defined(__ANDROID__)
    s_es = !(es && *es == '0');
#else
    s_es = es && *es && *es != '0';
#endif
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, s_es ? 2 : 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                        s_es ? SDL_GL_CONTEXT_PROFILE_ES : SDL_GL_CONTEXT_PROFILE_CORE);
#if defined(__APPLE__)
    /* macOS hands out a core context (3.2 up to 4.1) only when it is also
     * forward-compatible; without the flag it falls back to legacy 2.1 and
     * the 3.3 request fails. Everything here is core-only already, and the
     * one call above 4.1 (glBufferStorage) is behind s_persistent. */
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
#endif
}

#if defined(__ANDROID__)
/* ── Android's window surface ──
 *
 * The system takes the window's EGL surface away and gives a new one when
 * the app is hidden, the device sleeps, or a dream (a TV's screen saver)
 * ends, at any moment, also while the back end starts. SDL moves a context
 * to the new surface only on the thread that pumps its events, and this back
 * end draws on another. SDL_GL_MakeCurrent is no help either: with the
 * surface missing, or no window named, it leaves the thread without a
 * context and returns success. Every GL call then does nothing: a black
 * screen, or shaders that "fail to compile" with garbage for a message.
 *
 * So the context is bound here with EGL itself, and to no surface: that
 * draws into framebuffer objects, which is all but the present, and
 * compiles. The window's surface is taken for a present only, whichever the
 * window has by then. Holding on to it between presents is not enough: a
 * title that loads without a flip while the surface goes away uploads its
 * textures with a dead one current, and on a Shield TV they stay empty. */
static EGLDisplay s_egl;

/* ctx current on the calling thread without a surface, or with a pixel of
 * its own where EGL wants one. */
static int egl_bind(EGLContext ctx)
{
    static __thread EGLSurface t_pbuf = EGL_NO_SURFACE;
    static __thread int t_none = -1;

    if (t_none < 0) {
        const char *ext = eglQueryString(s_egl, EGL_EXTENSIONS);
        t_none = ext && strstr(ext, "EGL_KHR_surfaceless_context");
    }
    if (t_none && eglMakeCurrent(s_egl, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx))
        return 1;
    if (t_pbuf == EGL_NO_SURFACE) {
        static const EGLint k_size[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
        EGLint want[] = { EGL_CONFIG_ID, 0, EGL_NONE }, n = 0;
        EGLConfig cfg;
        if (eglQueryContext(s_egl, ctx, EGL_CONFIG_ID, &want[1])
            && eglChooseConfig(s_egl, want, &cfg, 1, &n) && n == 1)
            t_pbuf = eglCreatePbufferSurface(s_egl, cfg, k_size);
    }
    return t_pbuf != EGL_NO_SURFACE && eglMakeCurrent(s_egl, t_pbuf, t_pbuf, ctx);
}

/* The window's surface, bound for a present. 0: it has none (hidden, or
 * between two), and the frame is not shown. */
static int window_begin(void)
{
    static EGLSurface last = EGL_NO_SURFACE;
    static const GLenum k_back = GL_BACK;
    static int gone, said;
    EGLSurface surf = EGL_NO_SURFACE;
    SDL_SysWMinfo wm;

    SDL_VERSION(&wm.version);
    if (SDL_GetWindowWMInfo(s_win, &wm))
        surf = wm.info.android.surface;
    if (surf == EGL_NO_SURFACE || !eglMakeCurrent(s_egl, surf, surf, (EGLContext)s_ctx)) {
        if (!gone && said++ < 20)
            fprintf(stderr, "  [GL] the window has no surface: frames are not shown\n");
        gone = 1;
        return 0;
    }
    /* Framebuffer 0 draws to nothing while there is no surface, and NVIDIA's
     * driver leaves it so when one comes: said again at every present, or
     * the screen stays black. */
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDrawBuffers(1, &k_back);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_fbo);
    if (surf != last || gone) {
        eglSwapInterval(s_egl, 1);
        if (said++ < 20)
            fprintf(stderr, "  [GL] showing frames on the window's surface\n");
        last = surf;
        gone = 0;
    }
    return 1;
}

/* The frame shown (unless the surface went meanwhile), the surface let go. */
static void window_end(void)
{
    eglSwapBuffers(s_egl, eglGetCurrentSurface(EGL_DRAW));
    egl_bind((EGLContext)s_ctx);
}
#endif

/* The back end's context, current on this thread. */
static int make_current(void)
{
    if (SDL_GL_MakeCurrent(s_win, s_ctx) != 0)
        return 0;
#if defined(__ANDROID__)
    if (!egl_bind((EGLContext)s_ctx)) {
        SDL_SetError("no EGL context (0x%x)", (unsigned)eglGetError());
        return 0;
    }
#endif
    return 1;
}

static int init(void)
{

    if (!SDL_WasInit(SDL_INIT_VIDEO) && SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "  [GL] no SDL video (%s); software rasteriser\n", SDL_GetError());
        return 0;
    }
    xbox_GlWindowAttributes();
    s_one_window = xbox_GlOneWindow() && g_xbox_host_window;
    if (s_one_window) {
        s_win = g_xbox_host_window;
        s_own_win = 0;
    } else {
        /* Hidden: it only owns the context. Everything is drawn into
         * framebuffer objects and reaches the screen through the window. */
        s_win = SDL_CreateWindow("nv2a_gl", 0, 0, 16, 16, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
        s_own_win = 1;
    }
    s_ctx = s_win ? SDL_GL_CreateContext(s_win) : NULL;
#if defined(__ANDROID__)
    s_egl = eglGetDisplay(EGL_DEFAULT_DISPLAY);     /* SDL's, set up by it */
#endif
    if (!s_ctx || !make_current()) {
        fprintf(stderr, "  [GL] no OpenGL %s context (%s); software rasteriser\n",
                s_es ? "ES 3.2" : "3.3 core", SDL_GetError());
        if (s_win && s_own_win)
            SDL_DestroyWindow(s_win);
        s_win = NULL;
        s_one_window = 0;
        return 0;
    }
    if (s_one_window) {
        SDL_GL_SetSwapInterval(1);
        fprintf(stderr, "  [GL] presenting on the window itself (one-window mode)\n");
    }
    glGenFramebuffers(1, &s_fbo);
    s_thread = pthread_self();
    draw_init();
    fprintf(stderr, "  [GL] back end up: %s, OpenGL %s\n",
            (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    {
        const char *r = (const char *)glGetString(GL_RENDERER);
        s_no_vis = r && strncmp(r, "D3D12", 5) == 0 && !getenv("RECOMP_GL_VIS");
        if (s_no_vis)
            fprintf(stderr, "  [GL] Mesa's D3D12 driver: no visibility tests\n");
    }
    return 1;
}

/* The context belongs to the thread that made it. The executor makes every
 * call from one thread; anything else is counted and skipped. */
static int on_thread(void)
{
    if (s_state == 1 && pthread_equal(pthread_self(), s_thread))
        return 1;
    s_other_thread++;
    return 0;
}

/* The surface at va, (re)made at w x h. Least recently used goes first. */
static void forget_textures(void);

static GlSurface *surface(GlSurface *tab, uint32_t va, uint32_t w, uint32_t h, int color)
{
    GlSurface *e = NULL, *lru = &tab[0];
    int i;

    for (i = 0; i < GL_SURFACES; i++) {
        if (tab[i].obj && tab[i].va == va) {
            e = &tab[i];
            break;
        }
        if (tab[i].used < lru->used)
            lru = &tab[i];
    }
    if (e && e->w == w && e->h == h) {
        e->used = ++s_tick;
        return e;
    }
    if (!e) {
        for (i = 0; i < GL_SURFACES && !e; i++)
            if (!tab[i].obj)
                e = &tab[i];
        if (!e)
            e = lru;
    }
    s_att_valid = 0;
    forget_textures();
    if (e->obj) {
        glDeleteTextures(1, &e->obj);
        e->obj = 0;
    }
    if (color) {
        glGenTextures(1, &e->obj);
        glBindTexture(GL_TEXTURE_2D, e->obj);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)gpu_px(w),
                     (GLsizei)gpu_px(h), 0, GL_RGBA8_FMT, GL_RGBA8_TYPE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        /* One level: complete under any sampler, mipmapped ones too. */
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    } else {
        /* A texture, not a renderbuffer: a title samples its depth surfaces
         * as shadow maps (the shader compares, stage tz<n>). */
        glGenTextures(1, &e->obj);
        glBindTexture(GL_TEXTURE_2D, e->obj);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, (GLsizei)gpu_px(w),
                     (GLsizei)gpu_px(h), 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    }
    e->va = va;
    e->w = w;
    e->h = h;
    e->used = ++s_tick;
    return e;
}

/* What the context is set to, so that a draw sends only what differs from the
 * one before it. A title's draws mostly share their state, and on a small
 * core each GL call counts: on a Tegra X1 a draw took 50 us, nearly all of it
 * in setting again what was set already. Whatever else touches the context
 * says so with one of the forget functions. */
typedef struct {
    int32_t  clip[4];
    uint32_t color_mask;
    uint32_t blend, sfactor, dfactor, blend_eq, blend_color;
    uint32_t depth, depth_func, depth_mask;
    uint32_t stencil, sfunc, sref, sfmask, sfail, szfail, szpass, smask;
} GlFixed;
static GlFixed s_fixed;             /* set, when s_fixed_known */
static int     s_fixed_known;
static GLuint  s_cur_prog;          /* 0: not known */
static GLuint  s_cur_vao;
static uint32_t s_unit;             /* the active texture unit; ~0: not known */
static GLuint  s_unit_tex[16], s_unit_smp[16];      /* ~0: not known */
static uint32_t s_tex_gen;          /* texture objects made or dropped so far */
static int     s_plain;             /* replay(): send everything with every draw */

static void forget_textures(void)
{
    s_unit = ~0u;
    memset(s_unit_tex, 0xFF, sizeof s_unit_tex);
    s_tex_gen++;
}

static void forget_state(void)
{
    s_fixed_known = 0;
    s_cur_prog = 0;
    s_cur_vao = 0;
    memset(s_unit_smp, 0xFF, sizeof s_unit_smp);
    forget_textures();
}

/* Texture and sampler on a unit. */
static void bind_unit(uint32_t unit, GLenum target, GLuint tex, GLuint smp)
{
    if (s_unit_tex[unit] != tex) {
        if (s_unit != unit) {
            glActiveTexture(GL_TEXTURE0 + unit);
            s_unit = unit;
        }
        glBindTexture(target, tex);
        s_unit_tex[unit] = tex;
    }
    if (s_unit_smp[unit] != smp) {
        glBindSampler(unit, smp);
        s_unit_smp[unit] = smp;
    }
}

static GlSurface *surface_find(GlSurface *tab, uint32_t va)
{
    int i;
    for (i = 0; i < GL_SURFACES; i++)
        if (tab[i].obj && tab[i].va == va)
            return &tab[i];
    return NULL;
}

static void clear_wide_bars(GlSurface *e);
static GlSurface *s_draw_rt;        /* the colour surface bind_targets last bound */

/* Attach what a draw or clear writes; the size it has, in *w, *h. */
static int bind_targets(const Nv2aHwDraw *d, int want_color, int want_depth,
                        uint32_t *w, uint32_t *h)
{
    GlSurface *rt = NULL, *ds = NULL;
    static struct {
        uint32_t color, zeta, pitch, zpitch, format, right, bottom, frame, w, h;
    } last;

    want_color = want_color && d->color_va;
    want_depth = want_depth && d->zeta_va;
    /* The last draw's targets again, all of it still in place (a flip starts
     * a new frame, so the wide bars that are due are never passed over). */
    if (!s_plain && s_att_valid && s_att_complete && want_color && last.frame == s_frame + 1u
            && last.color == d->color_va && last.zeta == (want_depth ? d->zeta_va : 0u)
            && last.pitch == d->pitch && last.zpitch == d->zpitch && last.format == d->format
            && last.right == d->clip_x + d->clip_w && last.bottom == d->clip_y + d->clip_h
            && s_vp_w == last.w && s_vp_h == last.h) {
        *w = last.w;
        *h = last.h;
        return 1;
    }
    last.frame = 0;
    *w = *h = 0;
    if (want_color) {
        surface_dims(d, d->pitch, color_bpp(d->format), w, h);
        rt = surface(s_color, d->color_va, *w, *h, 1);
        if (rt && rt->bars_due)
            clear_wide_bars(rt);
    } else if (want_depth) {
        GlSurface *c = d->color_va ? surface_find(s_color, d->color_va) : NULL;
        if (c) {
            *w = c->w;
            *h = c->h;
        } else {
            surface_dims(d, d->zpitch, 4, w, h);
        }
    }
    if (want_depth && *w)
        ds = surface(s_depth, d->zeta_va, *w, *h, 0);
    if (!rt && !ds)
        return 0;
    /* Attach only when the targets change: re-attaching for every draw
     * revalidates the framebuffer each time. */
    if (!s_att_valid || s_att_color != (rt ? rt->obj : 0) || s_att_depth != (ds ? ds->obj : 0)) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               rt ? rt->obj : 0, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D,
                               ds ? ds->obj : 0, 0);
        {
            GLenum db = rt ? GL_COLOR_ATTACHMENT0 : GL_NONE;
            glDrawBuffers(1, &db);         /* ES has no glDrawBuffer */
        }
        s_att_color = rt ? rt->obj : 0;
        s_att_depth = ds ? ds->obj : 0;
        s_att_complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        s_att_valid = 1;
    }
    if (!s_att_complete)
        return 0;
    if (s_vp_w != *w || s_vp_h != *h) {
        glViewport(0, 0, (GLsizei)gpu_px(*w), (GLsizei)gpu_px(*h));
        s_vp_w = *w;
        s_vp_h = *h;
    }
    s_draw_rt = d->color_va ? (rt ? rt : surface_find(s_color, d->color_va)) : NULL;
    if (want_color && rt) {
        last.color = d->color_va;
        last.zeta = want_depth ? d->zeta_va : 0u;
        last.pitch = d->pitch;
        last.zpitch = d->zpitch;
        last.format = d->format;
        last.right = d->clip_x + d->clip_w;
        last.bottom = d->clip_y + d->clip_h;
        last.frame = s_frame + 1u;
        last.w = *w;
        last.h = *h;
    }
    return 1;
}

static void do_clear(const Nv2aHwDraw *d, uint32_t flags, uint32_t color, uint32_t zclear)
{
    GLbitfield bits = 0;
    uint32_t w, h;

    if (!on_thread())
        return;
    s_clears++;
    if (!bind_targets(d, (flags & 0xF0u) != 0, (flags & 0x03u) != 0, &w, &h))
        return;
    glEnable(GL_SCISSOR_TEST);
    glScissor((GLint)gpu_px(d->clip_x), (GLint)gpu_px(d->clip_y),
              (GLsizei)(gpu_px(d->clip_x + d->clip_w) - gpu_px(d->clip_x)),
              (GLsizei)(gpu_px(d->clip_y + d->clip_h) - gpu_px(d->clip_y)));
    /* A clear writes whatever the flags name, whatever the masks. */
    if ((flags & 0xF0u) && d->color_va) {
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClearColor((float)((color >> 16) & 0xFFu) / 255.0f, (float)((color >> 8) & 0xFFu) / 255.0f,
                     (float)(color & 0xFFu) / 255.0f, (float)(color >> 24) / 255.0f);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    if ((flags & 0x01u) && d->zeta_va) {
        glDepthMask(GL_TRUE);
        double zc = ((d->format >> 4) & 0xFu) == 1u ? (double)(zclear & 0xFFFFu) / 65535.0
                                                    : (double)(zclear >> 8) / 16777215.0;
        if (s_es)
            glClearDepthf((float)zc);       /* ES has only the float form */
        else
            glClearDepth(zc);
        bits |= GL_DEPTH_BUFFER_BIT;
    }
    if ((flags & 0x02u) && d->zeta_va) {
        glStencilMask(0xFFu);
        glClearStencil((GLint)(zclear & 0xFFu));
        bits |= GL_STENCIL_BUFFER_BIT;
    }
    if (bits)
        glClear(bits);
    if ((flags & 0xF0u) && d->color_va) {
        GlSurface *rt = surface_find(s_color, d->color_va);
        if (rt)
            rt->drawn = s_frame;
    }
    glDisable(GL_SCISSOR_TEST);
    s_fixed_known = 0;
}

/* ── Draws ───────────────────────────────────────────────────────────────
 *
 * The same steps as nv2a_d3d11.c's do_draw, in GL: shaders from
 * nv2a_glsl_*, vertex streams copied whole over the index range and read
 * as raw integers (the vertex shader decodes the formats), primitives
 * expanded to a triangle list, textures decoded with the software path's
 * decoder. NV2A's state values are GL's own enums (compare functions,
 * stencil ops, blend factors and equations), so they go to GL unchanged.
 *
 * Not yet: volume textures, CPU-written pixels under a surface. */

static const uint8_t *guest(void)
{
    return (const uint8_t *)xbox_GetMemoryOffset();
}

/* nv2a_d3d11.c's guard: low RAM, the contiguous window or its tiled alias.
 * A misread command can point a vertex array anywhere. */
static int guest_ok(uint32_t va, uint32_t bytes)
{
    uint64_t end = (uint64_t)va + bytes;
    if (end <= g_xbox_ram_top)
        return 1;
    if (va >= 0x80000000u && end <= 0x80000000ull + g_xbox_contig_size)
        return 1;
    return va >= 0xF0000000u && end <= 0xF0000000ull + g_xbox_contig_size;
}

static uint64_t hash64(const void *data, size_t n, uint64_t h)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0;

    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

/* hash64 for memory by the megabyte: four lanes, so that a step need not wait
 * for the one before it. For "has this changed" only; the values differ from
 * hash64's, which name files in the shader cache. */
static uint64_t hash_mem(const void *data, size_t n, uint64_t h)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t a = h, b = h + 1, c = h + 2, d = h + 3;
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        uint64_t v[4];
        memcpy(v, p + i, 32);
        a = (a ^ v[0]) * 0x9E3779B97F4A7C15ull; a ^= a >> 29;
        b = (b ^ v[1]) * 0x9E3779B97F4A7C15ull; b ^= b >> 29;
        c = (c ^ v[2]) * 0x9E3779B97F4A7C15ull; c ^= c >> 29;
        d = (d ^ v[3]) * 0x9E3779B97F4A7C15ull; d ^= d >> 29;
    }
    {
        uint64_t lanes[4];
        lanes[0] = a; lanes[1] = b; lanes[2] = c; lanes[3] = d;
        h = hash64(lanes, sizeof lanes, h);
    }
    return hash64(p + i, n - i, h);
}

/* 64 spans of 64 bytes: has a large texture been rewritten? */
static uint64_t hash_sparse(const uint8_t *p, size_t n)
{
    uint64_t h = 0x51ED270B27u;
    size_t k, step;

    if (n <= 4096)
        return hash_mem(p, n, h);
    step = (n - 64) / 63;
    for (k = 0; k < 64; k++)
        h = hash_mem(p + k * step, 64, h);
    return h;
}

static void unpack_argb(uint32_t argb, float out[4])
{
    out[0] = (float)((argb >> 16) & 0xFF) / 255.0f;
    out[1] = (float)((argb >>  8) & 0xFF) / 255.0f;
    out[2] = (float)( argb        & 0xFF) / 255.0f;
    out[3] = (float)( argb >> 24        ) / 255.0f;
}

/* ── Shaders: one GL program per (vertex program, combiner setup) ── */

#define PROG_SLOTS 4096
#define SHADER_SLOTS 2048

typedef struct { uint64_t key; GLuint obj; } GlShader;
typedef struct { uint64_t vs, ps; GLuint prog; } GlProgram;

static GlShader  s_vs_cache[SHADER_SLOTS], s_ps_cache[SHADER_SLOTS];
static GlProgram s_prog[PROG_SLOTS];
static GLuint    s_vao;
static const Nv2aVpState *s_vsc_owner;

/* Streaming rings for vertices, indices and uniform blocks: each draw's data
 * goes at the next free offset of one large buffer.
 *
 * With GL 4.4 (buffer storage) the buffer is mapped once, persistently and
 * coherently, and written directly. The ring is in RING_PARTS parts; leaving
 * a part fences it, and entering one waits for its fence, so nothing the GPU
 * may still read is overwritten. Elsewhere (macOS's 4.1) each write maps its
 * range unsynchronised and a full ring is orphaned.
 *
 * Measured in Amped 2's ML1 under Mesa's d3d12 driver: a whole buffer
 * re-specified per draw, or a map and unmap per draw, both cost 60-120 us a
 * draw -- 150 ms a frame at about 830 draws. */
#define RING_PARTS 4

typedef struct {
    GLuint   buf;
    GLenum   target;
    uint32_t size, pos;
    uint32_t epoch;          /* wraps so far: earlier ranges are gone */
    uint8_t *map;            /* persistent mapping, or NULL */
    GLsync   fence[RING_PARTS];
} GlRing;

static GlRing   s_vring, s_iring, s_uring;
static GLint    s_ubo_align = 256;
static uint32_t s_vsc_epoch;
/* The parameter blocks bound now, and the ring epoch they were written in
 * (~0: none yet). */
static Nv2aHlslVsParams s_last_vsd;
static Nv2aHlslPsParams s_last_psd;
static uint32_t s_vsd_epoch = ~0u, s_psd_epoch = ~0u;
static int      s_persistent;

static void ring_init(GlRing *r, GLenum target, uint32_t size)
{
    glGenBuffers(1, &r->buf);
    r->target = target;
    r->size = size;
    r->pos = 0;
    glBindBuffer(target, r->buf);
    if (s_persistent) {
        GLbitfield f = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        glBufferStorage(target, size, NULL, f);
        r->map = (uint8_t *)glMapBufferRange(target, 0, size, f);
        if (r->map)
            return;
        /* No mapping after all: plain storage can't be re-specified, so
         * start over with an ordinary buffer. */
        glDeleteBuffers(1, &r->buf);
        glGenBuffers(1, &r->buf);
        glBindBuffer(target, r->buf);
    }
    glBufferData(target, size, NULL, GL_STREAM_DRAW);
}

/* Persistent rings: the GPU is done with part k before it is written. */
static void ring_enter(GlRing *r, uint32_t k)
{
    if (r->fence[k]) {
        uint64_t t0 = now_ns();
        glClientWaitSync(r->fence[k], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
        s_ns_ring_wait += now_ns() - t0;
        glDeleteSync(r->fence[k]);
        r->fence[k] = 0;
    }
}

static void ring_leave(GlRing *r, uint32_t k)
{
    if (r->fence[k])
        glDeleteSync(r->fence[k]);
    r->fence[k] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
}

/* Move the write position to p, fencing and waiting at part boundaries. */
static void ring_move(GlRing *r, uint32_t from, uint32_t to)
{
    uint32_t part = r->size / RING_PARTS, a = from / part, b;

    if (!r->map)
        return;
    if (to < from) {                       /* wrapped */
        for (b = a; b < RING_PARTS; b++)
            ring_leave(r, b);
        a = 0;
        ring_enter(r, 0);
    }
    for (b = a + 1; b <= to / part && b < RING_PARTS; b++) {
        ring_leave(r, b - 1);
        ring_enter(r, b);
    }
}

/* Room for n more bytes from here, wrapping (or orphaning) if not. */
static void ring_reserve(GlRing *r, uint32_t n)
{
    if (r->pos + n <= r->size)
        return;
    if (r->map) {
        ring_move(r, r->pos, 0);
    } else {
        glBindBuffer(r->target, r->buf);
        glBufferData(r->target, r->size, NULL, GL_STREAM_DRAW);
    }
    r->pos = 0;
    r->epoch++;
}

/* Persistent rings: n bytes at the next offset aligned to align (*at), for
 * the caller to write. NULL on a ring without a mapping. */
static uint8_t *ring_alloc(GlRing *r, uint32_t n, uint32_t align, uint32_t *at)
{
    uint32_t p;

    if (!r->map || n + align > r->size)
        return NULL;
    ring_reserve(r, n + align);
    p = (r->pos + align - 1) / align * align;
    ring_move(r, r->pos, p + n);
    r->pos = p + n;
    *at = p;
    return r->map + p;
}

/* n bytes from src at the next offset aligned to align (*at). */
static int ring_put(GlRing *r, const void *src, uint32_t n, uint32_t align, uint32_t *at)
{
    uint32_t p;

    if (n + align > r->size)
        return 0;
    ring_reserve(r, n + align);
    p = (r->pos + align - 1) / align * align;
    if (r->map) {
        ring_move(r, r->pos, p + n);
        memcpy(r->map + p, src, n);
    } else {
        void *m;
        glBindBuffer(r->target, r->buf);
        m = glMapBufferRange(r->target, p, n, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT
                                              | GL_MAP_INVALIDATE_RANGE_BIT);
        if (!m)
            return 0;
        memcpy(m, src, n);
        glUnmapBuffer(r->target);
    }
    r->pos = p + n;
    *at = p;
    return 1;
}
static uint32_t  s_vsc_gen;
static uint64_t  s_skipped, s_compile_fail, s_tex_uploads;

static GLuint compile(GLenum type, const char *src, size_t len)
{
    static const char k_desktop[] = "#version 330 core\n";
    /* GLSL ES 3.20 for the same source: highp everywhere (the vertex
     * decoding and the combiners need full precision), and samplers given
     * a precision, which ES requires for sampler3D. */
    static const char k_es[] =
        "#version 320 es\n"
        "precision highp float;\n"
        "precision highp int;\n"
        "precision highp sampler2D;\n"
        "precision highp samplerCube;\n"
        "precision highp sampler3D;\n";
    GLuint sh = glCreateShader(type);
    GLint ok = 0, n = (GLint)len;

    if (s_es && len >= sizeof k_desktop - 1
            && memcmp(src, k_desktop, sizeof k_desktop - 1) == 0) {
        const char *parts[2] = { k_es, src + sizeof k_desktop - 1 };
        GLint lens[2] = { (GLint)(sizeof k_es - 1), (GLint)(len - (sizeof k_desktop - 1)) };
        glShaderSource(sh, 2, parts, lens);
    } else {
        glShaderSource(sh, 1, &src, &n);
    }
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(sh, sizeof log, NULL, log);
        if (s_compile_fail++ < 4)
            fprintf(stderr, "  [GL] %s shader failed to compile: %s\n",
                    type == GL_VERTEX_SHADER ? "vertex" : "pixel", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

/* A shader from the cache, made on a miss. 0: none (failed, or full). */
static GLuint shader_for(GlShader *tab, uint64_t key, GLenum type, const void *arg)
{
    static char src[256 * 1024];
    uint32_t at = (uint32_t)(key % SHADER_SLOTS), i;
    size_t len;
    int wc = 0;

    for (i = 0; i < SHADER_SLOTS; i++) {
        GlShader *e = &tab[(at + i) % SHADER_SLOTS];
        if (e->key == key && e->obj)
            return e->obj;
        if (!e->obj) {
            if (type == GL_FRAGMENT_SHADER)
                len = nv2a_glsl_ps((const Nv2aHlslPsKey *)arg, src, sizeof src);
            else if (arg)
                len = nv2a_glsl_vs((const Nv2aVpState *)arg, src, sizeof src, &wc);
            else
                len = nv2a_glsl_vs_passthrough(src, sizeof src);
            if (!len || !(e->obj = compile(type, src, len)))
                return 0;
            e->key = key;
            return e->obj;
        }
    }
    return 0;
}

static uint64_t vp_hash(const Nv2aVpState *vp)
{
    uint64_t h = 0xCBF29CE484222325ull ^ vp->program_start;
    uint32_t pc;

    for (pc = vp->program_start; pc < NV2A_VP_SLOTS; pc++) {
        h = hash64(&vp->program[pc][1], 12, h);
        if (vp->program[pc][3] & 1u)
            break;
    }
    return h;
}

/* Two shaders linked, with their uniform blocks and samplers in place. The
 * program is left current. 0: it did not link. */
static GLuint link_program(GLuint vs, GLuint ps)
{
    static const char *const k_samplers[16] = {
        "tx0", "tx1", "tx2", "tx3", "cx0", "cx1", "cx2", "cx3",
        "tv0", "tv1", "tv2", "tv3", "tz0", "tz1", "tz2", "tz3"
    };
    static const char *const k_blocks[3] = { "VSC", "VSD", "PSC" };
    GLuint prog = glCreateProgram();
    GLint ok = 0;
    int k;

    glAttachShader(prog, vs);
    glAttachShader(prog, ps);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
        if (s_compile_fail++ < 4)
            fprintf(stderr, "  [GL] program failed to link: %s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    for (k = 0; k < 3; k++) {
        GLuint b = glGetUniformBlockIndex(prog, k_blocks[k]);
        if (b != GL_INVALID_INDEX)      /* a lean shader may read no constant */
            glUniformBlockBinding(prog, b, (GLuint)k);
    }
    glUseProgram(prog);
    if (pthread_equal(pthread_self(), s_thread))     /* not the lean worker's context */
        s_cur_prog = prog;
    for (k = 0; k < 16; k++) {
        GLint loc = glGetUniformLocation(prog, k_samplers[k]);
        if (loc >= 0)
            glUniform1i(loc, k);
    }
    return prog;
}

/* The keys of the program program_for returned last, for lean_for. */
static uint64_t s_cur_vk, s_cur_pk;
static uint32_t s_prog_moves;       /* times program_for had to look one up */
static Nv2aHlslPsKey s_cur_psk;

static GLuint program_for(const Nv2aHwDraw *d)
{
    Nv2aHlslPsKey pk;
    uint64_t vk, pkh;
    GLuint vs, ps;
    uint32_t at, i;
    static struct {
        const Nv2aVpState *vp;
        const Nv2aCombiner *comb;
        uint32_t vp_gen, vp_start, comb_gen;
        GLuint prog;
    } last;
    const Nv2aVpState *vp = d->use_vp ? d->vp : NULL;

    /* The last draw's, unless one of its change counters has moved. */
    if (!s_plain && last.prog && last.vp == vp && last.comb == d->comb && last.comb_gen == d->comb->gen
            && (!vp || (last.vp_gen == vp->program_gen && last.vp_start == vp->program_start)))
        return last.prog;
    last.prog = 0;
    s_prog_moves++;
    vk = d->use_vp ? vp_hash(d->vp) : 1u;
    nv2a_hlsl_ps_key(d->comb, &pk);
    pkh = hash64(&pk, sizeof pk, 3);
    s_cur_vk = vk;
    s_cur_pk = pkh;
    s_cur_psk = pk;
    at = (uint32_t)((vk ^ (pkh * 31u)) % PROG_SLOTS);
    for (i = 0; i < PROG_SLOTS; i++) {
        GlProgram *e = &s_prog[(at + i) % PROG_SLOTS];

        if (e->prog && e->vs == vk && e->ps == pkh) {
            last.vp = vp;
            last.comb = d->comb;
            last.comb_gen = d->comb->gen;
            last.vp_gen = vp ? vp->program_gen : 0;
            last.vp_start = vp ? vp->program_start : 0;
            return last.prog = e->prog;
        }
        if (e->prog)
            continue;
        vs = shader_for(s_vs_cache, vk, GL_VERTEX_SHADER, d->use_vp ? (const void *)d->vp : NULL);
        ps = shader_for(s_ps_cache, pkh, GL_FRAGMENT_SHADER, &pk);
        if (!vs || !ps)
            return 0;
        e->prog = link_program(vs, ps);
        if (!e->prog)
            return 0;
        e->vs = vk;
        e->ps = pkh;
        return e->prog;
    }
    return 0;
}

/* ── Lean programs ──
 *
 * The program for one draw state (nv2a_hlsl.h, Nv2aHlslPsLean), as
 * nv2a_d3d11.c has them: the texture kinds and the alpha test written in, so
 * the driver drops the branches and mostly the discard. Compiled and linked
 * by a worker on a context of its own that shares objects with this one; the
 * general program draws until then, so nothing here can hold up a frame. No
 * second context, no lean programs. RECOMP_GPU_LEAN_SHADERS=0 turns them
 * off; "compare" draws half a second with and half a second without, in
 * turns, and reports what each cost the CPU and the GPU (gpu_time): the same
 * ride for both, which two runs never are. */
#define LEAN_SLOTS 4096
#define LEAN_FAILED 0xFFFFFFFFu

typedef struct {
    uint64_t key;
    GLuint   prog;              /* 0: being made; LEAN_FAILED */
} GlLean;

typedef struct LeanJob {
    struct LeanJob *next;
    GlLean *slot;
    size_t vs_len, ps_len;
    char src[1];                /* the vertex shader, then the pixel shader */
} LeanJob;

static GlLean s_lean[LEAN_SLOTS];
static LeanJob *s_lean_head, *s_lean_tail;
static pthread_mutex_t s_lean_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_lean_wake = PTHREAD_COND_INITIALIZER;
static int s_lean_on;           /* 0: off; 1: the worker takes jobs */
static SDL_Window *s_lean_win;
static SDL_GLContext s_lean_ctx;
static uint32_t s_lean_made, s_lean_draws, s_lean_general;
static int s_lean_compare, s_lean_rest;     /* compare: this frame goes without */

static void *lean_worker(void *unused)
{
    int ok;

    (void)unused;
#if defined(__ANDROID__)
    /* The one window is the renderer's: a context without a surface. */
    ok = egl_bind((EGLContext)s_lean_ctx);
#else
    ok = SDL_GL_MakeCurrent(s_lean_win, s_lean_ctx) == 0;
#endif
    if (!ok) {
        fprintf(stderr, "  [GL] lean shaders off: no context on the worker (%s)\n",
                SDL_GetError());
        __atomic_store_n(&s_lean_on, 0, __ATOMIC_RELEASE);
        return NULL;
    }
    for (;;) {
        LeanJob *j;
        GLuint vs, ps, prog = 0;

        pthread_mutex_lock(&s_lean_lock);
        while (!s_lean_head)
            pthread_cond_wait(&s_lean_wake, &s_lean_lock);
        j = s_lean_head;
        if (!(s_lean_head = j->next))
            s_lean_tail = NULL;
        pthread_mutex_unlock(&s_lean_lock);

        vs = compile(GL_VERTEX_SHADER, j->src, j->vs_len);
        ps = vs ? compile(GL_FRAGMENT_SHADER, j->src + j->vs_len, j->ps_len) : 0;
        if (vs && ps)
            prog = link_program(vs, ps);
        if (vs)
            glDeleteShader(vs);
        if (ps)
            glDeleteShader(ps);
        glFinish();             /* done before the other context uses it */
        __atomic_store_n(&j->slot->prog, prog ? prog : LEAN_FAILED, __ATOMIC_RELEASE);
        free(j);
    }
    return NULL;
}

/* Called once with the back end's context current, which it stays. */
static void lean_init(void)
{
    const char *e = getenv("RECOMP_GPU_LEAN_SHADERS");
    pthread_t th;

    if (e && *e == '0')
        return;
    s_lean_compare = e && !strcmp(e, "compare");
#if !defined(__ANDROID__)
    /* GLX wants a drawable for every current context. */
    s_lean_win = SDL_CreateWindow("nv2a_gl lean", 0, 0, 16, 16,
                                  SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    make_current();
#endif
    SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1);
    s_lean_ctx = SDL_GL_CreateContext(s_lean_win ? s_lean_win : s_win);
    SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 0);
    make_current();
    if (!s_lean_ctx) {
        fprintf(stderr, "  [GL] lean shaders off: no second context (%s)\n", SDL_GetError());
        return;
    }
    s_lean_on = 1;
    if (pthread_create(&th, NULL, lean_worker, NULL) != 0)
        s_lean_on = 0;
    else
        pthread_detach(th);
}

/* The lean program for a draw whose general one is `prog`, or `prog`. */
static GLuint lean_for(const Nv2aHwDraw *d, const Nv2aHlslPsParams *psd, GLuint prog)
{
    static char src[256 * 1024];
    struct { uint64_t vs, ps; Nv2aHlslPsLean lean; } key;
    uint64_t h;
    uint32_t i;
    static struct { uint32_t moves; Nv2aHlslPsLean lean; GLuint prog; } last;

    if (!__atomic_load_n(&s_lean_on, __ATOMIC_ACQUIRE) || psd->atest[3]
        || s_lean_rest)
        return prog;
    s_lean_draws++;
    memset(&key, 0, sizeof key);
    key.vs = s_cur_vk;
    key.ps = s_cur_pk;
    nv2a_hlsl_ps_lean_key(psd, &key.lean);
    if (!s_plain && last.prog && last.moves == s_prog_moves
            && !memcmp(&last.lean, &key.lean, sizeof key.lean))
        return last.prog;
    h = hash64(&key, sizeof key, 0x9E3779B97F4A7C15ull) | 1u;
    for (i = 0; i < 16; i++) {
        GlLean *e = &s_lean[(h + i) % LEAN_SLOTS];

        if (e->key == h) {
            GLuint p = __atomic_load_n(&e->prog, __ATOMIC_ACQUIRE);
            if (p && p != LEAN_FAILED) {
                last.moves = s_prog_moves;
                last.lean = key.lean;
                return last.prog = p;
            }
            break;
        }
        if (!e->key) {
            int wc = 0;
            size_t nv = d->use_vp ? nv2a_glsl_vs(d->vp, src, sizeof src, &wc)
                                  : nv2a_glsl_vs_passthrough(src, sizeof src);
            size_t np = nv ? nv2a_glsl_ps_lean(&s_cur_psk, &key.lean, src + nv,
                                               sizeof src - nv) : 0;
            LeanJob *j = np ? (LeanJob *)malloc(sizeof *j + nv + np) : NULL;

            e->key = h;
            if (!j) {
                e->prog = LEAN_FAILED;
                break;
            }
            j->next = NULL;
            j->slot = e;
            j->vs_len = nv;
            j->ps_len = np;
            memcpy(j->src, src, nv + np);
            pthread_mutex_lock(&s_lean_lock);
            if (s_lean_tail)
                s_lean_tail->next = j;
            else
                s_lean_head = j;
            s_lean_tail = j;
            pthread_cond_signal(&s_lean_wake);
            pthread_mutex_unlock(&s_lean_lock);
            s_lean_made++;
            break;
        }
    }
    s_lean_general++;
    return prog;
}

/* ── Textures ── */

#define TEX_SLOTS 4096

typedef struct {
    uint32_t va, format, pitch, rect;     /* key */
    uint32_t w, h, levels, bytes;
    uint64_t shash;
    uint32_t checked_frame;
    GLuint   obj;
    int      cube;
    struct PackEntry *pack;               /* texture pack entry, or NULL */
} GlTexture;

static GlTexture s_tex[TEX_SLOTS];

static uint32_t level_bytes(uint32_t color, uint32_t w, uint32_t h, uint32_t pitch, int linear)
{
    uint32_t bb = d3d8_format_dxt_block_bytes(color);
    if (bb)
        return ((w + 3) / 4) * ((h + 3) / 4) * bb;
    if (linear)
        return pitch * h;
    return w * h * nv2a_pb_texel_bytes(color);
}

/* ── Texture packs ─────────────────────────────────────────────────────────
 *
 * As nv2a_d3d11.c (its notes there): RECOMP_TEXTURE_PACK names directories,
 * ';'-separated, highest priority first, of <crc32>_<w>x<h>_<fmt>.dds files
 * keyed by the top mip's bytes in guest memory; tails.txt names textures
 * whose first block the pool overwrote when it freed them. The keys are the
 * D3D11 back end's, so one pack serves both. A loader thread reads and
 * parses the files (a GL context belongs to one thread); the render thread
 * uploads one the first time its texture is drawn after it arrived, and
 * the original is drawn until then. RECOMP_TEXTURE_PACK_SYNC=1 loads in
 * place. BC1-3 need S3TC and BC7 needs GL 4.2 (or ARB_texture_compression
 * _bptc); a pack file the driver cannot take counts as a miss. */
static uint32_t s_crc_table[256];

static uint32_t crc32_bytes(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    size_t i;
    if (!s_crc_table[1]) {
        uint32_t k, j, v;
        for (k = 0; k < 256; k++) {
            for (v = k, j = 0; j < 8; j++)
                v = (v & 1) ? 0xEDB88320u ^ (v >> 1) : v >> 1;
            s_crc_table[k] = v;
        }
    }
    for (i = 0; i < n; i++)
        c = s_crc_table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* A parsed DDS, ready to upload. */
typedef struct {
    GLenum   ifmt, fmt, type;               /* fmt 0: compressed */
    uint32_t w, h, levels;
    uint32_t off[16], size[16];
    uint8_t *buf;
} PackImage;

static int s_have_s3tc = -1, s_have_bptc;

static PackImage *dds_parse(const char *path)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf = NULL;
    long n;
    uint32_t w, h, mips, flags, fourcc, bits, off = 128, block = 0, dxgi = 0, i;
    GLenum ifmt = 0, fmt = 0, type = 0;
    PackImage *im = NULL;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n > 128 && (buf = (uint8_t *)malloc((size_t)n)) != NULL
            && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (!buf || memcmp(buf, "DDS ", 4) != 0)
        goto fail;
    memcpy(&h, buf + 12, 4);
    memcpy(&w, buf + 16, 4);
    memcpy(&mips, buf + 28, 4);
    memcpy(&flags, buf + 80, 4);
    memcpy(&fourcc, buf + 84, 4);
    memcpy(&bits, buf + 88, 4);
    if (!mips) mips = 1;
    if (mips > 16) mips = 16;
    if (fourcc == 0x30315844u) {                    /* "DX10" */
        if (n < 148) goto fail;
        memcpy(&dxgi, buf + 128, 4);
        off = 148;
    } else if (fourcc == 0x31545844u) {             /* "DXT1" */
        dxgi = 71;
    } else if (fourcc == 0x33545844u) {             /* "DXT3" */
        dxgi = 74;
    } else if (fourcc == 0x35545844u) {             /* "DXT5" */
        dxgi = 77;
    } else if ((flags & 0x40u) && bits == 32) {     /* RGB, 32 bits */
        uint32_t rmask;
        memcpy(&rmask, buf + 92, 4);
        dxgi = rmask == 0x00FF0000u ? 87 : 28;
    }
    switch (dxgi) {                                 /* DXGI_FORMAT values */
    case 71: if (s_have_s3tc) { ifmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT; block = 8; } break;
    case 72: if (s_have_s3tc) { ifmt = GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT; block = 8; } break;
    case 74: if (s_have_s3tc) { ifmt = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT; block = 16; } break;
    case 75: if (s_have_s3tc) { ifmt = GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT; block = 16; } break;
    case 77: if (s_have_s3tc) { ifmt = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT; block = 16; } break;
    case 78: if (s_have_s3tc) { ifmt = GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT; block = 16; } break;
    case 80: ifmt = GL_COMPRESSED_RED_RGTC1; block = 8; break;
    case 83: ifmt = GL_COMPRESSED_RG_RGTC2; block = 16; break;
    case 98: if (s_have_bptc) { ifmt = GL_COMPRESSED_RGBA_BPTC_UNORM; block = 16; } break;
    case 99: if (s_have_bptc) { ifmt = GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM; block = 16; } break;
    case 87: ifmt = GL_RGBA8; fmt = GL_BGRA; type = GL_UNSIGNED_INT_8_8_8_8_REV; break;
    case 28: ifmt = GL_RGBA8; fmt = GL_RGBA; type = GL_UNSIGNED_BYTE; break;
    default: break;
    }
    if (!ifmt || !w || !h || w > 16384 || h > 16384)
        goto fail;
    if (!(im = (PackImage *)calloc(1, sizeof *im)))
        goto fail;
    for (i = 0; i < mips; i++) {
        uint32_t lw = w >> i ? w >> i : 1, lh = h >> i ? h >> i : 1;
        uint32_t size = block ? ((lw + 3) / 4) * block * ((lh + 3) / 4) : lw * lh * 4;
        if ((long)off + (long)size > n)
            break;
        im->off[i] = off;
        im->size[i] = size;
        off += size;
    }
    if (!i)
        goto fail;
    im->ifmt = ifmt; im->fmt = fmt; im->type = type;
    im->w = w; im->h = h; im->levels = i;
    im->buf = buf;
    return im;
fail:
    free(im);
    free(buf);
    return NULL;
}

typedef struct PackEntry {
    uint32_t crc, wh, color, used;          /* used = 0: empty */
    uint32_t va, bytes;                     /* the top mip, for RECOMP_TEXTURE_PACK_DUMP */
    uint32_t tail;                          /* crc32 of the top mip past its first block */
    PackImage *volatile img;                /* parsed by the loader, until uploaded */
    volatile int state;                     /* 0 queued, 1 parsed, 2 missing */
    GLuint obj;                             /* the uploaded replacement, render thread */
} PackEntry;
#define PACK_SLOTS 16384
static PackEntry *s_pack;
static const char *s_pack_dir;
static int s_pack_on = -1;
static unsigned s_pack_misses, s_pack_loaded, s_pack_freed;
#define PACK_TAIL_SLOTS 16384
static PackEntry **s_pack_tail;

/* RECOMP_TEXTURE_PACK_DUMP=<dir>: each missed texture's top mip as
 * <key>.raw, as nv2a_d3d11.c writes it. */
static void pack_dump(const PackEntry *pe)
{
    static const char *dir = (const char *)1;
    char path[1024];
    const uint8_t *src;
    FILE *f;

    if (dir == (const char *)1) {
        dir = getenv("RECOMP_TEXTURE_PACK_DUMP");
        if (dir && *dir)
            mkdir(dir, 0755);
    }
    if (!dir || !*dir || !pe->bytes || !guest_ok(pe->va, pe->bytes))
        return;
    src = guest() + pe->va;
    if (crc32_bytes(src, pe->bytes) != pe->crc)
        return;
    snprintf(path, sizeof path, "%s/%08x_%ux%u_%02x.raw", dir, pe->crc,
             pe->wh >> 16, pe->wh & 0xFFFFu, pe->color);
    if ((f = fopen(path, "wb")) != NULL) {
        fwrite(src, 1, pe->bytes, f);
        fclose(f);
    }
}

typedef struct { uint32_t tail, wh, color, crc; } PackTail;
#define PACK_TAILMAP_SLOTS 16384
static PackTail *s_tailmap;

static uint32_t tailmap_at(uint32_t tail, uint32_t wh, uint32_t color)
{
    return (tail ^ (wh * 2654435761u) ^ color) & (PACK_TAILMAP_SLOTS - 1);
}

static void tailmap_load(void)
{
    char path[1024], line[128];
    const char *d = s_pack_dir;
    unsigned n = 0;
    s_tailmap = (PackTail *)calloc(PACK_TAILMAP_SLOTS, sizeof *s_tailmap);
    while (s_tailmap && d && *d) {
        const char *end = strchr(d, ';');
        int len = end ? (int)(end - d) : (int)strlen(d);
        FILE *f;
        snprintf(path, sizeof path, "%.*s/tails.txt", len, d);
        if ((f = fopen(path, "r")) != NULL) {
            while (fgets(line, sizeof line, f)) {
                unsigned tail, w, h, fmt, crc, i;
                if (sscanf(line, "%8x_%ux%u_%2x %8x", &tail, &w, &h, &fmt, &crc) != 5 || !tail)
                    continue;
                for (i = 0; i < 64; i++) {
                    PackTail *s = &s_tailmap[(tailmap_at(tail, (w << 16) | h, fmt) + i)
                                             & (PACK_TAILMAP_SLOTS - 1)];
                    if (!s->tail) {
                        s->tail = tail; s->wh = (w << 16) | h; s->color = fmt; s->crc = crc;
                        n++;
                        break;
                    }
                }
            }
            fclose(f);
        }
        d = end ? end + 1 : NULL;
    }
    if (n)
        fprintf(stderr, "  [GL] texture pack: %u tails (freed textures)\n", n);
}

static uint32_t tailmap_find(const PackEntry *pe)
{
    uint32_t i, at;
    if (!s_tailmap || !pe->tail)
        return 0;
    at = tailmap_at(pe->tail, pe->wh, pe->color);
    for (i = 0; i < 64; i++) {
        const PackTail *s = &s_tailmap[(at + i) & (PACK_TAILMAP_SLOTS - 1)];
        if (!s->tail)
            return 0;
        if (s->tail == pe->tail && s->wh == pe->wh && s->color == pe->color)
            return s->crc;
    }
    return 0;
}

/* The first pack directory with this key wins. */
static PackImage *pack_find(uint32_t crc, uint32_t w, uint32_t h, uint32_t color)
{
    char path[1024];
    const char *d = s_pack_dir;
    PackImage *im = NULL;
    while (d && *d && !im) {
        const char *end = strchr(d, ';');
        int len = end ? (int)(end - d) : (int)strlen(d);
        snprintf(path, sizeof path, "%.*s/%08x_%ux%u_%02x.dds", len, d, crc, w, h, color);
        im = dds_parse(path);
        d = end ? end + 1 : NULL;
    }
    return im;
}

/* Probe the pack directories for one key and parse what is found. */
static void pack_load(PackEntry *pe)
{
    uint32_t w = pe->wh >> 16, h = pe->wh & 0xFFFFu, alt;
    PackImage *im = pack_find(pe->crc, w, h, pe->color);
    if (!im && (alt = tailmap_find(pe)) != 0 && (im = pack_find(alt, w, h, pe->color)) != NULL)
        __atomic_add_fetch(&s_pack_freed, 1, __ATOMIC_RELAXED);
    if (im) {
        if (__atomic_add_fetch(&s_pack_loaded, 1, __ATOMIC_RELAXED) <= 8)
            fprintf(stderr, "  [GL] texture pack: %08x_%ux%u_%02x\n", pe->crc, w, h, pe->color);
        pe->img = im;
        __atomic_store_n(&pe->state, 1, __ATOMIC_RELEASE);
    } else {
        const char *mf = getenv("RECOMP_TEXTURE_PACK_MISSES");
        FILE *f = mf && *mf ? fopen(mf, "a") : NULL;
        __atomic_add_fetch(&s_pack_misses, 1, __ATOMIC_RELAXED);
        if (f) {
            fprintf(f, "%08x_%ux%u_%02x\n", pe->crc, w, h, pe->color);
            fclose(f);
        }
        pack_dump(pe);
        __atomic_store_n(&pe->state, 2, __ATOMIC_RELEASE);
    }
}

#define PACK_QUEUE 4096
static PackEntry *s_pack_q[PACK_QUEUE];
static uint32_t s_pack_qhead, s_pack_qtail;
static pthread_mutex_t s_pack_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_pack_wake = PTHREAD_COND_INITIALIZER;
static int s_pack_sync;

static void *pack_loader(void *unused)
{
    (void)unused;
    for (;;) {
        while (__atomic_load_n(&s_pack_qtail, __ATOMIC_RELAXED)
               != __atomic_load_n(&s_pack_qhead, __ATOMIC_ACQUIRE)) {
            pack_load(s_pack_q[s_pack_qtail % PACK_QUEUE]);
            __atomic_add_fetch(&s_pack_qtail, 1, __ATOMIC_RELEASE);
        }
        pthread_mutex_lock(&s_pack_lock);
        if (__atomic_load_n(&s_pack_qtail, __ATOMIC_RELAXED)
                == __atomic_load_n(&s_pack_qhead, __ATOMIC_ACQUIRE))
            pthread_cond_wait(&s_pack_wake, &s_pack_lock);
        pthread_mutex_unlock(&s_pack_lock);
    }
    return NULL;
}

/* The pack entry for a texture whose guest bytes are new, or NULL. Render
 * thread (or the executor's, without one). */
static PackEntry *tex_pack_lookup(const Nv2aHwTexture *t, const GlTexture *e)
{
    uint32_t bb, crc, at, i, lb, wh = (e->w << 16) | e->h;
    int linear;
    PackEntry *pe = NULL;

    if (s_pack_on < 0) {
        s_pack_dir = getenv("RECOMP_TEXTURE_PACK");
        s_pack_on = s_pack_dir && *s_pack_dir
                 && (s_pack = (PackEntry *)calloc(PACK_SLOTS, sizeof *s_pack)) != NULL;
        if (s_pack_on) {
            const char *sy = getenv("RECOMP_TEXTURE_PACK_SYNC");
            pthread_t th;
            s_have_s3tc = epoxy_has_gl_extension("GL_EXT_texture_compression_s3tc");
            s_have_bptc = epoxy_gl_version() >= 42
                       || epoxy_has_gl_extension("GL_ARB_texture_compression_bptc")
                       || epoxy_has_gl_extension("GL_EXT_texture_compression_bptc"); /* ES */
            s_pack_sync = sy && *sy && *sy != '0';
            tailmap_load();
            if (!s_pack_sync) {
                if (pthread_create(&th, NULL, pack_loader, NULL) == 0)
                    pthread_detach(th);
                else
                    s_pack_sync = 1;
            }
            fprintf(stderr, "  [GL] texture pack: %s (%s; S3TC %s, BC7 %s)\n", s_pack_dir,
                    s_pack_sync ? "loaded in place" : "loaded in the background",
                    s_have_s3tc ? "yes" : "no", s_have_bptc ? "yes" : "no");
        }
    }
    if (!s_pack_on || e->cube)
        return NULL;
    bb = d3d8_format_dxt_block_bytes(t->color);
    linear = !d3d8_format_is_swizzled(t->color) && !bb;
    lb = level_bytes(t->color, e->w, e->h, t->pitch, linear);
    crc = crc32_bytes(guest() + t->va, lb);
    at = (crc ^ (e->w * 73856093u) ^ (e->h * 19349663u) ^ t->color) & (PACK_SLOTS - 1);
    for (i = 0; i < 64; i++) {
        PackEntry *c = &s_pack[(at + i) & (PACK_SLOTS - 1)];
        if (!c->used) { pe = c; break; }
        if (c->crc == crc && c->wh == wh && c->color == t->color)
            return c;
    }
    if (!pe)
        return NULL;                          /* table full here: no probe */
    /* A DXT texture whose first block alone changed is one already seen
     * (the pool's free-list header): keep its replacement. */
    if (bb && lb > 64) {
        uint32_t tail = crc32_bytes(guest() + t->va + 16, lb - 16);
        uint32_t ta = (tail ^ (wh * 2654435761u) ^ t->color) & (PACK_TAIL_SLOTS - 1);
        if (!s_pack_tail)
            s_pack_tail = (PackEntry **)calloc(PACK_TAIL_SLOTS, sizeof *s_pack_tail);
        for (i = 0; s_pack_tail && i < 64; i++) {
            PackEntry **slot = &s_pack_tail[(ta + i) & (PACK_TAIL_SLOTS - 1)];
            PackEntry *c = *slot;
            if (!c) {
                *slot = pe;                   /* first sight: remember it */
                break;
            }
            if (c->tail == tail && c->wh == wh && c->color == t->color) {
                s_pack_freed++;
                return c;
            }
        }
        pe->tail = tail;
    }
    pe->used = 1;
    pe->crc = crc;
    pe->wh = wh;
    pe->color = t->color;
    pe->va = t->va;
    pe->bytes = lb;
    pe->state = 0;
    if (s_pack_sync || s_pack_qhead - __atomic_load_n(&s_pack_qtail, __ATOMIC_ACQUIRE) >= PACK_QUEUE) {
        pack_load(pe);
    } else {
        s_pack_q[s_pack_qhead % PACK_QUEUE] = pe;
        pthread_mutex_lock(&s_pack_lock);
        __atomic_add_fetch(&s_pack_qhead, 1, __ATOMIC_RELEASE);   /* publishes the slot */
        pthread_cond_signal(&s_pack_wake);
        pthread_mutex_unlock(&s_pack_lock);
    }
    return pe;
}

/* The replacement's texture, uploaded here the first time it is asked for
 * once parsed; 0 while it is still loading or when the pack has none. */
static GLuint pack_texture(PackEntry *pe)
{
    PackImage *im;
    uint32_t i;

    if (pe->obj || __atomic_load_n(&pe->state, __ATOMIC_ACQUIRE) != 1)
        return pe->obj;
    forget_textures();
    im = pe->img;
    pe->img = NULL;
    pe->state = 2;                            /* uploaded (or failed): done */
    if (!im)
        return 0;
    glGenTextures(1, &pe->obj);
    glBindTexture(GL_TEXTURE_2D, pe->obj);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, (GLint)im->levels - 1);
    if (im->fmt == GL_BGRA)
        es_bgra_swizzle(GL_TEXTURE_2D);
    for (i = 0; i < im->levels; i++) {
        GLsizei lw = (GLsizei)(im->w >> i ? im->w >> i : 1);
        GLsizei lh = (GLsizei)(im->h >> i ? im->h >> i : 1);
        if (im->fmt == GL_BGRA)
            glTexImage2D(GL_TEXTURE_2D, (GLint)i, (GLint)im->ifmt, lw, lh, 0,
                         GL_RGBA8_FMT, GL_RGBA8_TYPE, im->buf + im->off[i]);
        else if (im->fmt)
            glTexImage2D(GL_TEXTURE_2D, (GLint)i, (GLint)im->ifmt, lw, lh, 0,
                         im->fmt, im->type, im->buf + im->off[i]);
        else
            glCompressedTexImage2D(GL_TEXTURE_2D, (GLint)i, im->ifmt, lw, lh, 0,
                                   (GLsizei)im->size[i], im->buf + im->off[i]);
    }
    free(im->buf);
    free(im);
    s_tex_uploads++;
    return pe->obj;
}

/* Every level (and face) decoded to A8R8G8B8 and uploaded. */
static int tex_upload(GlTexture *e, const Nv2aHwTexture *t)
{
    static uint32_t *scratch;
    static size_t scratch_n;
    const uint8_t *src = guest() + t->va;
    int linear = !d3d8_format_is_swizzled(t->color) && !d3d8_format_dxt_block_bytes(t->color);
    uint32_t lv, w, h, off, face, faces = e->cube ? 6 : 1, face_stride = 0;
    GLenum target = e->cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

    for (lv = 0, w = e->w, h = e->h; lv < e->levels; lv++) {
        face_stride += level_bytes(t->color, w, h, t->pitch, linear);
        if (w > 1) w >>= 1;
        if (h > 1) h >>= 1;
    }
    face_stride = (face_stride + 127u) & ~127u;
    forget_textures();
    glBindTexture(target, e->obj);
    glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, (GLint)e->levels - 1);
    es_bgra_swizzle(target);                    /* the decoder writes BGRA bytes */
    for (face = 0; face < faces; face++) {
        GLenum ft = e->cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + face : GL_TEXTURE_2D;
        off = face * face_stride;
        for (lv = 0, w = e->w, h = e->h; lv < e->levels; lv++) {
            size_t need = (size_t)w * h;
            if (need > scratch_n) {
                free(scratch);
                scratch = (uint32_t *)malloc(need * 4);
                scratch_n = scratch ? need : 0;
                if (!scratch)
                    return 0;
            }
            if (!nv2a_pb_decode_level(t->color, src + off, w, h, linear ? t->pitch : 0, scratch))
                return 0;
            glTexImage2D(ft, (GLint)lv, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                         GL_RGBA8_FMT, GL_RGBA8_TYPE, scratch);
            off += level_bytes(t->color, w, h, t->pitch, linear);
            if (w > 1) w >>= 1;
            if (h > 1) h >>= 1;
        }
    }
    s_tex_uploads++;
    return 1;
}

/* The texture a stage samples, current with guest memory (checked once a
 * frame, sparsely). 0: none. */
static GLuint tex_for_impl(const Nv2aHwTexture *t, int *cube, uint32_t *tw, uint32_t *th)
{
    uint32_t bb = d3d8_format_dxt_block_bytes(t->color);
    int swz = d3d8_format_is_swizzled(t->color) || bb;
    int linear = !swz;
    uint32_t w = t->width, h = t->height, levels = 1, lv, lw, lh, bytes = 0, faces;
    uint32_t rect = (t->width << 16) | (t->height & 0xFFFFu);
    uint32_t at, i;
    GlTexture *e = NULL;

    if (!w || !h || w > 4096 || h > 4096 || !t->va)
        return 0;
    if (!bb && !nv2a_pb_texel_bytes(t->color))
        return 0;
    if (swz) {
        levels = (t->format >> 16) & 0xFu;
        if (!levels)
            levels = 1;
        for (lv = 1, lw = w, lh = h; lv < levels; lv++) {
            if (lw == 1 && lh == 1)
                break;
            lw = lw > 1 ? lw >> 1 : 1;
            lh = lh > 1 ? lh >> 1 : 1;
        }
        levels = lv;
    }
    *cube = (t->format & 4u) && w == h && swz;
    faces = *cube ? 6 : 1;
    for (lv = 0, lw = w, lh = h; lv < levels; lv++) {
        bytes += level_bytes(t->color, lw, lh, t->pitch, linear);
        if (lw > 1) lw >>= 1;
        if (lh > 1) lh >>= 1;
    }
    if (faces > 1)
        bytes = ((bytes + 127u) & ~127u) * faces;
    if (!guest_ok(t->va, bytes))
        return 0;

    at = (t->va >> 6) * 2654435761u % TEX_SLOTS;
    for (i = 0; i < 64; i++) {
        GlTexture *c = &s_tex[(at + i) % TEX_SLOTS];
        if (c->obj && c->va == t->va && c->format == t->format && c->pitch == t->pitch
                && c->rect == rect) {
            e = c;
            break;
        }
        if (!c->obj && !e)
            e = c;
    }
    if (!e)
        e = &s_tex[at];                          /* full there: reuse the home slot */
    if (!e->obj || e->va != t->va || e->format != t->format || e->pitch != t->pitch
            || e->rect != rect) {
        forget_textures();
        if (e->obj)
            glDeleteTextures(1, &e->obj);
        memset(e, 0, sizeof *e);
        glGenTextures(1, &e->obj);
        e->va = t->va;
        e->format = t->format;
        e->pitch = t->pitch;
        e->rect = rect;
        e->w = w;
        e->h = h;
        e->levels = levels;
        e->bytes = bytes;
        e->cube = *cube;
        e->shash = hash_sparse(guest() + t->va, bytes);
        e->checked_frame = s_frame;
        if (!tex_upload(e, t))
            return 0;
        e->pack = tex_pack_lookup(t, e);
    } else if (e->checked_frame != s_frame) {
        uint64_t sh = hash_sparse(guest() + t->va, bytes);
        e->checked_frame = s_frame;
        if (sh != e->shash) {
            e->shash = sh;
            tex_upload(e, t);
            e->pack = tex_pack_lookup(t, e);
        }
    }
    /* The size stays the original's: rectangle coordinates are scaled by
     * it, and a replacement is sampled with normalised ones. */
    *tw = w;
    *th = h;
    if (e->pack) {
        GLuint r = pack_texture(e->pack);
        if (r)
            return r;
    }
    return e->obj;
}

/* The object found for a texture holds for the rest of the frame, as its
 * check against guest memory does, while no object is made or dropped. */
static GLuint tex_for(const Nv2aHwTexture *t, int *cube, uint32_t *tw, uint32_t *th)
{
    static struct {
        uint32_t va, format, color, width, height, pitch, frame, gen;
        GLuint obj;
        int cube;
    } memo[256], *m;
    uint64_t t0;
    GLuint r;

    m = &memo[((t->va >> 7) ^ (t->va >> 15) ^ (t->format >> 16)) & 255u];
    if (m->obj && m->frame == s_frame && m->gen == s_tex_gen && m->va == t->va
            && m->format == t->format && m->color == t->color && m->pitch == t->pitch
            && m->width == t->width && m->height == t->height) {
        *cube = m->cube;
        *tw = t->width;
        *th = t->height;
        return m->obj;
    }
    t0 = now_ns();
    r = tex_for_impl(t, cube, tw, th);
    s_ns_tex += now_ns() - t0;
    m->va = t->va;
    m->format = t->format;
    m->color = t->color;
    m->width = t->width;
    m->height = t->height;
    m->pitch = t->pitch;
    m->frame = s_frame;
    m->gen = s_tex_gen;
    m->obj = r;
    m->cube = *cube;
    return r;
}

/* Sampler objects by filter, address and border. */
#define SAMPLER_SLOTS 256
static struct { uint64_t key; GLuint obj; } s_samplers[SAMPLER_SLOTS];

static GLint wrap_mode(uint32_t m)
{
    switch (m) {
    case 2: return GL_MIRRORED_REPEAT;
    case 3: case 5: return GL_CLAMP_TO_EDGE;
    case 4: return GL_CLAMP_TO_BORDER;
    default: return GL_REPEAT;
    }
}

static GLuint sampler_for(const Nv2aHwTexture *t, uint32_t levels)
{
    uint32_t min = (t->filter >> 16) & 0x3Fu, mag = (t->filter >> 24) & 0xFu;
    int lmin = (min == 2 || min == 4 || min == 6 || min == 7);
    int lmip = (min == 5 || min == 6);
    int mips = (min >= 3 && min <= 6) && levels > 1;
    uint64_t key = ((uint64_t)(t->address & 0xFFFFFu) << 40) ^ ((uint64_t)t->border << 8)
                 ^ (uint64_t)((lmin << 3) | (lmip << 2) | (mips << 1) | (mag != 1));
    uint32_t at = (uint32_t)(hash64(&key, sizeof key, 5) % SAMPLER_SLOTS), i;

    for (i = 0; i < SAMPLER_SLOTS; i++) {
        uint32_t k = (at + i) % SAMPLER_SLOTS;
        if (s_samplers[k].obj && s_samplers[k].key == key)
            return s_samplers[k].obj;
        if (!s_samplers[k].obj) {
            GLuint s;
            float border[4];
            glGenSamplers(1, &s);
            glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, mag != 1 ? GL_LINEAR : GL_NEAREST);
            glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER,
                                mips ? (lmin ? (lmip ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR_MIPMAP_NEAREST)
                                             : (lmip ? GL_NEAREST_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_NEAREST))
                                     : (lmin ? GL_LINEAR : GL_NEAREST));
            glSamplerParameteri(s, GL_TEXTURE_WRAP_S, wrap_mode(t->address & 0xFu));
            glSamplerParameteri(s, GL_TEXTURE_WRAP_T, wrap_mode((t->address >> 8) & 0xFu));
            glSamplerParameteri(s, GL_TEXTURE_WRAP_R, wrap_mode((t->address >> 16) & 0xFu));
            /* RECOMP_GPU_ANISO=<2-16>, as nv2a_d3d11.c: anisotropic filtering
             * for textures the title already filters linearly across mip
             * levels (ground seen at a grazing angle), never for point-sampled
             * or unmipped ones (UI, fonts, lookup tables). Core in GL 4.6,
             * an extension nearly everywhere else (macOS included). */
            {
                static float aniso = -1.0f;
                if (aniso < 0.0f) {
                    const char *e = getenv("RECOMP_GPU_ANISO");
                    aniso = e ? (float)atoi(e) : 0.0f;
                    if (aniso > 1.0f && (epoxy_gl_version() >= 46
                            || epoxy_has_gl_extension("GL_ARB_texture_filter_anisotropic")
                            || epoxy_has_gl_extension("GL_EXT_texture_filter_anisotropic"))) {
                        GLfloat most = 1.0f;
                        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &most);
                        if (aniso > most) aniso = most;
                    } else {
                        aniso = 0.0f;
                    }
                }
                if (aniso > 1.0f && mips && lmin)
                    glSamplerParameterf(s, GL_TEXTURE_MAX_ANISOTROPY_EXT, aniso);
            }
            unpack_argb(t->border, border);
            glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, border);
            s_samplers[k].key = key;
            s_samplers[k].obj = s;
            return s;
        }
    }
    return 0;
}

/* ── Geometry ── */

static void attr_gl(const Nv2aHwAttr *a, GLint *comps, GLenum *type, uint32_t *bytes,
                    uint32_t *mode)
{
    *comps = 0;
    switch (a->type) {
    case 2:
        *mode = NV2A_HLSL_AFMT_FLOAT;
        *comps = a->size >= 1 && a->size <= 3 ? (GLint)a->size : 4;
        *type = GL_UNSIGNED_INT;
        *bytes = 4u * (uint32_t)*comps;
        return;
    case 0:
        *mode = NV2A_HLSL_AFMT_COLOR;
        *comps = 4; *type = GL_UNSIGNED_BYTE; *bytes = 4;
        return;
    case 4:
        *mode = NV2A_HLSL_AFMT_UBYTE;
        *comps = a->size == 1 || a->size == 2 ? (GLint)a->size : 4;
        *type = GL_UNSIGNED_BYTE; *bytes = (uint32_t)*comps;
        return;
    case 1: case 5:
        *mode = a->type == 1 ? NV2A_HLSL_AFMT_S1 : NV2A_HLSL_AFMT_S32K;
        *comps = a->size == 1 || a->size == 2 ? (GLint)a->size : 4;
        *type = GL_UNSIGNED_SHORT; *bytes = 2u * (uint32_t)*comps;
        return;
    case 6:
        *mode = NV2A_HLSL_AFMT_CMP;
        *comps = 1; *type = GL_UNSIGNED_INT; *bytes = 4;
        return;
    default:
        *mode = NV2A_HLSL_AFMT_ABSENT;
        *bytes = 0;
        return;
    }
}

static uint32_t tri_indices(uint32_t prim, uint32_t n)
{
    switch (prim) {
    case 5:  return (n / 3) * 3;                       /* TRIANGLES */
    case 6:                                            /* TRIANGLE_STRIP */
    case 7:                                            /* TRIANGLE_FAN */
    case 10: return n >= 3 ? (n - 2) * 3 : 0;          /* POLYGON */
    case 8:  return (n / 4) * 6;                       /* QUADS */
    case 9:  return n >= 4 ? ((n - 2) / 2) * 6 : 0;    /* QUAD_STRIP */
    default: return 0;
    }
}

/* A vertex array object for each layout the title uses (GL 4.3, ES 3.1:
 * formats apart from buffers): a draw with the last one's layout then sets
 * nothing. One stream, the usual case, is read from the start of the ring,
 * with its place given as the base vertex; more are bound where they are. */
typedef struct {
    uint32_t streams, stride[4];
    struct { uint8_t on, comps, stream, pad; uint16_t type, at; } attr[16];
} GlLayout;
#define VAO_SLOTS 64
static struct { GlLayout l; GLuint vao; } s_vaos[VAO_SLOTS];
static int      s_vab;              /* the driver has them */
static uint32_t s_draw_count;       /* vertices the draw reads from index 0, if known */
/* Geometry the batches have put together: vertices in the ring, triangles'
 * indices from vb_at. idx NULL: none, the draw brings its own. */
static struct { const uint16_t *idx; uint32_t nidx, vb_at; } s_ready;
static uint8_t *s_cmd;              /* the packets' ring; NULL without a render thread */

/* The vertices of queued draws, written by the executor's thread straight
 * into memory the GPU reads (persistent mappings only; s_q.map is NULL
 * without them, and the vertices then travel in the packets). A ring of
 * Q_PARTS parts, counted on and on: part n lies at n % Q_PARTS. A draw's
 * vertices lie in one part. The render thread fences a part when the first
 * draw of a later one arrives and counts it free once the GPU has passed the
 * fence; the executor waits for that before it writes there again. */
#define Q_PARTS 4
#define Q_PART_BYTES (8u << 20)
static struct {
    GLuint   buf;
    uint8_t *map;
    uint32_t part, pos;             /* the executor's: where it writes */
    uint32_t reading;               /* the render thread's: the part of the last draw */
    uint32_t freed;                 /* parts the GPU is done with (atomic) */
    GLsync   fence[Q_PARTS];
} s_q;
static uint64_t s_calls;            /* draw calls made, for the title's s_draws */

/* Make the layout's object current. 0: no room for another. */
static int layout_bind(const GlLayout *l)
{
    static uint32_t last;
    uint32_t i, a;

    if (s_cur_vao && s_cur_vao == s_vaos[last].vao && !memcmp(l, &s_vaos[last].l, sizeof *l))
        return 1;
    for (i = 0; i < VAO_SLOTS && s_vaos[i].vao; i++)
        if (!memcmp(l, &s_vaos[i].l, sizeof *l))
            break;
    if (i == VAO_SLOTS)
        return 0;
    last = i;
    if (s_vaos[i].vao) {
        glBindVertexArray(s_cur_vao = s_vaos[i].vao);
        return 1;
    }
    s_vaos[i].l = *l;
    glGenVertexArrays(1, &s_vaos[i].vao);
    glBindVertexArray(s_cur_vao = s_vaos[i].vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_iring.buf);
    for (a = 0; a < 16; a++) {
        if (!l->attr[a].on)
            continue;
        glEnableVertexAttribArray(a);
        glVertexAttribIFormat(a, l->attr[a].comps, l->attr[a].type, l->attr[a].at);
        glVertexAttribBinding(a, l->attr[a].stream);
    }
    if (l->streams == 1)
        glBindVertexBuffer(0, s_q.map ? s_q.buf : s_vring.buf, 0, (GLsizei)l->stride[0]);
    return 1;
}

#define EMIT_TRIS(NAME, TYPE) \
static void NAME(uint32_t prim, const uint32_t *idx, uint32_t n, uint32_t base, TYPE *out) \
{ \
    uint32_t i, k = 0; \
 \
    switch (prim) { \
    case 5: \
        for (i = 0; i + 2 < n; i += 3) { \
            out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 1] - base); out[k++] = (TYPE)(idx[i + 2] - base); \
        } \
        break; \
    case 6: \
        for (i = 0; i + 2 < n; i++) { \
            if (i & 1) { out[k++] = (TYPE)(idx[i + 1] - base); out[k++] = (TYPE)(idx[i] - base); } \
            else       { out[k++] = (TYPE)(idx[i] - base);     out[k++] = (TYPE)(idx[i + 1] - base); } \
            out[k++] = (TYPE)(idx[i + 2] - base); \
        } \
        break; \
    case 7: \
    case 10: \
        for (i = 1; i + 1 < n; i++) { \
            out[k++] = (TYPE)(idx[0] - base); out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 1] - base); \
        } \
        break; \
    case 8: \
        for (i = 0; i + 3 < n; i += 4) { \
            out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 1] - base); out[k++] = (TYPE)(idx[i + 2] - base); \
            out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 2] - base); out[k++] = (TYPE)(idx[i + 3] - base); \
        } \
        break; \
    case 9: \
        for (i = 0; i + 3 < n; i += 2) { \
            out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 1] - base); out[k++] = (TYPE)(idx[i + 3] - base); \
            out[k++] = (TYPE)(idx[i] - base); out[k++] = (TYPE)(idx[i + 3] - base); out[k++] = (TYPE)(idx[i + 2] - base); \
        } \
        break; \
    default: \
        break; \
    } \
}
EMIT_TRIS(emit_tris, uint32_t)
EMIT_TRIS(emit_tris16, uint16_t)

static int draw_init(void)
{
    glGenVertexArrays(1, &s_vao);
    glBindVertexArray(s_vao);           /* first: the index ring binds into it */
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &s_ubo_align);
    /* Persistent streaming rings. On ES that is GL_EXT_buffer_storage: without
     * it every upload maps and unmaps a range, three rings a draw, and on a
     * phone (Adreno 830) ML1 ran at 1-2 fps. */
    s_persistent = s_es ? epoxy_has_gl_extension("GL_EXT_buffer_storage")
                        : epoxy_gl_version() >= 44 || epoxy_has_gl_extension("GL_ARB_buffer_storage");
    if (s_es)
        fprintf(stderr, "  [GL] streaming rings: %s\n",
                s_persistent ? "persistent (GL_EXT_buffer_storage)" : "mapped per upload");
    if (s_ubo_align < 16)
        s_ubo_align = 16;
    s_vab = s_es || epoxy_gl_version() >= 43
         || epoxy_has_gl_extension("GL_ARB_vertex_attrib_binding");
    forget_state();
    if (s_persistent && s_cmd) {
        GlRing r;
        memset(&r, 0, sizeof r);
        ring_init(&r, GL_ARRAY_BUFFER, Q_PARTS * Q_PART_BYTES);
        s_q.buf = r.buf;
        s_q.map = r.map;
    }
    ring_init(&s_vring, GL_ARRAY_BUFFER, s_q.map ? 8u << 20 : 32u << 20);
    ring_init(&s_iring, GL_ELEMENT_ARRAY_BUFFER, 8u << 20);
    ring_init(&s_uring, GL_UNIFORM_BUFFER, 16u << 20);
    /* No depth clip, as the D3D11 path (and the software one) draw. */
    if (!s_es || epoxy_has_gl_extension("GL_EXT_depth_clamp"))
        glEnable(GL_DEPTH_CLAMP);
    lean_init();
    return 1;
}

/* The state outside the shaders, NV2A's values being GL's enums. */
static void fixed_function(const Nv2aHwDraw *d)
{
    GlFixed f;
    int all = !s_fixed_known;

    memset(&f, 0, sizeof f);
    f.clip[0] = (int32_t)gpu_px(d->clip_x);
    f.clip[1] = (int32_t)gpu_px(d->clip_y);
    f.clip[2] = (int32_t)gpu_px(d->clip_x + d->clip_w) - f.clip[0];
    f.clip[3] = (int32_t)gpu_px(d->clip_y + d->clip_h) - f.clip[1];
    f.color_mask = d->color_mask & 0x01010101u;
    /* What a disabled test would use stays as it was; with nothing known, as
     * no title can ask for it, so that enabling the test sends it. */
    if (all) {
        f.sfactor = f.depth_func = f.depth_mask = f.sfunc = f.sfail = f.smask = ~0u;
    } else {
        f.sfactor = s_fixed.sfactor; f.dfactor = s_fixed.dfactor;
        f.blend_eq = s_fixed.blend_eq; f.blend_color = s_fixed.blend_color;
        f.depth_func = s_fixed.depth_func; f.depth_mask = s_fixed.depth_mask;
        f.sfunc = s_fixed.sfunc; f.sref = s_fixed.sref; f.sfmask = s_fixed.sfmask;
        f.sfail = s_fixed.sfail; f.szfail = s_fixed.szfail; f.szpass = s_fixed.szpass;
        f.smask = s_fixed.smask;
    }
    if (d->blend_enable) {
        f.sfactor = d->blend_sfactor;
        f.dfactor = d->blend_dfactor;
        f.blend_eq = d->blend_eq ? d->blend_eq : GL_FUNC_ADD;
        f.blend_color = d->blend_color;
    }
    f.blend = d->blend_enable != 0;
    f.depth = d->depth_test && d->zeta_va;
    if (f.depth) {
        f.depth_func = d->depth_func >= 0x200 && d->depth_func <= 0x207 ? d->depth_func : GL_ALWAYS;
        f.depth_mask = d->depth_mask != 0;
    }
    f.stencil = d->stencil_test && d->zeta_va;
    if (f.stencil) {
        f.sfunc = d->stencil_func >= 0x200 && d->stencil_func <= 0x207 ? d->stencil_func : GL_ALWAYS;
        f.sref = d->stencil_ref & 0xFFu;
        f.sfmask = d->stencil_func_mask & 0xFFu;
        f.sfail = d->stencil_fail ? d->stencil_fail : GL_ZERO;
        f.szfail = d->stencil_zfail ? d->stencil_zfail : GL_ZERO;
        f.szpass = d->stencil_zpass ? d->stencil_zpass : GL_ZERO;
        f.smask = d->stencil_mask & 0xFFu;
    }
    if (!all && !memcmp(&f, &s_fixed, sizeof f))
        return;
    if (all) {
        glEnable(GL_SCISSOR_TEST);
        glDisable(GL_CULL_FACE);    /* as nv2a_d3d11.c: culling not yet checked */
    }
    if (all || memcmp(f.clip, s_fixed.clip, sizeof f.clip))
        glScissor(f.clip[0], f.clip[1], f.clip[2], f.clip[3]);
    if (all || f.color_mask != s_fixed.color_mask)
        glColorMask((f.color_mask & 0x00010000u) != 0, (f.color_mask & 0x00000100u) != 0,
                    (f.color_mask & 0x00000001u) != 0, (f.color_mask & 0x01000000u) != 0);
    if (all || f.blend != s_fixed.blend)
        (f.blend ? glEnable : glDisable)(GL_BLEND);
    if (f.blend) {
        if (all || f.sfactor != s_fixed.sfactor || f.dfactor != s_fixed.dfactor
                || f.blend_eq != s_fixed.blend_eq || f.blend_color != s_fixed.blend_color) {
            float bc[4];
            unpack_argb(f.blend_color, bc);
            glBlendFunc(f.sfactor, f.dfactor);
            glBlendEquation(f.blend_eq);
            glBlendColor(bc[0], bc[1], bc[2], bc[3]);
        }
    }
    if (all || f.depth != s_fixed.depth)
        (f.depth ? glEnable : glDisable)(GL_DEPTH_TEST);
    if (f.depth) {
        if (all || f.depth_func != s_fixed.depth_func)
            glDepthFunc(f.depth_func);
        if (all || f.depth_mask != s_fixed.depth_mask)
            glDepthMask(f.depth_mask ? GL_TRUE : GL_FALSE);
    }
    if (all || f.stencil != s_fixed.stencil)
        (f.stencil ? glEnable : glDisable)(GL_STENCIL_TEST);
    if (f.stencil) {
        if (all || f.sfunc != s_fixed.sfunc || f.sref != s_fixed.sref || f.sfmask != s_fixed.sfmask)
            glStencilFunc(f.sfunc, (GLint)f.sref, f.sfmask);
        if (all || f.sfail != s_fixed.sfail || f.szfail != s_fixed.szfail
                || f.szpass != s_fixed.szpass)
            glStencilOp(f.sfail, f.szfail, f.szpass);
        if (all || f.smask != s_fixed.smask)
            glStencilMask(f.smask);
    }
    s_fixed = f;
    s_fixed_known = 1;
}

static void draw_impl(const Nv2aHwDraw *d)
{
    static uint8_t *vbuf;
    static size_t vbuf_cap;
    static uint32_t *ibuf;
    static size_t ibuf_cap;
    const uint8_t *mem;
    struct { uint32_t base, stride, end, at; } st[16];
    Nv2aHlslVsParams vsd;
    Nv2aHlslPsParams psd;
    uint32_t nstreams = 0, i, a, lo = 0xFFFFFFFFu, hi = 0, nidx, count, w, h, total;
    uint32_t vb_at = 0, ib_at = 0, at = 0, idx_bytes = 4;
    GLenum idx_type = GL_UNSIGNED_INT;
    uint64_t mark = 0, tnow;
    static struct {
        Nv2aHwTexture t;
        uint32_t color_va, frame, gen, unit;
        GLuint tex, smp;
        GLenum target;
        float tsc[4];
    } stage[4];
    GlLayout layout;
    GLint base_vertex = 0;
    int vab;
#define MARK(k) do { if (s_profile) { tnow = now_ns(); s_ns_part[k] += tnow - mark; mark = tnow; } } while (0)

    if (s_profile < 0)
        s_profile = getenv("RECOMP_GL_PROFILE") != NULL;
    if (s_profile)
        mark = now_ns();
    GLuint prog;

    if (!on_thread())
        return;
    s_draws += !s_ready.idx || s_draw_count;
    if (s_plain)
        forget_state();
    if (d->idx_count < 3 || !d->comb || (d->use_vp && !d->vp))
        return;
    nidx = s_ready.idx ? s_ready.nidx : tri_indices(d->prim, d->idx_count);
    if (!nidx)
        return;
    if (s_ready.idx && !s_draw_count) {
        lo = hi = 0;
    } else if (s_draw_count) {      /* queue_draw has been through them */
        lo = 0;
        hi = s_draw_count - 1;
    } else {
        for (i = 0; i < d->idx_count; i++) {
            if (d->idx[i] < lo) lo = d->idx[i];
            if (d->idx[i] > hi) hi = d->idx[i];
        }
    }
    count = hi - lo + 1;
    if (count > (1u << 20) || !(prog = program_for(d))) {
        s_skipped++;
        return;
    }
    MARK(0);
    if (!bind_targets(d, d->color_va && (d->color_mask & 0x01010101u), d->zeta_va != 0, &w, &h)) {
        s_skipped++;
        return;
    }
    mem = d->inline_base ? d->inline_base : guest();

    MARK(1);
    /* Streams: one per interleaved buffer, copied over the index range. */
    memset(&vsd, 0, sizeof vsd);
    memset(&layout, 0, sizeof layout);
    for (a = 0; a < 16; a++) {
        const Nv2aHwAttr *at = &d->attr[a];
        uint32_t bytes = 0, mode = 0, s;
        GLint comps = 0;
        GLenum type = GL_UNSIGNED_INT;

        if (d->cur_attr)
            memcpy(vsd.adef[a], d->cur_attr[a], sizeof vsd.adef[a]);
        else
            vsd.adef[a][3] = 1.0f;
        if (!at->size || !at->stride || (!d->inline_base && !at->offset))
            continue;
        attr_gl(at, &comps, &type, &bytes, &mode);
        if (!comps || (at->stride % 4) || (at->offset % 4))
            continue;
        for (s = 0; s < nstreams; s++)
            if (st[s].stride == at->stride && at->offset >= st[s].base
                    && at->offset + bytes <= st[s].base + at->stride)
                break;
        if (s == nstreams) {
            st[s].base = at->offset;
            st[s].stride = at->stride;
            st[s].end = 0;
            nstreams++;
        }
        if (at->offset - st[s].base + bytes > st[s].end)
            st[s].end = at->offset - st[s].base + bytes;
        vsd.afmt[a][0] = mode;
        vsd.afmt[a][1] = at->size;
        layout.attr[a].on = 1;
        layout.attr[a].comps = (uint8_t)comps;
        layout.attr[a].type = (uint16_t)type;
        layout.attr[a].stream = (uint8_t)s;
        layout.attr[a].at = (uint16_t)(at->offset - st[s].base);
    }
    layout.streams = nstreams;
    vab = s_vab && !s_plain && nstreams && nstreams <= 4 && (!s_q.map || s_ready.idx);
    for (i = 0; i < nstreams; i++) {
        if (i < 4)
            layout.stride[i] = st[i].stride;
        if (st[i].stride > 2047)            /* GL's sure limits */
            vab = 0;
    }
    for (i = 0, total = 0; i < nstreams; i++) {
        st[i].at = total;
        total += ((count - 1) * st[i].stride + st[i].end + 16 + 15) & ~15u;
    }
    for (i = 0; i < nstreams; i++)
        if (!d->inline_base && !guest_ok(st[i].base + lo * st[i].stride,
                                         (count - 1) * st[i].stride + st[i].end)) {
            s_skipped++;
            return;
        }
    /* Straight into a persistent ring; through a staging copy otherwise. */
    if (s_ready.idx) {
        vb_at = s_ready.vb_at;
        st[0].at = 0;
    } else {
        uint32_t align = vab && nstreams == 1 ? st[0].stride : 16;
        uint8_t *dst = ring_alloc(&s_vring, total ? total : 16, align, &vb_at);
        if (!dst) {
            if (vbuf_cap < total) {
                uint8_t *n = (uint8_t *)realloc(vbuf, total);
                if (!n)
                    return;
                vbuf = n;
                vbuf_cap = total;
            }
            dst = vbuf;
        }
        for (i = 0; i < nstreams; i++) {
            uint32_t span = (count - 1) * st[i].stride + st[i].end;
            uint32_t src = st[i].base + lo * st[i].stride;
            uint32_t avail = span;
            if (d->inline_base)
                avail = src >= d->inline_bytes ? 0
                      : (src + span > d->inline_bytes ? d->inline_bytes - src : span);
            memcpy(dst + st[i].at, mem + src, avail);
            memset(dst + st[i].at + avail, 0, span - avail + 16);
        }
        s_vb_bytes += total;
        if (dst == vbuf && !ring_put(&s_vring, vbuf, total ? total : 16, align, &vb_at)) {
            s_skipped++;
            return;
        }
    }
    if (vab && layout_bind(&layout)) {
        if (nstreams == 1)
            base_vertex = (GLint)(vb_at / st[0].stride);
        else
            for (i = 0; i < nstreams; i++)
                glBindVertexBuffer(i, s_q.map ? s_q.buf : s_vring.buf, (GLintptr)(vb_at + st[i].at),
                                   (GLsizei)st[i].stride);
    } else {
        vab = 0;
        if (s_cur_vao != s_vao)
            glBindVertexArray(s_cur_vao = s_vao);
        glBindBuffer(GL_ARRAY_BUFFER, s_ready.idx ? s_q.buf : s_vring.buf);
    }
    for (a = 0; a < 16 && !vab; a++) {
        const Nv2aHwAttr *at = &d->attr[a];
        uint32_t bytes, mode, s;
        GLint comps;
        GLenum type = GL_UNSIGNED_INT;
        if (!vsd.afmt[a][0]) {
            glDisableVertexAttribArray(a);
            continue;
        }
        attr_gl(at, &comps, &type, &bytes, &mode);
        for (s = 0; s < nstreams; s++)
            if (st[s].stride == at->stride && at->offset >= st[s].base
                    && at->offset + bytes <= st[s].base + at->stride)
                break;
        glEnableVertexAttribArray(a);
        glVertexAttribIPointer(a, comps, type, (GLsizei)at->stride,
                               (const void *)(uintptr_t)(vb_at + st[s].at + at->offset - st[s].base));
    }

    MARK(2);
    if (s_ready.idx) {
        if (!ring_put(&s_iring, s_ready.idx, nidx * 2, 4, &ib_at)) {
            s_skipped++;
            return;
        }
        idx_type = GL_UNSIGNED_SHORT;
        goto indexed;
    }
    /* Straight into the ring as 16 bits, when both can be. */
    if (count <= 0x10000u) {
        uint16_t *dst = (uint16_t *)ring_alloc(&s_iring, nidx * 2, 4, &ib_at);
        if (dst) {
            emit_tris16(d->prim, d->idx, d->idx_count, lo, dst);
            idx_type = GL_UNSIGNED_SHORT;
            goto indexed;
        }
    }
    if (ibuf_cap < nidx) {
        uint32_t *n = (uint32_t *)realloc(ibuf, (size_t)nidx * 4);
        if (!n)
            return;
        ibuf = n;
        ibuf_cap = nidx;
    }
    emit_tris(d->prim, d->idx, d->idx_count, lo, ibuf);
    /* 16-bit indices when the range allows (nearly always): half the bytes
     * into the ring, whose GPU-visible memory is the slow part to write. */
    if (count <= 0x10000u) {
        uint16_t *s16 = (uint16_t *)ibuf;
        uint32_t k;
        for (k = 0; k < nidx; k++)
            s16[k] = (uint16_t)ibuf[k];          /* in place: k * 2 <= k * 4 */
        idx_type = GL_UNSIGNED_SHORT;
        idx_bytes = 2;
    }
    if (!ring_put(&s_iring, ibuf, nidx * idx_bytes, 4, &ib_at)) {
        s_skipped++;
        return;
    }
indexed:

    MARK(3);
    /* Vertex parameters, as nv2a_d3d11.c sets them. */
    vsd.vp[0] = 2.0f / (float)w;
    vsd.vp[1] = 2.0f / (float)h;
    vsd.vp[2] = 1.0f / (((d->format >> 4) & 0xFu) == 1u ? 65535.0f : 16777215.0f);
    if (d->fog_enable) {
        vsd.fog[0] = d->fog_param[0];
        vsd.fog[1] = d->fog_param[1];
        switch (d->fog_mode) {
        case 0x2601: vsd.fog[2] = 1.0f; break;
        case 0x0804: vsd.fog[2] = 1.0f; vsd.fog[3] = 1.0f; break;
        case 0x0800: vsd.fog[2] = 2.0f; break;
        case 0x0802: vsd.fog[2] = 2.0f; vsd.fog[3] = 1.0f; break;
        case 0x0801: vsd.fog[2] = 3.0f; break;
        case 0x0803: vsd.fog[2] = 3.0f; vsd.fog[3] = 1.0f; break;
        default: break;
        }
    }
    vsd.roles[0] = d->diffuse_attr;
    vsd.roles[1] = d->tex0_attr;
    if (!d->use_vp && !vsd.afmt[d->diffuse_attr & 15][0]
            && !(d->cur_attr_set & (1u << (d->diffuse_attr & 15))))
        vsd.adef[d->diffuse_attr & 15][0] = vsd.adef[d->diffuse_attr & 15][1] =
            vsd.adef[d->diffuse_attr & 15][2] = 1.0f;
    /* Room for all three blocks first: a wrap between them would leave the
     * ranges already bound pointing into the storage it replaced. */
    ring_reserve(&s_uring, sizeof vsd + sizeof psd + sizeof d->vp->constants
                           + 3u * (uint32_t)s_ubo_align);
    /* Consecutive draws mostly share their parameters: a block equal to the
     * one bound, in storage the ring has not wrapped over, stays bound. */
    if (s_vsd_epoch != s_uring.epoch || memcmp(&vsd, &s_last_vsd, sizeof vsd) != 0) {
        if (!ring_put(&s_uring, &vsd, sizeof vsd, (uint32_t)s_ubo_align, &at)) {
            s_skipped++;
            return;
        }
        glBindBufferRange(GL_UNIFORM_BUFFER, 1, s_uring.buf, at, sizeof vsd);
        s_last_vsd = vsd;
        s_vsd_epoch = s_uring.epoch;
    }
    /* The constants only when they changed -- or the ring was replaced
     * under the range still bound. */
    if (d->use_vp && (d->vp != s_vsc_owner || d->vp->constants_gen != s_vsc_gen
                      || s_vsc_epoch != s_uring.epoch)) {
        if (!ring_put(&s_uring, d->vp->constants, sizeof d->vp->constants,
                      (uint32_t)s_ubo_align, &at)) {
            s_skipped++;
            return;
        }
        glBindBufferRange(GL_UNIFORM_BUFFER, 0, s_uring.buf, at, sizeof d->vp->constants);
        s_vsc_owner = d->vp;
        s_vsc_gen = d->vp->constants_gen;
        s_vsc_epoch = s_uring.epoch;
    }

    MARK(4);
    /* Pixel parameters and textures. */
    {
        static Nv2aHlslPsParams kept;           /* the combiner's part of it */
        static const Nv2aCombiner *kept_of;
        static uint32_t kept_gen;

        if (kept_of != d->comb || kept_gen != d->comb->gen) {
            float r;
            memset(&kept, 0, sizeof kept);
            for (i = 0; i < 8; i++) {
                unpack_argb(d->comb->factor0[i], kept.cf0[i]);
                unpack_argb(d->comb->factor1[i], kept.cf1[i]);
            }
            unpack_argb(d->comb->final_factor0, kept.ff0);
            unpack_argb(d->comb->final_factor1, kept.ff1);
            unpack_argb(d->comb->fog_color, kept.fogc);
            r = kept.fogc[2];                   /* SET_FOG_COLOR has red in the low byte */
            kept.fogc[2] = kept.fogc[0];
            kept.fogc[0] = r;
            kept_of = d->comb;
            kept_gen = d->comb->gen;
        }
        psd = kept;
    }
    psd.atest[0] = d->alpha_test;
    psd.atest[1] = d->alpha_func;
    psd.atest[2] = d->alpha_ref;
    for (i = 0; i < 4; i++) {
        const Nv2aHwTexture *t = &d->tex[i];
        GlSurface *src_rt;
        GLuint tex = 0, smp;
        uint32_t tw = 0, th = 0;
        int cube = 0;
        int norm = d3d8_format_is_swizzled(t->color) || d3d8_format_dxt_block_bytes(t->color);

        if (!t->enabled)
            continue;
        /* The same texture as this stage's last draw, nothing having moved. */
        if (!s_plain && stage[i].frame == s_frame + 1u && stage[i].gen == s_tex_gen
                && stage[i].color_va == d->color_va && !memcmp(&stage[i].t, t, sizeof *t)) {
            memcpy(psd.tsc[i], stage[i].tsc, sizeof psd.tsc[i]);
            bind_unit(stage[i].unit, stage[i].target, stage[i].tex, stage[i].smp);
            continue;
        }
        stage[i].frame = 0;
        if (t->color >= 0x2A && t->color <= 0x31) {
            /* A depth texture -- a shadow map: the depth surface drawn at
             * that address, on unit 12+i, compared in the shader (tsc.w 3);
             * with no such surface, everything passes (tsc.w 4). */
            GlSurface *z = surface_find(s_depth, t->va);
            int swz = t->color <= 0x2D;
            int d16 = t->color == 0x2C || t->color == 0x2D || t->color == 0x30 || t->color == 0x31;
            psd.tdz[i][0] = 1.0f / (d16 ? 65535.0f : 16777215.0f);
            psd.tdz[i][1] = (float)d->shadow_func;
            psd.tsc[i][2] = 0.0f;
            psd.tsc[i][3] = 4.0f;
            if (z && z->va != d->zeta_va) {
                psd.tsc[i][0] = swz ? 1.0f : 1.0f / (float)z->w;
                psd.tsc[i][1] = swz ? 1.0f : 1.0f / (float)z->h;
                psd.tsc[i][3] = 3.0f;
                bind_unit(12 + i, GL_TEXTURE_2D, z->obj, sampler_for(t, 1));
            }
            continue;
        }
        src_rt = surface_find(s_color, t->va);
        if (src_rt && src_rt->va != d->color_va && src_rt->used && s_frame - src_rt->drawn <= 1) {
            /* What the title rendered this frame or the last. */
            tex = src_rt->obj;
            tw = src_rt->w;
            th = src_rt->h;
            psd.tsc[i][0] = norm ? (float)t->width / (float)tw : 1.0f / (float)tw;
            psd.tsc[i][1] = norm ? (float)t->height / (float)th : 1.0f / (float)th;
        } else {
            tex = tex_for(t, &cube, &tw, &th);
            if (!tex)
                continue;
            psd.tsc[i][0] = norm ? 1.0f : 1.0f / (float)tw;
            psd.tsc[i][1] = norm ? 1.0f : 1.0f / (float)th;
        }
        psd.tsc[i][2] = (t->color == 0x07 || t->color == 0x1E || t->color == 0x03
                         || t->color == 0x1C || t->color == 0x05 || t->color == 0x11)
                        ? 1.0f : 0.0f;
        psd.tsc[i][3] = 1.0f;
        smp = sampler_for(t, 16);
        bind_unit(cube ? 4 + i : i, cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D, tex, smp);
        if (!(src_rt && src_rt->obj == tex)) {      /* a surface's turn may end mid-frame */
            stage[i].t = *t;
            stage[i].color_va = d->color_va;
            stage[i].frame = s_frame + 1u;
            stage[i].gen = s_tex_gen;
            stage[i].tex = tex;
            stage[i].smp = smp;
            stage[i].unit = cube ? 4 + i : i;
            stage[i].target = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
            memcpy(stage[i].tsc, psd.tsc[i], sizeof psd.tsc[i]);
        }
    }
    if (s_psd_epoch != s_uring.epoch || memcmp(&psd, &s_last_psd, sizeof psd) != 0) {
        if (!ring_put(&s_uring, &psd, sizeof psd, (uint32_t)s_ubo_align, &at)) {
            s_skipped++;
            return;
        }
        glBindBufferRange(GL_UNIFORM_BUFFER, 2, s_uring.buf, at, sizeof psd);
        s_last_psd = psd;
        s_psd_epoch = s_uring.epoch;
    }

    MARK(5);
    /* Fixed function: NV2A's values are GL's enums. */
    prog = lean_for(d, &psd, prog);
    if (s_cur_prog != prog)
        glUseProgram(s_cur_prog = prog);
    fixed_function(d);

    MARK(6);
    s_calls++;
    if (vab) {                      /* the index ring is part of the layout's object */
        glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)nidx, idx_type,
                                 (const void *)(uintptr_t)ib_at, base_vertex);
    } else {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_iring.buf);
        glDrawElements(GL_TRIANGLES, (GLsizei)nidx, idx_type, (const void *)(uintptr_t)ib_at);
    }
    MARK(7);
#undef MARK
    if (s_draw_rt)
        s_draw_rt->drawn = s_frame;
}

/* The frame read back without waiting for it: each flip starts reading its
 * frame into one of two pixel-pack buffers and shows the frame read at the
 * flip before, which the GPU has long finished. The window runs a frame
 * behind; in return the CPU never waits for the GPU here, which with a
 * synchronous glReadPixels it did every frame (about 9 ms in ML1). */
static GLuint   s_rfbo, s_pbo[2];
static uint32_t s_pbo_w[2], s_pbo_h[2];
static size_t   s_pbo_cap[2];
static GLsync   s_pbo_fence[2];
static int      s_pbo_next;

/* RECOMP_GL_SHOT=<n>: every n-th frame shown -- flipped, or a movie frame
 * between flips -- as gl_shot_<count>.ppm in the working directory. */
static void shot(const uint8_t *px, uint32_t w, uint32_t h)
{
    static int every = -1;
    static uint32_t shown;
    char path[64];
    FILE *f;
    size_t k, n = (size_t)w * h;

    if (every < 0) {
        const char *v = getenv("RECOMP_GL_SHOT");
        every = v ? atoi(v) : 0;
    }
    if (every <= 0 || ++shown % (uint32_t)every != 0)
        return;
    snprintf(path, sizeof path, "gl_shot_%05u.ppm", shown);
    if ((f = fopen(path, "wb")) == NULL)
        return;
    fprintf(f, "P6 %u %u 255\n", w, h);
    for (k = 0; k < n; k++) {
        const uint8_t *p = px + k * 4;              /* B, G, R, A */
        fputc(p[2], f);
        fputc(p[1], f);
        fputc(p[0], f);
    }
    fclose(f);
}

/* ── The video overlay (PVIDEO) ──────────────────────────────────────────
 *
 * XMV movies are not drawn: D3D's UpdateOverlay programs the NV2A's video
 * scaler, which puts a YUY2 surface over the picture (registers at
 * 0xFD008000; nv2a_d3d11.c describes them). The D3D11 path composes it on
 * the GPU; here the frame is in memory after the readback anyway, so it is
 * composed there, on the CPU: a 640x480 movie is a few milliseconds. While
 * the overlay is on and nothing flips -- a movie player updates the overlay
 * and waits for vblank without presenting -- the render thread shows the
 * last frame with the overlay over it about 60 times a second. */
typedef struct {
    uint32_t va, w, h, pitch, x, y, ow, oh, key;
    int      keyed;
    float    s0;
} GlOverlay;

static uint32_t *s_base, *s_out;          /* the last frame; it with the overlay */
static uint32_t  s_base_w = 640, s_base_h = 480;
static size_t    s_base_cap, s_out_cap;
static uint64_t  s_last_present_ns;

static uint32_t pvideo(uint32_t off)
{
    return *(const volatile uint32_t *)(guest() + 0xFD008000u + off);
}

static int overlay_read(GlOverlay *o)
{
    uint32_t phys, sin, fmt;

    if (!(pvideo(0x700) & 1u) || (pvideo(0x704) & 1u))
        return 0;
    fmt = pvideo(0x958);
    if (((fmt >> 16) & 0xFu) != 1u)            /* YUY2 is all D3D asks for */
        return 0;
    phys = (pvideo(0x900) + pvideo(0x920)) & 0x0FFFFFFFu;
    o->va = (phys >= g_xbox_contig_size && phys - g_xbox_contig_size < g_xbox_ram_top)
          ? phys - g_xbox_contig_size : 0x80000000u + phys;
    sin = pvideo(0x928);
    o->w = sin & 0xFFFFu;
    o->h = sin >> 16;
    o->s0 = (float)(pvideo(0x930) & 0xFFFFu) / 16.0f;
    o->pitch = fmt & 0x1FFFu;
    o->x = pvideo(0x948) & 0xFFFFu;
    o->y = pvideo(0x948) >> 16;
    o->ow = pvideo(0x950) & 0xFFFFu;
    o->oh = pvideo(0x950) >> 16;
    o->keyed = (fmt & 0x00100000u) != 0;
    o->key = pvideo(0xB00) & 0xFFFFFFu;
    if (!o->w || !o->h || o->w > 2048 || o->h > 2048 || !o->ow || !o->oh
            || o->pitch < o->w * 2u || !guest_ok(o->va, o->pitch * o->h))
        return 0;
    return 1;
}

static uint32_t yuv_argb(int y, int u, int v)
{
    float fy = 1.164f * (float)(y - 16), fu = (float)(u - 128), fv = (float)(v - 128);
    float r = fy + 1.596f * fv, g = fy - 0.391f * fu - 0.813f * fv, b = fy + 2.018f * fu;
    uint32_t R = r < 0 ? 0 : r > 255 ? 255 : (uint32_t)(r + 0.5f);
    uint32_t G = g < 0 ? 0 : g > 255 ? 255 : (uint32_t)(g + 0.5f);
    uint32_t B = b < 0 ? 0 : b > 255 ? 255 : (uint32_t)(b + 0.5f);
    return 0xFF000000u | (R << 16) | (G << 8) | B;
}

/* The overlay into px (w x h), nearest sample, as the shader in
 * nv2a_d3d11.c maps it: destination in frame pixels (the guest's, times
 * the render scale), source from s0. */
static void overlay_compose(const GlOverlay *o, uint32_t *px, uint32_t w, uint32_t h)
{
    const uint8_t *src = guest() + o->va;
    const uint32_t ox = gpu_px(o->x), oy = gpu_px(o->y), ow = gpu_px(o->ow), oh = gpu_px(o->oh);
    const XboxOverlaySource *rep = g_xbox_overlay_source;
    uint32_t dy, dx;

    /* The project's picture (g_xbox_overlay_source), when it has one for
     * this frame: the whole of it into the destination rectangle, with the
     * colour key, as nv2a_d3d11.c draws it. Nearest sample: a movie copy is
     * larger than the rectangle, so this is a downscale. */
    if (rep) {
        uint32_t rw = 0, rh = 0, rp = 0;
        const uint8_t *rpx = (const uint8_t *)rep->acquire(&rw, &rh, &rp);
        if (rpx) {
            static uint32_t said_w, said_h;
            if (rw && rh && rw <= 8192 && rh <= 8192 && rp >= rw * 4u) {
                if (said_w != rw || said_h != rh) {
                    fprintf(stderr, "  [GL] video overlay: the project's picture, %ux%u\n", rw, rh);
                    said_w = rw;
                    said_h = rh;
                }
                for (dy = 0; dy < oh && oy + dy < h; dy++) {
                    uint32_t sy = (uint32_t)(((uint64_t)dy * rh + rh / 2) / oh);
                    const uint32_t *row = (const uint32_t *)(rpx + (size_t)(sy < rh ? sy : rh - 1) * rp);
                    uint32_t *out = px + (size_t)(oy + dy) * w;
                    for (dx = 0; dx < ow && ox + dx < w; dx++) {
                        uint32_t sx = (uint32_t)(((uint64_t)dx * rw + rw / 2) / ow);
                        if (o->keyed && (out[ox + dx] & 0xFFFFFFu) != o->key)
                            continue;
                        out[ox + dx] = 0xFF000000u | row[sx < rw ? sx : rw - 1];
                    }
                }
            }
            rep->release();
            return;
        }
    }
    float sx_step = ((float)o->w - o->s0) / (float)ow;
    float sy_step = (float)o->h / (float)oh;

    for (dy = 0; dy < oh && oy + dy < h; dy++) {
        uint32_t sy = (uint32_t)(((float)dy + 0.5f) * sy_step);
        const uint8_t *row = src + (size_t)(sy < o->h ? sy : o->h - 1) * o->pitch;
        uint32_t *out = px + (size_t)(oy + dy) * w;
        for (dx = 0; dx < ow && ox + dx < w; dx++) {
            float fx = o->s0 + ((float)dx + 0.5f) * sx_step;
            uint32_t sxp = (uint32_t)fx, pair = sxp / 2;
            const uint8_t *q;
            if (sxp >= o->w)
                sxp = o->w - 1, pair = sxp / 2;
            if (o->keyed && (out[ox + dx] & 0xFFFFFFu) != o->key)
                continue;
            q = row + (size_t)pair * 4;           /* Y0 U Y1 V */
            out[ox + dx] = yuv_argb((sxp & 1) ? q[2] : q[0], q[1], q[3]);
        }
    }
}

static int keep(uint32_t **buf, size_t *cap, size_t n)
{
    if (*cap >= n)
        return 1;
    {
        uint32_t *b = (uint32_t *)realloc(*buf, n * 4);
        if (!b)
            return 0;
        *buf = b;
        *cap = n;
    }
    return 1;
}

static void one_window_present_px(const uint8_t *px, uint32_t w, uint32_t h);

/* A finished BGRA frame to the screen: the presenter's window, or in
 * one-window mode the GL window itself. */
static void show_px(const uint8_t *px, uint32_t w, uint32_t h)
{
    if (s_one_window)
        one_window_present_px(px, w, h);
    else
        xbox_FramebufferWindowPresentArgb(px, w, h, w * 4);
}

/* Present a frame, with the overlay over it if it is on. */
static void present(const uint8_t *px, uint32_t w, uint32_t h)
{
    GlOverlay o;

    s_last_present_ns = now_ns();
    if (!overlay_read(&o)) {
        show_px(px, w, h);
        shot(px, w, h);
        return;
    }
    /* Keep the frame as it was, for the ticks between flips. */
    if (!keep(&s_base, &s_base_cap, (size_t)w * h) || !keep(&s_out, &s_out_cap, (size_t)w * h))
        return;
    if ((const uint8_t *)s_base != px)
        memcpy(s_base, px, (size_t)w * h * 4);
    s_base_w = w;
    s_base_h = h;
    memcpy(s_out, s_base, (size_t)w * h * 4);
    overlay_compose(&o, s_out, w, h);
    show_px((const uint8_t *)s_out, w, h);
    shot((const uint8_t *)s_out, w, h);
}

/* From the render thread's idle loop: a movie playing over no flips. */
static void overlay_tick(void)
{
    GlOverlay o;

    if (now_ns() - s_last_present_ns < 16000000ull || !overlay_read(&o))
        return;
    if (!s_base) {                    /* nothing flipped yet: black, big enough */
        if (s_base_w < gpu_px(640))
            s_base_w = gpu_px(640), s_base_h = gpu_px(480);
        if (gpu_px(o.x + o.ow) > s_base_w)
            s_base_w = gpu_px(o.x + o.ow);
        if (gpu_px(o.y + o.oh) > s_base_h)
            s_base_h = gpu_px(o.y + o.oh);
        if (!keep(&s_base, &s_base_cap, (size_t)s_base_w * s_base_h))
            return;
        memset(s_base, 0, (size_t)s_base_w * s_base_h * 4);
    }
    present((const uint8_t *)s_base, s_base_w, s_base_h);
}

/* The on-screen controls (src/input/touch_input.h) over the window: every
 * shape is a round-ended line, its edge worked out in the pixel shader, so
 * they are sharp at any size. The title's state it changes is either set
 * again by each draw (program, blend, depth, stencil) or put back here. */
#define TOUCH_BATCH 48
static void touch_draw(int ww, int wh)
{
    static const char *vs =
        "uniform vec4 s[144]; uniform vec2 view;\n"
        "flat out vec4 line; flat out vec4 size; flat out vec4 col; out vec2 at;\n"
        "void main() {\n"
        "  line = s[gl_InstanceID * 3]; size = s[gl_InstanceID * 3 + 1]; col = s[gl_InstanceID * 3 + 2];\n"
        "  vec2 lo = min(line.xy, line.zw) - size.x - 1.5, hi = max(line.xy, line.zw) + size.x + 1.5;\n"
        "  at = mix(lo, hi, vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)));\n"
        "  gl_Position = vec4(at.x / view.x * 2.0 - 1.0, 1.0 - at.y / view.y * 2.0, 0.0, 1.0);\n"
        "}\n";
    static const char *fs =
        "flat in vec4 line; flat in vec4 size; flat in vec4 col; in vec2 at; out vec4 o;\n"
        "void main() {\n"
        "  vec2 d = line.zw - line.xy, p = at - line.xy;\n"
        "  float n = dot(d, d), t = n > 0.0 ? clamp(dot(p, d) / n, 0.0, 1.0) : 0.0;\n"
        "  float r = length(p - d * t), a = clamp(size.x - r + 0.5, 0.0, 1.0);\n"
        "  if (size.y > 0.0) a *= clamp(r - size.y + 0.5, 0.0, 1.0);\n"
        "  o = vec4(col.rgb, col.a * a);\n"
        "}\n";
    static GLuint prog, vao;
    static GLint u_s, u_view;
    static int state;                       /* 0 not made, 1 made, -1 failed */
    XboxTouchShape shapes[XBOX_TOUCH_MAX_SHAPES];
    int n, i, k;

    xbox_TouchSetView(ww, wh);
    if (state < 0 || (n = xbox_TouchShapes(shapes, XBOX_TOUCH_MAX_SHAPES)) == 0)
        return;
    if (!state) {
        const char *head = s_es ? "#version 320 es\nprecision highp float;\nprecision highp int;\n"
                                : "#version 330 core\n";
        char *src = (char *)malloc(4096);
        GLuint v = 0, f = 0;
        GLint ok = 0;
        if (src) {
            snprintf(src, 4096, "%s%s", head, vs);
            v = compile(GL_VERTEX_SHADER, src, strlen(src));
            snprintf(src, 4096, "%s%s", head, fs);
            f = compile(GL_FRAGMENT_SHADER, src, strlen(src));
        }
        free(src);
        if (v && f) {
            prog = glCreateProgram();
            glAttachShader(prog, v);
            glAttachShader(prog, f);
            glLinkProgram(prog);
            glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        }
        if (v) glDeleteShader(v);
        if (f) glDeleteShader(f);
        state = ok ? 1 : -1;
        if (!ok) {
            fprintf(stderr, "  [GL] on-screen controls: the shader failed to build, not drawn\n");
            return;
        }
        u_s = glGetUniformLocation(prog, "s");
        u_view = glGetUniformLocation(prog, "view");
        glGenVertexArrays(1, &vao);
    }
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(prog);
    glUniform2f(u_view, (float)ww, (float)wh);
    glBindVertexArray(vao);
    for (i = 0; i < n; i += TOUCH_BATCH) {
        float v[TOUCH_BATCH * 12];
        int m = n - i < TOUCH_BATCH ? n - i : TOUCH_BATCH;
        for (k = 0; k < m; k++) {
            const XboxTouchShape *t = &shapes[i + k];
            float *o = &v[k * 12];
            o[0] = t->x0; o[1] = t->y0; o[2] = t->x1; o[3] = t->y1;
            o[4] = t->radius; o[5] = t->inner; o[6] = o[7] = 0;
            o[8] = t->r; o[9] = t->g; o[10] = t->b; o[11] = t->a;
        }
        glUniform4fv(u_s, m * 3, v);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, m);
    }
    glBindVertexArray(s_vao);
    glUseProgram(0);
}

/* One-window mode: a finished frame (texture tex, sw x sh) onto the window,
 * letterboxed to its shape and flipped (row 0 of a surface is the top, GL's
 * window origin is the bottom), then swapped. Scissor and colour mask are the
 * title's draw state, so they are put back. */
static void one_window_blit(GLuint tex, GLint sw, GLint sh)
{
    int ww = 0, wh = 0;
    GLint dw, dh, dx, dy;
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST), cm[4];

    if (!s_rfbo) {
        glGenFramebuffers(1, &s_rfbo);
        glGenBuffers(2, s_pbo);
    }

#if defined(__ANDROID__)
    if (!window_begin())
        return;
#endif
    SDL_GL_GetDrawableSize(s_win, &ww, &wh);
    if (ww <= 0 || wh <= 0 || sw <= 0 || sh <= 0) {
#if defined(__ANDROID__)
        egl_bind((EGLContext)s_ctx);
#endif
        return;
    }
    {   /* A wide screen (RECOMP_ASPECT, kernel.h): a 16:9 frame drawn with a
         * wider projection is shown at that shape. */
        extern double xbox_AspectRatio(double window_aspect);
        double a = xbox_AspectRatio((double)ww / (double)wh);
        GLint shape_w = (a > 0 && (int64_t)sw * 9 > (int64_t)sh * 15 && (int64_t)sw * 9 < (int64_t)sh * 17)
                      ? (GLint)((double)sh * a) : sw;
        if ((int64_t)ww * sh > (int64_t)wh * shape_w) {   /* window wider: pillarbox */
            dh = wh;
            dw = (GLint)((int64_t)wh * shape_w / sh);
        } else {
            dw = ww;
            dh = (GLint)((int64_t)ww * sh / shape_w);
        }
    }
    dx = (ww - dw) / 2;
    dy = (wh - dh) / 2;
    glGetBooleanv(GL_COLOR_WRITEMASK, cm);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_rfbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glViewport(0, 0, ww, wh);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBlitFramebuffer(0, 0, sw, sh, dx, dy + dh, dx + dw, dy, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    touch_draw(ww, wh);
    {   /* RECOMP_GL_WINSHOT=<flip>: the window's own pixels at that flip, as
         * gl_winshot.ppm (bottom row first, as GL reads them), to check
         * this path without a screen grab. */
        static long at = -2;
        static unsigned long n;
        if (at == -2) {
            const char *v = getenv("RECOMP_GL_WINSHOT");
            at = v ? atol(v) : -1;
        }
        if (at > 0 && ++n == (unsigned long)at) {
            uint8_t *px = (uint8_t *)malloc((size_t)ww * wh * 4);
            FILE *f = px ? fopen("gl_winshot.ppm", "wb") : NULL;
            if (f) {
                int y, x;
                glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                glReadPixels(0, 0, ww, wh, GL_RGBA, GL_UNSIGNED_BYTE, px);
                fprintf(f, "P6\n%d %d\n255\n", ww, wh);
                for (y = wh - 1; y >= 0; y--)
                    for (x = 0; x < ww; x++)
                        fwrite(px + ((size_t)y * ww + x) * 4, 1, 3, f);
                fclose(f);
            }
            free(px);
        }
    }
#if defined(__ANDROID__)
    window_end();
#else
    SDL_GL_SwapWindow(s_win);
#endif
    glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
    glColorMask(cm[0], cm[1], cm[2], cm[3]);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
    s_vp_w = s_vp_h = 0;            /* bind_targets sets the viewport again */
    forget_state();
}

/* Wide screens (RECOMP_ASPECT): the project keeps the title's 2D at 16:9
 * proportions in the middle, so a screen drawn only by 2D (a menu over a
 * full-screen picture) may not reach the sides, and what the surface held
 * there frames ago would show. Clear the strips outside the middle 16:9 when
 * the title first draws into a surface that has been shown; 3D covers them
 * anyway. Not at the present itself: a loading screen is drawn once and shown
 * many times, and would lose its sides. RECOMP_ASPECT_BARS=0 keeps them.
 * (nv2a_d3d11.c does the same.) */
static void clear_wide_bars(GlSurface *e)
{
    extern double xbox_AspectRatio(double window_aspect);
    static int bars = -1;
    GLint sw = (GLint)gpu_px(e->w), sh = (GLint)gpu_px(e->h);
    GLint side, box[4];
    GLboolean scissor, cm[4];
    double a;

    e->bars_due = 0;
    if ((int64_t)sw * 9 <= (int64_t)sh * 15 || (int64_t)sw * 9 >= (int64_t)sh * 17)
        return;
    if (bars < 0) {
        const char *v = getenv("RECOMP_ASPECT_BARS");
        bars = !(v && *v == '0');
    }
    a = xbox_AspectRatio(0);
    if (!bars || a <= 0)
        return;
    side = (GLint)((double)sw * (1.0 - (16.0 / 9.0) / a) * 0.5);
    if (side <= 0)
        return;
    scissor = glIsEnabled(GL_SCISSOR_TEST);
    glGetIntegerv(GL_SCISSOR_BOX, box);
    glGetBooleanv(GL_COLOR_WRITEMASK, cm);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_rfbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, e->obj, 0);
    glEnable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glScissor(0, 0, side, sh);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(sw - side, 0, side, sh);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(box[0], box[1], box[2], box[3]);
    if (!scissor)
        glDisable(GL_SCISSOR_TEST);
    glColorMask(cm[0], cm[1], cm[2], cm[3]);
    glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
}

static void one_window_present(const GlSurface *e)
{
    one_window_blit(e->obj, (GLint)gpu_px(e->w), (GLint)gpu_px(e->h));
}

/* One-window mode: a frame composed on the CPU (BGRA, the video overlay over
 * the last flip) uploaded to a texture of its own and drawn like a flip.
 * Plain RGBA upload with the bytes swapped here: ES has no BGRA upload
 * without an extension, and a blit ignores texture swizzles. */
static void one_window_present_px(const uint8_t *px, uint32_t w, uint32_t h)
{
    static GLuint tex;
    static uint32_t tw, th;
    static uint8_t *rgba;
    static size_t cap;
    size_t i, n = (size_t)w * h * 4;
    GLint prev_tex = 0, prev_align = 4, prev_unpack = 0;

    if (!w || !h)
        return;
    if (cap < n) {
        uint8_t *b = (uint8_t *)realloc(rgba, n);
        if (!b)
            return;
        rgba = b;
        cap = n;
    }
    for (i = 0; i < n; i += 4) {
        rgba[i] = px[i + 2];
        rgba[i + 1] = px[i + 1];
        rgba[i + 2] = px[i];
        rgba[i + 3] = 0xFF;
    }
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex);
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prev_align);
    glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &prev_unpack);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (!tex)
        glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    if (tw != w || th != h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        tw = w;
        th = h;
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)w, (GLsizei)h,
                        GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    }
    glBindTexture(GL_TEXTURE_2D, (GLuint)prev_tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, prev_align);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, (GLuint)prev_unpack);
    one_window_blit(tex, (GLint)w, (GLint)h);
}

static void flip_impl(uint32_t color_va)
{
    GlSurface *e;
    size_t need;
    uint32_t sw, sh;
    int k, j;

    if (!on_thread())
        return;
    s_flips++;
    s_frame++;
    if (!(e = surface_find(s_color, color_va)))
        return;
    if (!s_rfbo) {
        glGenFramebuffers(1, &s_rfbo);
        glGenBuffers(2, s_pbo);
    }
    if (s_one_window) {
        static int shots = -1;
        GlOverlay o;
        /* With the video overlay on, the frame goes the two-window way:
         * read back, composed with the overlay, then uploaded and drawn
         * (present -> show_px). */
        if (!overlay_read(&o)) {
            one_window_present(e);
            if (shots < 0) {
                const char *v = getenv("RECOMP_GL_SHOT");
                shots = v && atoi(v) > 0;
            }
            if (!shots) {
                e->bars_due = 1;
                return;        /* else read back too, for RECOMP_GL_SHOT */
            }
        }
    }

    /* Start this frame's read. */
    k = s_pbo_next;
    s_pbo_next ^= 1;
    sw = gpu_px(e->w);
    sh = gpu_px(e->h);
    need = (size_t)sw * sh * 4;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, s_pbo[k]);
    if (s_pbo_cap[k] < need) {
        glBufferData(GL_PIXEL_PACK_BUFFER, (GLsizeiptr)need, NULL, GL_STREAM_READ);
        s_pbo_cap[k] = need;
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_rfbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, e->obj, 0);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, (GLsizei)sw, (GLsizei)sh, GL_RGBA8_FMT, GL_RGBA8_TYPE, NULL);
    if (s_pbo_fence[k])
        glDeleteSync(s_pbo_fence[k]);
    s_pbo_fence[k] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    s_pbo_w[k] = sw;
    s_pbo_h[k] = sh;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_fbo);
    e->bars_due = 1;

    /* Show the one started at the last flip. */
    j = k ^ 1;
    if (s_pbo_fence[j]) {
        const uint8_t *px;
        glClientWaitSync(s_pbo_fence[j], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
        glDeleteSync(s_pbo_fence[j]);
        s_pbo_fence[j] = 0;
        glBindBuffer(GL_PIXEL_PACK_BUFFER, s_pbo[j]);
        px = (const uint8_t *)glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0,
                                               (GLsizeiptr)s_pbo_w[j] * s_pbo_h[j] * 4,
                                               GL_MAP_READ_BIT);
        if (px && s_es) {
            /* ES read it back as RGBA bytes; the window takes BGRA. */
            static uint8_t *bgra;
            static size_t bgra_cap;
            size_t i, n = (size_t)s_pbo_w[j] * s_pbo_h[j] * 4;
            if (bgra_cap < n) {
                free(bgra);
                bgra = (uint8_t *)malloc(n);
                bgra_cap = bgra ? n : 0;
            }
            if (bgra) {
                for (i = 0; i < n; i += 4) {
                    bgra[i] = px[i + 2]; bgra[i + 1] = px[i + 1];
                    bgra[i + 2] = px[i]; bgra[i + 3] = px[i + 3];
                }
                present(bgra, s_pbo_w[j], s_pbo_h[j]);
            }
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        } else if (px) {
            present(px, s_pbo_w[j], s_pbo_h[j]);
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        }
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
}

static void do_draw(const Nv2aHwDraw *d)
{
    uint64_t t0 = now_ns();
    draw_impl(d);
    s_ns_draw += now_ns() - t0;
}

/* What the GPU spent on each frame, flip to flip (RECOMP_GL_PROFILE=1, and
 * the lean shaders' "compare"): a timer query a frame, read some frames
 * later. [1] is the frames "compare" drew with the general programs. */
#define GPU_QUERIES 8
#ifndef GL_TIME_ELAPSED                 /* ES: GL_EXT_disjoint_timer_query's, */
#define GL_TIME_ELAPSED 0x88BF          /* the same number and calls */
#endif
static uint64_t s_gpu_ns[2], s_gpu_frames[2], s_gpu_cpu[2];

static void gpu_time(void)
{
    static GLuint q[GPU_QUERIES];
    static int state, kind[GPU_QUERIES];
    static uint64_t n, cpu_at, cpu[GPU_QUERIES];
    static uint64_t t_switch;
    /* An extension's function on ES, so not in its headers. */
    static void (*result64)(GLuint, GLenum, uint64_t *);
    int k;

    if (!state) {
        state = (s_lean_compare || getenv("RECOMP_GL_PROFILE"))
                && (s_es ? epoxy_has_gl_extension("GL_EXT_disjoint_timer_query")
                         : epoxy_gl_version() >= 33) ? 1 : -1;
        result64 = (void (*)(GLuint, GLenum, uint64_t *))
            SDL_GL_GetProcAddress(s_es ? "glGetQueryObjectui64vEXT" : "glGetQueryObjectui64v");
        if (!result64)
            state = -1;
        if (state == 1)
            glGenQueries(GPU_QUERIES, q);
    }
    if (state < 0)
        return;
    if (n) {
        glEndQuery(GL_TIME_ELAPSED);
        cpu[(n - 1) % GPU_QUERIES] = s_ns_draw - cpu_at;
    }
    cpu_at = s_ns_draw;
    if (s_lean_compare && now_ns() - t_switch > 500000000ull) {
        t_switch = now_ns();
        s_lean_rest = !s_lean_rest;
    }
    k = (int)(n % GPU_QUERIES);
    if (n >= GPU_QUERIES) {
        GLuint ready = 0;
        glGetQueryObjectuiv(q[k], GL_QUERY_RESULT_AVAILABLE, &ready);
        if (ready) {
            uint64_t ns = 0;
            result64(q[k], GL_QUERY_RESULT, &ns);
            s_gpu_ns[kind[k]] += ns;
            s_gpu_cpu[kind[k]] += cpu[k];
            s_gpu_frames[kind[k]]++;
        }
    }
    kind[k] = s_lean_rest;
    glBeginQuery(GL_TIME_ELAPSED, q[k]);
    n++;
}

static void do_flip(uint32_t color_va)
{
    uint64_t t0 = now_ns();
    flip_impl(color_va);
    forget_state();
    s_ns_flip += now_ns() - t0;
    gpu_time();
}

/* ── The render thread ───────────────────────────────────────────────────
 *
 * nv2a_d3d11.c's design, for the same reason: with GL on the executor's
 * thread, every millisecond of driver work was the title's too (ML1: about
 * 11 ms of executor work and 13 of GL a frame, one after the other). So the
 * executor only snapshots a draw -- its description, the indices rebased to
 * zero and the vertex bytes it reads out of guest memory -- into a packet
 * on a ring, and this thread, which owns the context, does the GL work from
 * the packets. Vertex-program and combiner state travel as packets of their
 * own, sent when their change counters move. Textures are read from guest
 * memory when the draw is replayed, as on D3D11.
 *
 * RECOMP_GPU_THREAD=0 does the GL work on the executor's thread. */

enum { PKT_WRAP = 1, PKT_DRAW, PKT_CLEAR, PKT_FLIP, PKT_VP_PROG, PKT_VP_CONST, PKT_COMB,
       PKT_ZPASS, PKT_REPORT };

typedef struct { uint32_t type, bytes; } PktHdr;        /* bytes includes this */

typedef struct {
    PktHdr     h;
    Nv2aHwDraw d;
    float      cur[16][4];
    uint32_t   nidx, blob_bytes, count;     /* count: the largest index + 1 */
    uint32_t   tris16;                      /* the indices: a triangle list of uint16_t */
    uint32_t   placed, vb_part, vb_at;      /* the vertices are in s_q, there */
    /* the indices (uint32_t unless tris16); then, 16-aligned, the vertices
     * unless they are placed (with RECOMP_GL_REPLAY: also when they are) */
} PktDraw;

typedef struct { PktHdr h; Nv2aHwDraw d; uint32_t flags, color, zclear; } PktClear;
typedef struct { PktHdr h; uint32_t color_va; } PktFlip;
typedef struct {
    PktHdr   h;
    uint32_t program_start, program_gen, execution_mode;
    uint32_t program[NV2A_VP_SLOTS][4];
} PktVpProg;
typedef struct {
    PktHdr   h;
    uint32_t constants_gen;
    float    constants[NV2A_VP_CONSTANTS][4];
} PktVpConst;
typedef struct { PktHdr h; Nv2aCombiner comb; } PktComb;
typedef struct { PktHdr h; uint32_t a; } PktVis;   /* ZPASS: enable; REPORT: slot */

/* 64 MB for vertices in the packets, 16 with the vertices in s_q. */
#define CMD_RING_MOST (64u << 20)
static uint32_t        s_cmd_bytes = CMD_RING_MOST;
static uint64_t        s_cmd_head, s_cmd_tail;    /* bytes ever written / read */
static int             s_consumer_idle, s_threaded;
static pthread_mutex_t s_cmd_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_cmd_wake = PTHREAD_COND_INITIALIZER;
static uint32_t        s_flips_queued, s_flips_done;
static void            pace_display(void);
static void            vis_poll(void);
static int             s_vis_pending;
static void            do_zpass(int on);
static void            do_get_report(uint32_t va);
typedef struct VisQuery VisQuery;
static VisQuery       *s_vis_open, *s_vis_last;
static Nv2aVpState     s_rvp;                     /* render-side copies */
static Nv2aCombiner    s_rcomb;

static uint32_t align16(uint32_t n)
{
    return (n + 15u) & ~15u;
}

static void cmd_wake(void)
{
    pthread_mutex_lock(&s_cmd_lock);
    pthread_cond_signal(&s_cmd_wake);
    pthread_mutex_unlock(&s_cmd_lock);
}

static uint8_t *cmd_reserve(uint32_t bytes)
{
    for (;;) {
        uint64_t head = __atomic_load_n(&s_cmd_head, __ATOMIC_RELAXED);
        uint64_t tail = __atomic_load_n(&s_cmd_tail, __ATOMIC_ACQUIRE);
        uint32_t pos = (uint32_t)(head % s_cmd_bytes), need = bytes;

        if (pos + bytes > s_cmd_bytes)
            need += s_cmd_bytes - pos;        /* the wrap, then the packet */
        if ((uint64_t)s_cmd_bytes - (head - tail) >= need) {
            if (pos + bytes > s_cmd_bytes) {
                if (s_cmd_bytes - pos >= sizeof(PktHdr)) {
                    PktHdr *w = (PktHdr *)(s_cmd + pos);
                    w->type = PKT_WRAP;
                    w->bytes = s_cmd_bytes - pos;
                }
                __atomic_store_n(&s_cmd_head, head + (s_cmd_bytes - pos), __ATOMIC_RELEASE);
                continue;
            }
            return s_cmd + pos;
        }
        cmd_wake();                              /* full: make sure it drains */
        sched_yield();
    }
}

static void cmd_commit(uint32_t bytes)
{
    __atomic_store_n(&s_cmd_head, s_cmd_head + bytes, __ATOMIC_RELEASE);
    if (__atomic_load_n(&s_consumer_idle, __ATOMIC_ACQUIRE))
        cmd_wake();
}

static void send_state(const Nv2aHwDraw *d)
{
    static const Nv2aVpState *vp_owner;
    static uint32_t prog_gen = 0xFFFFFFFFu, prog_start = 0xFFFFFFFFu, const_gen = 0xFFFFFFFFu;
    static const Nv2aCombiner *comb_owner;
    static uint32_t comb_gen = 0xFFFFFFFFu;

    if (d->vp && (d->vp != vp_owner || d->vp->program_gen != prog_gen
                  || d->vp->program_start != prog_start)) {
        PktVpProg *p = (PktVpProg *)cmd_reserve(align16(sizeof *p));
        p->h.type = PKT_VP_PROG;
        p->h.bytes = align16(sizeof *p);
        p->program_start = d->vp->program_start;
        p->program_gen = d->vp->program_gen;
        p->execution_mode = d->vp->execution_mode;
        memcpy(p->program, d->vp->program, sizeof p->program);
        cmd_commit(p->h.bytes);
        prog_gen = d->vp->program_gen;
        prog_start = d->vp->program_start;
    }
    if (d->vp && (d->vp != vp_owner || d->vp->constants_gen != const_gen)) {
        PktVpConst *p = (PktVpConst *)cmd_reserve(align16(sizeof *p));
        p->h.type = PKT_VP_CONST;
        p->h.bytes = align16(sizeof *p);
        p->constants_gen = d->vp->constants_gen;
        memcpy(p->constants, d->vp->constants, sizeof p->constants);
        cmd_commit(p->h.bytes);
        const_gen = d->vp->constants_gen;
    }
    vp_owner = d->vp;
    if (d->comb && (d->comb != comb_owner || d->comb->gen != comb_gen)) {
        PktComb *p = (PktComb *)cmd_reserve(align16(sizeof *p));
        p->h.type = PKT_COMB;
        p->h.bytes = align16(sizeof *p);
        p->comb = *d->comb;
        cmd_commit(p->h.bytes);
        comb_owner = d->comb;
        comb_gen = d->comb->gen;
    }
}

/* n bytes for the vertices of one draw, at a multiple of align. */
static uint8_t *q_alloc(uint32_t n, uint32_t align, uint32_t *part, uint32_t *at)
{
    uint32_t start = s_q.part % Q_PARTS * Q_PART_BYTES;
    uint32_t p = (start + s_q.pos + align - 1) / align * align;

    if (p + n > start + Q_PART_BYTES) {
        s_q.part++;
        start = s_q.part % Q_PARTS * Q_PART_BYTES;
        p = (start + align - 1) / align * align;
        while (s_q.part - __atomic_load_n(&s_q.freed, __ATOMIC_ACQUIRE) >= Q_PARTS) {
            struct timespec ts = { 0, 200000 };
            cmd_wake();                          /* an idle render thread looks at the fences */
            nanosleep(&ts, NULL);
        }
    }
    s_q.pos = p + n - start;
    *part = s_q.part;
    *at = p;
    return s_q.map + p;
}

/* The render thread's side: a draw from this part is next. */
static void batch_flush(void);
static int  s_recording;
static void q_poll(void)
{
    /* A frame that will be replayed is still needed. */
    while (!s_recording && s_q.freed != s_q.reading) {
        GLsync *f = &s_q.fence[s_q.freed % Q_PARTS];
        if (*f) {
            GLenum r = glClientWaitSync(*f, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
            if (r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED)
                return;
            glDeleteSync(*f);
            *f = 0;
        }
        __atomic_store_n(&s_q.freed, s_q.freed + 1, __ATOMIC_RELEASE);
    }
}

static void q_reading(uint32_t part)
{
    if ((int32_t)(part - s_q.reading) <= 0)      /* this one, or a replay */
        return;
    batch_flush();
    for (; s_q.reading != part; s_q.reading++)
        s_q.fence[s_q.reading % Q_PARTS] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    q_poll();
}

/* Snapshot a draw: which bytes of which streams it reads, copied, with the
 * indices rebased so the copy starts at index 0. */
static void queue_draw(const Nv2aHwDraw *d)
{
    const uint8_t *mem = d->inline_base ? d->inline_base : guest();
    struct { uint32_t base, stride, end; } st[16];
    uint32_t stream_of[16], nstreams = 0, lo = 0xFFFFFFFFu, hi = 0, i, a, count;
    uint32_t blob = 0, blob_off[16], span[16], src[16], total, idx_bytes, nidx;
    static int keep = -1;                        /* a replay needs the vertices again */
    int placed, tris16;
    PktDraw *p;
    uint8_t *vb;

    if (keep < 0)
        keep = getenv("RECOMP_GL_REPLAY") != NULL;
    if (d->idx_count < 3 || !(nidx = tri_indices(d->prim, d->idx_count)))
        return;
    for (i = 0; i < d->idx_count; i++) {
        if (d->idx[i] < lo) lo = d->idx[i];
        if (d->idx[i] > hi) hi = d->idx[i];
    }
    count = hi - lo + 1;
    if (count > (1u << 20)) {
        s_skipped++;
        return;
    }
    for (a = 0; a < 16; a++) {
        const Nv2aHwAttr *at = &d->attr[a];
        uint32_t bytes = 0, mode = 0, s;
        GLint comps = 0;
        GLenum type;

        stream_of[a] = 0xFFFFFFFFu;
        if (!at->size || !at->stride || (!d->inline_base && !at->offset))
            continue;
        attr_gl(at, &comps, &type, &bytes, &mode);
        if (!comps || (at->stride % 4) || (at->offset % 4))
            continue;
        for (s = 0; s < nstreams; s++)
            if (st[s].stride == at->stride && at->offset >= st[s].base
                    && at->offset + bytes <= st[s].base + at->stride)
                break;
        if (s == nstreams) {
            st[s].base = at->offset;
            st[s].stride = at->stride;
            st[s].end = 0;
            nstreams++;
        }
        if (at->offset - st[s].base + bytes > st[s].end)
            st[s].end = at->offset - st[s].base + bytes;
        stream_of[a] = s;
    }
    for (i = 0; i < nstreams; i++) {
        span[i] = (count - 1) * st[i].stride + st[i].end;
        src[i] = st[i].base + lo * st[i].stride;
        if (d->inline_base && src[i] + span[i] > d->inline_bytes)
            span[i] = src[i] >= d->inline_bytes ? 0 : d->inline_bytes - src[i];
        if (!d->inline_base && !guest_ok(src[i], span[i])) {
            s_skipped++;
            return;
        }
        blob_off[i] = blob;
        blob += align16(span[i] + 16);           /* the draw path reads a little past */
    }
    placed = s_q.map && blob && blob <= Q_PART_BYTES / 2 && count <= 0x10000u;
    tris16 = placed;
    idx_bytes = tris16 ? nidx * 2 : d->idx_count * 4;
    total = align16(sizeof(PktDraw) + idx_bytes) + (placed && !keep ? 0 : blob);
    if (total > s_cmd_bytes / 4) {
        s_skipped++;
        return;
    }
    send_state(d);

    p = (PktDraw *)cmd_reserve(total);
    p->h.type = PKT_DRAW;
    p->h.bytes = total;
    p->d = *d;
    p->nidx = d->idx_count;
    p->blob_bytes = blob;
    p->count = count;
    p->tris16 = (uint32_t)tris16;
    p->placed = (uint32_t)placed;
    if (d->cur_attr)
        memcpy(p->cur, d->cur_attr, sizeof p->cur);
    if (tris16) {
        emit_tris16(d->prim, d->idx, d->idx_count, lo, (uint16_t *)(p + 1));
        p->d.prim = 5;
        p->nidx = nidx;
    } else {
        uint32_t *idx = (uint32_t *)(p + 1);
        for (i = 0; i < d->idx_count; i++)
            idx[i] = d->idx[i] - lo;
    }
    for (a = 0; a < 2; a++) {
        if (a == 0 && placed)                    /* one stream: base_vertex reaches it */
            vb = q_alloc(blob, nstreams == 1 ? st[0].stride : 16, &p->vb_part, &p->vb_at);
        else if (a == 1 && (!placed || keep))
            vb = (uint8_t *)p + align16(sizeof(PktDraw) + idx_bytes);
        else
            continue;
        for (i = 0; i < nstreams; i++) {
            memcpy(vb + blob_off[i], mem + src[i], span[i]);
            memset(vb + blob_off[i] + span[i], 0, 16);
        }
    }
    /* Every attribute now lives in the blob; the rest are absent. */
    for (a = 0; a < 16; a++) {
        if (stream_of[a] == 0xFFFFFFFFu) {
            p->d.attr[a].size = 0;
            continue;
        }
        p->d.attr[a].offset = blob_off[stream_of[a]] + (d->attr[a].offset - st[stream_of[a]].base);
    }
    p->d.inline_bytes = blob;
    p->d.cur_attr = d->cur_attr ? p->cur : NULL;
    cmd_commit(total);
}

static int  s_init_done, s_init_ok;

/* RECOMP_GL_REPLAY=<flip>[,<flip>...]: the frame that ends with that flip is
 * drawn again from its packets, in turns as usual and with every GL call sent
 * for every draw ("plain"), and the two compared: the pixels, the CPU's time
 * to submit it and the time until the GPU is done. One frame, one process, so
 * the numbers are comparable where two rides are not. */
static uint8_t     *s_rec;
static size_t       s_rec_n, s_rec_cap;
static Nv2aVpState  s_rec_vp;
static Nv2aCombiner s_rec_comb;

static void packet_run(PktHdr *h);
static int  s_batch = -1, s_one_by_one;

static int replay_due(uint32_t flip)
{
    static const char *list;
    const char *e;
    if (!list && !(list = getenv("RECOMP_GL_REPLAY")))
        list = "";
    for (e = list; *e; e++) {
        if (strtoul(e, NULL, 0) == flip)
            return 1;
        if (!(e = strchr(e, ',')))
            break;
    }
    return 0;
}

static void replay_record(const PktHdr *h)
{
    if (s_rec_n + h->bytes > s_rec_cap) {
        size_t cap = (s_rec_n + h->bytes) * 2;
        uint8_t *n = (uint8_t *)realloc(s_rec, cap);
        if (!n) {
            s_recording = 0;
            return;
        }
        s_rec = n;
        s_rec_cap = cap;
    }
    memcpy(s_rec + s_rec_n, h, h->bytes);
    s_rec_n += h->bytes;
}

/* How many of the frame's draws leave no pixel -- out of the picture, or
 * behind what was drawn before them -- and how much of the work they are. */
static void replay_hidden(void)
{
    enum { MOST = 4096 };
    static GLuint q[MOST];
    static uint32_t tris[MOST], bytes[MOST];
    GLenum kind = s_es ? GL_ANY_SAMPLES_PASSED : GL_SAMPLES_PASSED;
    uint32_t n = 0, i, hidden = 0;
    uint64_t t = 0, ht = 0, b = 0, hb = 0;
    size_t at;

    if (s_vis_open || s_no_vis)
        return;
    glGenQueries(MOST, q);
    for (at = 0; at < s_rec_n; at += ((PktHdr *)(s_rec + at))->bytes) {
        PktHdr *h = (PktHdr *)(s_rec + at);
        int ask = h->type == PKT_DRAW && n < MOST;
        if (ask) {
            const PktDraw *p = (const PktDraw *)h;
            tris[n] = tri_indices(p->d.prim, p->nidx) / 3;
            bytes[n] = p->blob_bytes;
            glBeginQuery(kind, q[n]);
        }
        packet_run(h);
        if (ask) {
            glEndQuery(kind);
            n++;
        }
    }
    for (i = 0; i < n; i++) {
        GLuint seen = 1;
        glGetQueryObjectuiv(q[i], GL_QUERY_RESULT, &seen);
        t += tris[i];
        b += bytes[i];
        if (!seen) {
            hidden++;
            ht += tris[i];
            hb += bytes[i];
        }
    }
    glDeleteQueries(MOST, q);
    fprintf(stderr, "  [GL] replay: %u of %u draws leave no pixel; %llu of %llu triangles,"
                    " %llu of %llu KB of vertices\n", hidden, n, (unsigned long long)ht,
            (unsigned long long)t, (unsigned long long)hb >> 10, (unsigned long long)b >> 10);
}

static void replay(uint32_t color_va)
{
    enum { TIMES = 12 };
    Nv2aVpState *vp = (Nv2aVpState *)malloc(sizeof *vp);
    Nv2aCombiner comb = s_rcomb;
    GlSurface *e = surface_find(s_color, color_va);
    uint8_t *px[2] = { NULL, NULL };
    uint64_t ns[2] = { 0, 0 }, done[2] = { 0, 0 }, part[2][8], draws = 0, calls[2] = { 0, 0 };
    uint32_t w, h, i, diff = 0, most = 0, frame = s_frame;
    int k, j, profile = s_profile;

    if (!e || !vp) {
        free(vp);
        return;
    }
    *vp = s_rvp;
    w = gpu_px(e->w);
    h = gpu_px(e->h);
    memset(part, 0, sizeof part);
    for (k = 0; k < 2; k++)
        px[k] = (uint8_t *)malloc((size_t)w * h * 4);
    for (k = 0; k < 2 * TIMES + 2; k++) {
        uint64_t t0, d0 = s_draws, c0 = s_calls, p0[8];
        size_t at;

        s_plain = k & 1;
        s_profile = 1;
        s_rvp = s_rec_vp;
        s_rcomb = s_rec_comb;
        s_rvp.program_gen += (uint32_t)(k + 1) << 24;   /* no counter from outside the replay */
        s_rcomb.gen += (uint32_t)(k + 1) << 24;
        s_rvp.constants_gen += (uint32_t)(k + 1) << 24;
        s_frame++;                      /* the once-a-frame checks too */
        memcpy(p0, s_ns_part, sizeof p0);
        glFinish();
        t0 = now_ns();
        for (at = 0; at < s_rec_n; at += ((PktHdr *)(s_rec + at))->bytes)
            packet_run((PktHdr *)(s_rec + at));
        batch_flush();
        calls[s_plain] = s_calls - c0;
        if (k >= 2) {                   /* the first of each only warms up */
            ns[s_plain] += now_ns() - t0;
            draws = s_draws - d0;
        }
        glFinish();
        if (k >= 2) {
            done[s_plain] += now_ns() - t0;
            for (j = 0; j < 8; j++)
                part[s_plain][j] += s_ns_part[j] - p0[j];
        }
        if (k >= 2 * TIMES && px[s_plain] && (e = surface_find(s_color, color_va))) {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_rfbo);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                   e->obj, 0);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
            glReadPixels(0, 0, (GLsizei)w, (GLsizei)h, GL_RGBA, GL_UNSIGNED_BYTE, px[s_plain]);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_fbo);
        }
    }
    for (i = 0; px[0] && px[1] && i < w * h * 4; i++) {
        uint32_t dx = (uint32_t)abs((int)px[0][i] - (int)px[1][i]);
        diff += dx != 0;
        if (dx > most)
            most = dx;
    }
    fprintf(stderr, "  [GL] replay of flip %u: %llu draws, %ux%u; %u of %u bytes differ (by up to %u)\n",
            (unsigned)s_flips + 1, (unsigned long long)draws, w, h, diff, w * h * 4, most);
    for (k = 0; k < 2; k++) {
        fprintf(stderr, "  [GL] replay, %s: %llu calls, %.2f ms to submit, %.2f ms until drawn; sections",
                k ? "plain" : "as usual", (unsigned long long)calls[k], (double)ns[k] / TIMES / 1e6, (double)done[k] / TIMES / 1e6);
        for (j = 0; j < 8; j++)
            fprintf(stderr, " %.2f", (double)part[k][j] / TIMES / 1e6);
        fprintf(stderr, "\n");
        free(px[k]);
    }
    s_plain = 0;
    s_profile = profile;
    s_rvp = s_rec_vp;
    s_rcomb = s_rec_comb;
    s_rvp.program_gen += 0xF0000000u;
    s_rcomb.gen += 0xF0000000u;
    s_rvp.constants_gen += 0xF0000000u;
    s_one_by_one = 1;
    replay_hidden();
    s_one_by_one = 0;
    s_frame = frame;
    s_rvp = *vp;
    s_rcomb = comb;
    free(vp);
    forget_state();
}

/* One packet, on the render thread. */
/* ── Batches ─────────────────────────────────────────────────────────
 *
 * A title draws a scene mesh by mesh, and its meshes mostly differ in
 * nothing but their textures: in a ride in Amped 2 630 of 940 draws follow
 * one with the same transform, combiners and state, and take turns with a
 * handful of textures. The driver's time goes by the draw call, so such a run
 * is collected -- the vertices are in s_q already, the indices by texture -- and drawn
 * with one call per set of textures when something else comes along.
 *
 * That puts draws in another order than the title's, which a pixel can only
 * tell when it is blended, or when two meshes of the run lie at exactly its
 * depth. Runs that blend, or do not both test and write depth, keep the order:
 * there only neighbours with the same textures are joined.
 *
 * RECOMP_GL_BATCH=0 draws one by one, =1 joins neighbours only. */

#define BATCH_SETS 64
static struct {
    int        n;                   /* texture sets in use; 0: no run */
    int        any_order;
    Nv2aHwDraw d;                   /* the run's state, without textures and geometry */
    float      cur[16][4];
    uint32_t   vb_at, vb_part;
    struct {
        Nv2aHwTexture tex[4];
        uint16_t     *idx;
        uint32_t      n, cap;
    } set[BATCH_SETS];
} s_run;

static void batch_flush(void)
{
    static const uint8_t nothing[16];
    int i, n = s_run.n;

    s_run.n = 0;
    for (i = 0; i < n; i++) {
        Nv2aHwDraw d = s_run.d;

        memcpy(d.tex, s_run.set[i].tex, sizeof d.tex);
        d.prim = 5;
        d.idx_count = s_run.set[i].n;
        d.inline_base = nothing;
        d.cur_attr = d.cur_attr ? (const float (*)[4])s_run.cur : NULL;
        s_ready.idx = s_run.set[i].idx;
        s_ready.nidx = s_run.set[i].n;
        s_ready.vb_at = s_run.vb_at;
        do_draw(&d);
        s_ready.idx = NULL;
    }
}

/* Take a draw into the run, ending the one before if it does not fit in.
 * 0: not one for a batch; the run is ended and the draw the caller's. */
static int batch_add(const PktDraw *p)
{
    Nv2aHwDraw d = p->d;
    Nv2aHwTexture tex[4];
    const uint16_t *idx = (const uint16_t *)(p + 1);
    uint32_t nidx = p->nidx, stride = 0, a, base, k;
    uint16_t *out;
    int i, any_order;

    if (s_batch < 0) {
        const char *e = getenv("RECOMP_GL_BATCH");
        s_batch = e ? atoi(e) : 2;
    }
    if (!s_batch || s_plain || s_one_by_one || s_vis_open || !p->placed
            || !d.comb || (d.use_vp && !d.vp) || p->count > 0x4000u || nidx > 0x20000u) {
        batch_flush();
        return 0;
    }
    /* One interleaved stream, as the queue left it in the packet. */
    for (a = 0; a < 16; a++) {
        if (!d.attr[a].size) {
            memset(&d.attr[a], 0, sizeof d.attr[a]);
            continue;
        }
        if (!stride)
            stride = d.attr[a].stride;
        if (d.attr[a].stride != stride || d.attr[a].offset + 4 > stride) {
            batch_flush();
            return 0;
        }
    }
    if (!stride) {
        batch_flush();
        return 0;
    }
    for (i = 0; i < 4; i++) {
        if (d.tex[i].enabled)
            tex[i] = d.tex[i];
        else
            memset(&tex[i], 0, sizeof tex[i]);
    }
    memset(d.tex, 0, sizeof d.tex);
    d.prim = 0;
    d.idx = NULL;
    d.idx_count = 0;
    d.inline_base = NULL;
    d.inline_bytes = 0;
    any_order = s_batch > 1 && d.zeta_va && d.depth_test && d.depth_mask && !d.blend_enable
             && !d.stencil_test && (d.depth_func == 0x201 || d.depth_func == 0x203);
    if (d.cur_attr)
        d.cur_attr = (const float (*)[4])s_run.cur;

    /* The run's vertices lie in one part of s_q and in reach of 16-bit
     * indices. */
    if (s_run.n
            && (memcmp(&d, &s_run.d, sizeof d) != 0
                || (d.cur_attr && memcmp(p->cur, s_run.cur, sizeof s_run.cur) != 0)
                || p->vb_part != s_run.vb_part
                || (p->vb_at - s_run.vb_at) / stride + p->count > 0x10000u))
        batch_flush();
    for (i = s_run.n - 1; i >= 0; i--) {
        if (!memcmp(s_run.set[i].tex, tex, sizeof tex))
            break;
        if (!any_order)
            i = 0;                          /* only the last one will do */
    }
    if (i < 0 && s_run.n && (!any_order || s_run.n == BATCH_SETS))
        batch_flush();

    if (!s_run.n) {
        s_run.d = d;
        if (d.cur_attr)
            memcpy(s_run.cur, p->cur, sizeof s_run.cur);
        s_run.vb_at = p->vb_at;
        s_run.vb_part = p->vb_part;
    }
    s_vb_bytes += p->blob_bytes;
    if (i < 0) {
        i = s_run.n++;
        memcpy(s_run.set[i].tex, tex, sizeof tex);
        s_run.set[i].n = 0;
    }
    if (s_run.set[i].n + nidx > s_run.set[i].cap) {
        uint32_t cap = (s_run.set[i].n + nidx) * 2 + 1024;
        uint16_t *m = (uint16_t *)realloc(s_run.set[i].idx, (size_t)cap * 2);
        if (!m) {
            s_skipped++;
            return 1;
        }
        s_run.set[i].idx = m;
        s_run.set[i].cap = cap;
    }
    base = (p->vb_at - s_run.vb_at) / stride;
    out = s_run.set[i].idx + s_run.set[i].n;
    for (k = 0; k < nidx; k++)
        out[k] = (uint16_t)(idx[k] + base);
    s_run.set[i].n += nidx;
    s_draws++;
    return 1;
}

static void packet_run(PktHdr *h)
{
    if (h->type != PKT_DRAW)
        batch_flush();
    switch (h->type) {
    case PKT_VP_PROG: {
        const PktVpProg *p = (const PktVpProg *)h;
        s_rvp.program_start = p->program_start;
        s_rvp.program_gen = p->program_gen;
        s_rvp.execution_mode = p->execution_mode;
        memcpy(s_rvp.program, p->program, sizeof s_rvp.program);
        break;
    }
    case PKT_VP_CONST: {
        const PktVpConst *p = (const PktVpConst *)h;
        s_rvp.constants_gen = p->constants_gen;
        memcpy(s_rvp.constants, p->constants, sizeof s_rvp.constants);
        break;
    }
    case PKT_COMB:
        s_rcomb = ((const PktComb *)h)->comb;
        break;
    case PKT_DRAW: {
        PktDraw *p = (PktDraw *)h;
        p->d.idx = (const uint32_t *)(p + 1);
        p->d.idx_count = p->nidx;
        p->d.inline_base = (const uint8_t *)p
                         + align16(sizeof(PktDraw) + p->nidx * (p->tris16 ? 2 : 4));
        if (p->d.cur_attr)
            p->d.cur_attr = (const float (*)[4])p->cur;
        p->d.vp = p->d.vp ? &s_rvp : NULL;
        p->d.comb = p->d.comb ? &s_rcomb : NULL;
        if (p->placed && !s_plain)
            q_reading(p->vb_part);
        if (batch_add(p))
            break;
        s_draw_count = p->count;
        if (p->placed && !s_plain) {
            s_ready.idx = (const uint16_t *)(p + 1);
            s_ready.nidx = p->nidx;
            s_ready.vb_at = p->vb_at;
            s_vb_bytes += p->blob_bytes;
            do_draw(&p->d);
            s_ready.idx = NULL;
        } else if (p->tris16) {                  /* a replay, call by call */
            static uint32_t *wide, cap;
            uint32_t k;
            if (cap < p->nidx) {
                uint32_t *n = (uint32_t *)realloc(wide, (size_t)p->nidx * 8);
                if (!n)
                    break;
                wide = n;
                cap = p->nidx * 2;
            }
            for (k = 0; k < p->nidx; k++)
                wide[k] = ((const uint16_t *)(p + 1))[k];
            p->d.idx = wide;
            do_draw(&p->d);
        } else {
            do_draw(&p->d);
        }
        s_draw_count = 0;
        break;
    }
    case PKT_CLEAR: {
        const PktClear *p = (const PktClear *)h;
        do_clear(&p->d, p->flags, p->color, p->zclear);
        break;
    }
    case PKT_FLIP:
        pace_display();
        do_flip(((const PktFlip *)h)->color_va);
        __atomic_add_fetch(&s_flips_done, 1, __ATOMIC_RELEASE);
        vis_poll();
        q_poll();
        break;
    case PKT_ZPASS:
        do_zpass((int)((const PktVis *)h)->a);
        break;
    case PKT_REPORT:
        do_get_report(((const PktVis *)h)->a);
        break;
    default:
        break;
    }
}

static void *render_thread(void *unused)
{
    (void)unused;
    s_init_ok = init();
    pthread_mutex_lock(&s_cmd_lock);
    s_init_done = 1;
    pthread_cond_broadcast(&s_cmd_wake);
    pthread_mutex_unlock(&s_cmd_lock);
    if (!s_init_ok)
        return NULL;
    for (;;) {
        uint64_t tail = __atomic_load_n(&s_cmd_tail, __ATOMIC_RELAXED);
        PktHdr *h;

        if (tail == __atomic_load_n(&s_cmd_head, __ATOMIC_ACQUIRE)) {
            struct timespec ts;
            if (s_vis_pending) {     /* a title may be waiting on one */
                glFlush();
                vis_poll();
            }
            overlay_tick();          /* a movie playing over no flips */
            q_poll();                /* the executor may be waiting for room */
            pthread_mutex_lock(&s_cmd_lock);
            __atomic_store_n(&s_consumer_idle, 1, __ATOMIC_RELEASE);
            if (tail == __atomic_load_n(&s_cmd_head, __ATOMIC_ACQUIRE)) {
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 2000000;
                if (ts.tv_nsec >= 1000000000) {
                    ts.tv_sec++;
                    ts.tv_nsec -= 1000000000;
                }
                pthread_cond_timedwait(&s_cmd_wake, &s_cmd_lock, &ts);
            }
            __atomic_store_n(&s_consumer_idle, 0, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&s_cmd_lock);
            continue;
        }
        h = (PktHdr *)(s_cmd + (uint32_t)(tail % s_cmd_bytes));
        if (h->type != PKT_FLIP) {
            if (s_recording && h->type != PKT_WRAP && h->type != PKT_ZPASS
                    && h->type != PKT_REPORT)
                replay_record(h);
        } else {
            batch_flush();
            if (s_recording)
                replay(((const PktFlip *)h)->color_va);
            s_recording = 0;
            if (replay_due((uint32_t)s_flips + 2)) {
                s_recording = 1;
                s_rec_n = 0;
                s_rec_vp = s_rvp;
                s_rec_comb = s_rcomb;
            }
        }
        packet_run(h);
        __atomic_store_n(&s_cmd_tail, tail + h->bytes, __ATOMIC_RELEASE);
    }
    return NULL;
}

/* The back end, on first use: on a render thread of its own unless
 * RECOMP_GPU_THREAD=0, else here on the executor's thread. */
int nv2a_gl_active(void)
{
    const char *e;
    pthread_t th;

    if (s_state)
        return s_state == 1;
    e = getenv("RECOMP_GPU");
    if (!e || strcmp(e, "gl") != 0) {
        s_state = -1;
        return 0;
    }
    e = getenv("RECOMP_GPU_THREAD");
    if (!(e && *e == '0')) {
        s_cmd = (uint8_t *)malloc(CMD_RING_MOST);
        if (s_cmd && pthread_create(&th, NULL, render_thread, NULL) == 0) {
            pthread_detach(th);
            pthread_mutex_lock(&s_cmd_lock);
            while (!s_init_done)
                pthread_cond_wait(&s_cmd_wake, &s_cmd_lock);
            pthread_mutex_unlock(&s_cmd_lock);
            s_state = s_init_ok ? 1 : -1;
            if (s_init_ok) {
                s_threaded = 1;
                if (s_q.map && !getenv("RECOMP_GL_REPLAY"))
                    s_cmd_bytes = 16u << 20;
                fprintf(stderr, "  [GL] drawing on a render thread (%u MB command ring)\n",
                        s_cmd_bytes >> 20);
            }
            return s_state == 1;
        }
        free(s_cmd);
        s_cmd = NULL;
    }
    s_state = init() ? 1 : -1;
    return s_state == 1;
}

void nv2a_gl_draw(const Nv2aHwDraw *d)
{
    if (s_threaded)
        queue_draw(d);
    else
        do_draw(d);
}

void nv2a_gl_clear(const Nv2aHwDraw *d, uint32_t flags, uint32_t color, uint32_t zclear)
{
    PktClear *p;

    if (!s_threaded) {
        do_clear(d, flags, color, zclear);
        return;
    }
    p = (PktClear *)cmd_reserve(align16(sizeof *p));
    p->h.type = PKT_CLEAR;
    p->h.bytes = align16(sizeof *p);
    p->d = *d;
    p->flags = flags;
    p->color = color;
    p->zclear = zclear;
    cmd_commit(p->h.bytes);
}

/* At most one flip per sixtieth of a second on the render thread, as
 * nv2a_d3d11.c's pace_display: the executor follows through
 * nv2a_gl_frames_in_flight. The window's vsync does not pace the guest
 * here (it presents on its own thread), so without this the title ran at
 * whatever the GPU managed, 150-175 fps under WSLg. RECOMP_FLIP_NOWAIT
 * turns it off. */
extern int xbox_FrameRateHz(void);   /* kernel_hal.c: RECOMP_FRAME_RATE */
static void pace_display(void)
{
    static uint64_t frame;                       /* ns per frame; 0: unpaced */
    static uint64_t due;
    static int off = -1;
    uint64_t now;

    if (off < 0) {
        int hz = xbox_FrameRateHz();             /* RECOMP_FRAME_RATE, 60 unset */
        off = hz == 0;
        frame = hz ? 1000000000ull / (uint64_t)hz : 0;
    }
    if (off)
        return;
    now = now_ns();
    while (due && now < due) {
        uint64_t left = due - now;
        if (left > 2000000) {                     /* sleep to ~1 ms short */
            struct timespec ts = { 0, (long)(left - 1000000) };
            nanosleep(&ts, NULL);
        } else {
            sched_yield();
        }
        now = now_ns();
    }
    /* Keep the schedule through a late frame; resync after a stall. */
    due = (due && now - due < 2 * frame) ? due + frame : now + frame;
}

void nv2a_gl_flip(uint32_t color_va)
{
    PktFlip *p;

    if (!s_threaded) {
        do_flip(color_va);
        vis_poll();
        return;
    }
    __atomic_add_fetch(&s_flips_queued, 1, __ATOMIC_RELEASE);
    p = (PktFlip *)cmd_reserve(align16(sizeof *p));
    p->h.type = PKT_FLIP;
    p->h.bytes = align16(sizeof *p);
    p->color_va = color_va;
    cmd_commit(p->h.bytes);
}

/* ── Visibility tests ─────────────────────────────────────────────────────
 *
 * As nv2a_d3d11.c (see its notes there): D3D's visibility test is
 * SET_ZPASS_PIXEL_COUNT_ENABLE 1, the draws, the enable 0 and GET_REPORT
 * into a 16-byte slot whose last word D3D set to 0xFFFFFFFF. Amped 2 draws
 * each floodlight's glow and lens flare only when its test saw pixels; with
 * the slot left pending they never showed. Each test is a GL_SAMPLES_PASSED
 * query, read back without a stall once the GPU has it. */
struct VisQuery {
    GLuint   q;
    uint32_t va;
    int      state;        /* 0 free, 1 counting, 2 ended, 3 reported */
};
#define VIS_SLOTS 256
static VisQuery s_vis[VIS_SLOTS];

/* The last count for each slot, by address: what a report says at once,
 * before its own query has come back (see nv2a_gl_get_report). */
#define VIS_CACHE 1024
static volatile uint32_t s_vis_cache_va[VIS_CACHE], s_vis_cache_n[VIS_CACHE];

static uint32_t vis_cache_slot(uint32_t va)
{
    return ((va >> 4) * 2654435761u) & (VIS_CACHE - 1);
}

static void vis_write(uint32_t va, uint64_t samples)
{
    uint32_t *s, k = vis_cache_slot(va);
    uint64_t now = now_ns();
    if (!guest_ok(va, 16))
        return;
    s = (uint32_t *)(guest() + va);
    s[0] = (uint32_t)now;
    s[1] = (uint32_t)(now >> 32);
    /* In the guest's pixels: a scaled surface has S*S samples for each. */
    s[2] = (uint32_t)((double)samples / ((double)gpu_scale() * gpu_scale()) + 0.5);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    s[3] = 0;                                      /* done */
    s_vis_cache_va[k] = va;
    s_vis_cache_n[k] = s[2];
    {   /* RECOMP_VIS_TRACE: the first few, then a tally every 2000 */
        static int said, trace = -1;
        static unsigned n, nz, maxv;
        if (trace < 0)
            trace = getenv("RECOMP_VIS_TRACE") != NULL;
        if (trace) {
            if (said < 6) {
                said++;
                fprintf(stderr, "  [GL] visibility report at %08X: %u pixels\n", va, s[2]);
            }
            n++;
            if (s[2]) nz++;
            if (s[2] > maxv) maxv = s[2];
            if (n == 2000) {
                fprintf(stderr, "  [GL] visibility: %u of 2000 reports saw pixels (max %u)\n",
                        nz, maxv);
                n = nz = maxv = 0;
            }
        }
    }
}

static void vis_poll(void)
{
    int i;
    if (!s_vis_pending)
        return;
    for (i = 0; i < VIS_SLOTS; i++) {
        VisQuery *v = &s_vis[i];
        GLint ready = 0;
        GLuint64 n = 0;
        if (v->state < 2)
            continue;
        glGetQueryObjectiv(v->q, GL_QUERY_RESULT_AVAILABLE, &ready);
        if (!ready)
            continue;
        if (s_es) {                /* ES: any-samples queries, 32-bit results */
            GLuint any = 0;
            glGetQueryObjectuiv(v->q, GL_QUERY_RESULT, &any);
            n = any ? VIS_ES_ANY : 0;
        } else {
            glGetQueryObjectui64v(v->q, GL_QUERY_RESULT, &n);
        }
        if (v->state == 3)
            vis_write(v->va, n);
        v->state = 0;
        s_vis_pending--;
    }
}

static void do_zpass(int on)
{
    int i;
    if (s_vis_open) {                              /* close a test left open */
        glEndQuery(s_es ? GL_ANY_SAMPLES_PASSED : GL_SAMPLES_PASSED);
        s_vis_open->state = 2;
        s_vis_pending++;
        s_vis_last = s_vis_open;
        s_vis_open = NULL;
    }
    /* Mesa's D3D12 driver (WSL; seen in 25.2.8) can call itself until the
     * stack is gone when a visibility test is running, on a level with many
     * lamps. A report without a test says "nothing seen". RECOMP_GL_VIS=1
     * tests anyway. */
    if (!on || s_no_vis)
        return;
    vis_poll();
    for (i = 0; i < VIS_SLOTS && s_vis[i].state; i++)
        ;
    if (i == VIS_SLOTS) {
        static int said;
        if (!said++)
            fprintf(stderr, "  [GL] more than %d visibility tests in flight\n", VIS_SLOTS);
        return;
    }
    if (!s_vis[i].q)
        glGenQueries(1, &s_vis[i].q);
    glBeginQuery(s_es ? GL_ANY_SAMPLES_PASSED : GL_SAMPLES_PASSED, s_vis[i].q);
    s_vis[i].state = 1;
    s_vis_open = &s_vis[i];
    s_vis_last = NULL;
}

static void do_get_report(uint32_t va)
{
    VisQuery *v = s_vis_last;
    s_vis_last = NULL;
    if (!v || v->state != 2) {
        vis_write(va, 0);          /* a report with no test behind it */
        return;
    }
    v->va = va;
    v->state = 3;
}

static void queue_vis(uint32_t type, uint32_t a)
{
    PktVis *p = (PktVis *)cmd_reserve(align16(sizeof *p));
    p->h.type = type;
    p->h.bytes = align16(sizeof *p);
    p->a = a;
    cmd_commit(p->h.bytes);
}

void nv2a_gl_zpass(int enable)
{
    if (!s_threaded) {
        do_zpass(enable);
        return;
    }
    queue_vis(PKT_ZPASS, (uint32_t)enable);
}

void nv2a_gl_get_report(uint32_t va, uint32_t va_alt)
{
    uint8_t *g = (uint8_t *)guest();
    uint32_t slot = 0;

    /* The slot is the reading D3D marked pending (last word 0xFFFFFFFF):
     * the offset's bit 24 is shared with the report type. Nothing marked
     * pending is not a report D3D asked for; write nowhere then. */
    if (guest_ok(va, 16) && *(volatile uint32_t *)(g + va + 12) == 0xFFFFFFFFu)
        slot = va;
    else if (guest_ok(va_alt, 16) && *(volatile uint32_t *)(g + va_alt + 12) == 0xFFFFFFFFu)
        slot = va_alt;
    if (!slot)
        return;
    /* Complete it now with the slot's last count: the query comes back
     * frames later, and a slot the title finds still pending counts as
     * not visible. The real count replaces this when it arrives. */
    {
        uint32_t *s = (uint32_t *)(g + slot), k = vis_cache_slot(slot);
        s[0] = s[1] = 0;
        s[2] = s_vis_cache_va[k] == slot ? s_vis_cache_n[k] : 0;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        s[3] = 0;
    }
    if (!s_threaded) {
        do_get_report(slot);
        vis_poll();
        return;
    }
    queue_vis(PKT_REPORT, slot);
}

/* Frames queued and not yet drawn, which the executor keeps small;
 * -1 without a render thread. */
int nv2a_gl_frames_in_flight(void)
{
    if (!s_threaded)
        return -1;
    return (int)(__atomic_load_n(&s_flips_queued, __ATOMIC_ACQUIRE)
                 - __atomic_load_n(&s_flips_done, __ATOMIC_ACQUIRE));
}

void nv2a_gl_report(void)
{
    if (s_state != 1)
        return;
    fprintf(stderr, "  [GL] %llu flips, %llu clears, %llu draws (%llu skipped), %llu texture"
                    " uploads, %llu shader failures, %llu calls from another thread\n",
            (unsigned long long)s_flips, (unsigned long long)s_clears,
            (unsigned long long)s_draws, (unsigned long long)s_skipped,
            (unsigned long long)s_tex_uploads, (unsigned long long)s_compile_fail,
            (unsigned long long)s_other_thread);
    if (s_lean_on)
        fprintf(stderr, "  [GL] lean programs: %u made; %u of %u draws used a general one\n",
                s_lean_made, s_lean_general, s_lean_draws);
    {
        static uint64_t ns[2], cpu[2], fr[2];
        int k;
        for (k = 0; k < 2; k++) {
            uint64_t f = s_gpu_frames[k] - fr[k];
            if (f)
                fprintf(stderr, "  [GL] GPU time%s: %.2f ms a frame, %.2f ms of CPU in draws"
                                " (%llu frames)\n",
                        !s_lean_compare ? "" : k ? " with general programs" : " with lean programs",
                        (double)(s_gpu_ns[k] - ns[k]) / 1e6 / (double)f,
                        (double)(s_gpu_cpu[k] - cpu[k]) / 1e6 / (double)f, (unsigned long long)f);
            ns[k] = s_gpu_ns[k];
            cpu[k] = s_gpu_cpu[k];
            fr[k] = s_gpu_frames[k];
        }
    }
    if (s_pack_on > 0)
        fprintf(stderr, "  [GL] texture pack: %u loaded, %u missed, %u by freed-texture tail\n",
                s_pack_loaded, s_pack_misses, s_pack_freed);
    if (s_flips > s_rep_flips) {
        double n = (double)(s_flips - s_rep_flips);
        fprintf(stderr, "  [GL] per frame: %.2f ms in draws (%.2f of it textures),"
                        " %.2f ms in the flip\n",
                (double)(s_ns_draw - s_rep_draw) / n / 1e6,
                (double)(s_ns_tex - s_rep_tex) / n / 1e6,
                (double)(s_ns_flip - s_rep_flip) / n / 1e6);
        s_rep_flips = s_flips;
        s_rep_draw = s_ns_draw;
        s_rep_tex = s_ns_tex;
        s_rep_flip = s_ns_flip;
        if (s_profile > 0) {
            int k;
            fprintf(stderr, "  [GL] draw sections per frame (ms):");
            for (k = 0; k < 8; k++) {
                fprintf(stderr, " %.2f", (double)(s_ns_part[k] - s_rep_part[k]) / n / 1e6);
                s_rep_part[k] = s_ns_part[k];
            }
            fprintf(stderr, "; %.2f of it waiting for the GPU at ring fences;"
                            " %.0f KB of vertices a frame\n",
                    (double)(s_ns_ring_wait - s_rep_ring_wait) / n / 1e6,
                    (double)(s_vb_bytes - s_rep_vb_bytes) / n / 1024.0);
            s_rep_ring_wait = s_ns_ring_wait;
            s_rep_vb_bytes = s_vb_bytes;
        }
    }
}

#endif /* !_WIN32 */
