/* On-screen controls; see touch_input.h. */
#include "touch_input.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
typedef SRWLOCK TouchLock;
#define TOUCH_LOCK_INIT SRWLOCK_INIT
#define touch_lock(l)   AcquireSRWLockExclusive(l)
#define touch_unlock(l) ReleaseSRWLockExclusive(l)
#else
#include <pthread.h>
#include <time.h>
typedef pthread_mutex_t TouchLock;
#define TOUCH_LOCK_INIT PTHREAD_MUTEX_INITIALIZER
#define touch_lock(l)   pthread_mutex_lock(l)
#define touch_unlock(l) pthread_mutex_unlock(l)
#endif

#define MAX_FINGERS 10
#define MAX_SCRIPT  64

enum { ROLE_NONE, ROLE_STICK, ROLE_FACE, ROLE_FACE_STICK, ROLE_LT, ROLE_RT, ROLE_BACK, ROLE_START };
enum { FACE_Y, FACE_B, FACE_A, FACE_X };          /* clockwise from the top */

typedef struct {
    int     used, role, face;       /* face: the button under it, or -1 */
    int     dx, dy;                 /* ROLE_FACE_STICK: -1, 0, 1; up is +1 */
    int64_t id;
    float   x, y, ox, oy;           /* where it is; the stick's centre */
} Finger;

/* The layout, worked out from the view and the size. */
typedef struct {
    float u;                        /* a hundredth of the screen's height */
    float sx, sy, sr;               /* stick: rest centre, throw */
    float fx, fy, fd, fr;           /* face: centre, distance out, radius */
    float tr, tlx, trx, ty;         /* triggers: half height, centres */
    float tw;                       /* ... half the straight part */
    float mr, mbx, msx, my;         /* Back and Start */
} Layout;

static TouchLock s_lock = TOUCH_LOCK_INIT;
static Finger    s_f[MAX_FINGERS];
static int       s_w = 1280, s_h = 720;
static int       s_mode = -1;       /* 0 off, 1 auto, 2 on */
static int       s_shown;
static float     s_size = 1.0f, s_alpha = 0.45f;
static int     (*s_query)(void);

static struct { int start, len, state; float x, y, x2, y2; } s_script[MAX_SCRIPT];
static int      s_nscript;
static uint64_t s_script_t0;

static uint64_t now_ms(void)
{
#ifdef _WIN32
    return GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
#endif
}

static float percent(const char *name, float def, float lo, float hi)
{
    const char *e = getenv(name);
    float v = e && *e ? (float)atof(e) : def;
    return (v < lo ? lo : v > hi ? hi : v) / 100.0f;
}

static void init_locked(void)
{
    const char *e;

    if (s_mode >= 0)
        return;
    e = getenv("RECOMP_TOUCH");
    s_mode = !e || !*e || !strcmp(e, "auto") ? 1 : (!strcmp(e, "off") || *e == '0') ? 0 : 2;
    s_shown = s_mode == 2;
    s_size = percent("RECOMP_TOUCH_SIZE", 100, 60, 160);
    s_alpha = percent("RECOMP_TOUCH_OPACITY", 45, 10, 100);
    e = getenv("RECOMP_TOUCH_SCRIPT");
    while (e && *e && s_nscript < MAX_SCRIPT) {
        int n, start, len;
        float x, y, x2, y2;
        n = sscanf(e, "%d:%f,%f,%d,%f,%f", &start, &x, &y, &len, &x2, &y2);
        if (n >= 4) {
            s_script[s_nscript].start = start;
            s_script[s_nscript].len = len;
            s_script[s_nscript].x = x;
            s_script[s_nscript].y = y;
            s_script[s_nscript].x2 = n == 6 ? x2 : x;
            s_script[s_nscript].y2 = n == 6 ? y2 : y;
            s_nscript++;
        }
        e = strchr(e, ';');
        if (e)
            e++;
    }
}

static Layout layout_locked(void)
{
    Layout l;
    /* A tall window (a tablet, a phone held upright) goes by its width, so
     * the two sides never meet. */
    float h = (float)s_h, by_w = (float)s_w * 9.0f / 16.0f;
    float u = (h < by_w ? h : by_w) / 100.0f * s_size, edge = 4.0f * u;

    l.u = u;
    l.sr = 14.0f * u;
    l.sx = edge + 20.0f * u;
    l.sy = h - 25.0f * u;
    l.fr = 7.5f * u;
    l.fd = 12.0f * u;
    l.fx = (float)s_w - edge - 20.0f * u;
    l.fy = h - 25.0f * u;
    l.tr = 4.5f * u;
    l.tw = 7.0f * u;
    l.tlx = l.sx;
    l.trx = l.fx;
    l.ty = h - 55.0f * u;
    l.mr = 3.2f * u;
    l.mbx = (float)s_w * 0.5f - 7.0f * u;
    l.msx = (float)s_w * 0.5f + 7.0f * u;
    l.my = 6.0f * u;
    return l;
}

static float dist(float x, float y, float cx, float cy)
{
    return sqrtf((x - cx) * (x - cx) + (y - cy) * (y - cy));
}

/* Which button a finger on the cluster is on: the quarter it is in. Near the
 * middle the last one stays, so a thumb resting there does not flicker. */
static void face_track(Finger *f, const Layout *l)
{
    float dx = f->x - l->fx, dy = l->fy - f->y, d = sqrtf(dx * dx + dy * dy);

    if (d < 3.0f * l->u)
        return;
    if (f->role == ROLE_FACE_STICK) {
        /* Eight directions: over a third of the way to an axis counts. */
        f->dx = dx > d * 0.3827f ? 1 : dx < -d * 0.3827f ? -1 : 0;
        f->dy = dy > d * 0.3827f ? 1 : dy < -d * 0.3827f ? -1 : 0;
        return;
    }
    f->face = fabsf(dx) > fabsf(dy) ? (dx > 0 ? FACE_B : FACE_X) : (dy > 0 ? FACE_Y : FACE_A);
}

static void stick_track(Finger *f, const Layout *l)
{
    float dx = f->x - f->ox, dy = f->y - f->oy, d = sqrtf(dx * dx + dy * dy);

    /* Past the full throw the centre follows, so turning back answers at
     * once instead of after the way out. */
    if (d > l->sr * 1.35f) {
        float k = (d - l->sr * 1.35f) / d;
        f->ox += dx * k;
        f->oy += dy * k;
    }
}

static int role_at(const Layout *l, float x, float y)
{
    if (dist(x, y, l->mbx, l->my) < l->mr * 1.8f) return ROLE_BACK;
    if (dist(x, y, l->msx, l->my) < l->mr * 1.8f) return ROLE_START;
    if (fabsf(y - l->ty) < l->tr * 1.7f) {
        if (fabsf(x - l->tlx) < (l->tw + l->tr) * 1.3f) return ROLE_LT;
        if (fabsf(x - l->trx) < (l->tw + l->tr) * 1.3f) return ROLE_RT;
    }
    if (dist(x, y, l->fx, l->fy) < l->fd + l->fr * 1.5f) return ROLE_FACE;
    if (x < (float)s_w * 0.45f && y > l->ty + l->tr * 1.7f) return ROLE_STICK;
    return ROLE_NONE;
}

static void finger_locked(int64_t id, int what, float x, float y, int face_stick)
{
    Layout l = layout_locked();
    Finger *f = NULL;
    int i;

    for (i = 0; i < MAX_FINGERS; i++)
        if (s_f[i].used && s_f[i].id == id)
            f = &s_f[i];
    if (what == XBOX_TOUCH_UP) {
        if (f)
            memset(f, 0, sizeof *f);
        return;
    }
    if (what == XBOX_TOUCH_DOWN) {
        for (i = 0; !f && i < MAX_FINGERS; i++)
            if (!s_f[i].used)
                f = &s_f[i];
        if (!f)
            return;
        memset(f, 0, sizeof *f);
        f->used = 1;
        f->id = id;
        f->x = x;
        f->y = y;
        f->face = -1;
        /* The touch that brings the controls up only does that: nobody can
         * aim at a button that is not there yet. */
        f->role = s_shown ? role_at(&l, x, y) : ROLE_NONE;
        s_shown = 1;
        if (f->role == ROLE_FACE && face_stick)
            f->role = ROLE_FACE_STICK;
        {
            static const char *name[] = { "nothing", "stick", "face button", "face button, as the right stick",
                                          "LT", "RT", "Back", "Start" };
            static int trace = -1;
            if (trace < 0)
                trace = getenv("RECOMP_TOUCH_TRACE") != NULL;
            if (trace)
                fprintf(stderr, "  [TOUCH] finger at %.0f,%.0f: %s\n", x, y, name[f->role]);
        }
        if (f->role == ROLE_STICK) {
            /* A thumb that lands off the drawn stick is its new centre; on
             * it, the offset is already a direction. */
            int on = dist(x, y, l.sx, l.sy) < l.sr;
            f->ox = on ? l.sx : x;
            f->oy = on ? l.sy : y;
        }
    }
    if (!f)
        return;
    f->x = x;
    f->y = y;
    if (f->role == ROLE_STICK)
        stick_track(f, &l);
    else if (f->role == ROLE_FACE || f->role == ROLE_FACE_STICK)
        face_track(f, &l);
}

static void script_locked(int face_stick)
{
    int i, t;

    if (!s_nscript)
        return;
    if (!s_script_t0)
        s_script_t0 = now_ms();
    t = (int)(now_ms() - s_script_t0);
    for (i = 0; i < s_nscript; i++) {
        float k, x, y;
        if (s_script[i].state == 2 || t < s_script[i].start)
            continue;
        k = s_script[i].len > 0 ? (float)(t - s_script[i].start) / (float)s_script[i].len : 1.0f;
        k = k > 1.0f ? 1.0f : k;
        x = (s_script[i].x + (s_script[i].x2 - s_script[i].x) * k) * (float)s_w / 100.0f;
        y = (s_script[i].y + (s_script[i].y2 - s_script[i].y) * k) * (float)s_h / 100.0f;
        if (s_script[i].state == 0) {
            finger_locked(-1000 - i, XBOX_TOUCH_DOWN, x, y, face_stick);
            s_script[i].state = 1;
        } else if (k >= 1.0f) {
            finger_locked(-1000 - i, XBOX_TOUCH_UP, x, y, 0);
            s_script[i].state = 2;
        } else {
            finger_locked(-1000 - i, XBOX_TOUCH_MOVE, x, y, 0);
        }
    }
}

/* The title's answer, asked outside the lock: its function reads the game. */
static int ask_face_stick(void)
{
    int (*q)(void) = s_query;
    return q ? q() : 0;
}

void xbox_TouchSetFaceStick(int (*query)(void)) { s_query = query; }

void xbox_TouchSetView(int w, int h)
{
    if (w <= 0 || h <= 0)
        return;
    touch_lock(&s_lock);
    s_w = w;
    s_h = h;
    touch_unlock(&s_lock);
}

void xbox_TouchSetPresent(int present)
{
    touch_lock(&s_lock);
    init_locked();
    if (present < 0)
        s_mode = 0;
    if (s_mode == 1 && present)
        s_shown = 1;
    touch_unlock(&s_lock);
}

void xbox_TouchFinger(int64_t id, int what, float x, float y)
{
    int stick = what == XBOX_TOUCH_DOWN ? ask_face_stick() : 0;

    touch_lock(&s_lock);
    init_locked();
    if (s_mode) {
        finger_locked(id, what, x, y, stick);
    }
    touch_unlock(&s_lock);
}

void xbox_TouchClear(void)
{
    touch_lock(&s_lock);
    memset(s_f, 0, sizeof s_f);
    touch_unlock(&s_lock);
}

void xbox_TouchPadUsed(void)
{
    touch_lock(&s_lock);
    init_locked();
    if (s_mode == 1 && s_shown) {
        s_shown = 0;
        memset(s_f, 0, sizeof s_f);
    }
    touch_unlock(&s_lock);
}

int xbox_TouchActive(void)
{
    int on;
    touch_lock(&s_lock);
    init_locked();
    on = s_mode == 2 || (s_mode == 1 && (s_shown || s_nscript));
    touch_unlock(&s_lock);
    return on;
}

static void stick_value(const Finger *f, const Layout *l, float *x, float *y)
{
    float dx = (f->x - f->ox) / l->sr, dy = (f->oy - f->y) / l->sr;
    float d = sqrtf(dx * dx + dy * dy), k;

    /* A small dead zone, then the whole range up to the throw. */
    if (d < 0.12f) {
        *x = *y = 0;
        return;
    }
    k = (d - 0.12f) / 0.88f;
    k = (k > 1.0f ? 1.0f : k) / d;
    *x = dx * k;
    *y = dy * k;
}

static SHORT axis(float v)
{
    v = v > 1.0f ? 1.0f : v < -1.0f ? -1.0f : v;
    return (SHORT)(v * 32767.0f);
}

int xbox_TouchMerge(XBOX_GAMEPAD *pad)
{
    static const int button[4] = { XBOX_BUTTON_Y, XBOX_BUTTON_B, XBOX_BUTTON_A, XBOX_BUTTON_X };
    int i, active, stick = s_nscript ? ask_face_stick() : 0, rx = 0, ry = 0, on_stick = 0;
    Layout l;

    touch_lock(&s_lock);
    init_locked();
    script_locked(stick);
    active = s_mode == 2 || (s_mode == 1 && (s_shown || s_nscript));
    l = layout_locked();
    for (i = 0; active && i < MAX_FINGERS; i++) {
        const Finger *f = &s_f[i];
        float x, y;
        if (!f->used)
            continue;
        switch (f->role) {
        case ROLE_STICK:
            stick_value(f, &l, &x, &y);
            pad->sThumbLX = axis(x);
            pad->sThumbLY = axis(y);
            break;
        case ROLE_FACE:
            if (f->face >= 0)
                pad->bAnalogButtons[button[f->face]] = 255;
            break;
        case ROLE_FACE_STICK:
            on_stick = 1;
            rx += f->dx;
            ry += f->dy;
            break;
        case ROLE_LT:    pad->bAnalogButtons[XBOX_BUTTON_LTRIGGER] = 255; break;
        case ROLE_RT:    pad->bAnalogButtons[XBOX_BUTTON_RTRIGGER] = 255; break;
        case ROLE_BACK:  pad->wButtons |= XBOX_GAMEPAD_BACK; break;
        case ROLE_START: pad->wButtons |= XBOX_GAMEPAD_START; break;
        }
    }
    if (on_stick) {
        rx = rx > 1 ? 1 : rx < -1 ? -1 : rx;
        ry = ry > 1 ? 1 : ry < -1 ? -1 : ry;
        /* A diagonal on the round gate of a real stick. */
        pad->sThumbRX = axis((float)rx * (rx && ry ? 0.7071f : 1.0f));
        pad->sThumbRY = axis((float)ry * (rx && ry ? 0.7071f : 1.0f));
    }
    touch_unlock(&s_lock);
    return active;
}

/* ── What it looks like ─────────────────────────────────────────────── */

typedef struct { XboxTouchShape *out; int n, max; float alpha; } Pen;

static void shape(Pen *p, float x0, float y0, float x1, float y1, float radius, float inner,
                  const float *rgb, float a)
{
    XboxTouchShape *s;
    if (p->n >= p->max)
        return;
    s = &p->out[p->n++];
    s->x0 = x0; s->y0 = y0; s->x1 = x1; s->y1 = y1;
    s->radius = radius;
    s->inner = inner;
    s->r = rgb[0]; s->g = rgb[1]; s->b = rgb[2];
    s->a = a * p->alpha > 1.0f ? 1.0f : a * p->alpha;
}

/* A letter as strokes on a 4 x 6 grid, two characters a point, "|" between
 * strokes. */
static void letter(Pen *p, const char *s, float cx, float cy, float size, const float *rgb, float a)
{
    float k = size / 6.0f, w = size * 0.085f, px = 0, py = 0;
    int have = 0;

    for (; *s; s++) {
        float x, y;
        if (*s == '|') {
            have = 0;
            continue;
        }
        x = cx + ((float)(s[0] - '0') - 2.0f) * k;
        y = cy + ((float)(s[1] - '0') - 3.0f) * k;
        s++;
        if (have)
            shape(p, px, py, x, y, w, 0, rgb, a);
        px = x;
        py = y;
        have = 1;
    }
}

static void arrow(Pen *p, float cx, float cy, float dx, float dy, float size, const float *rgb, float a)
{
    float w = size * 0.1f, h = size * 0.35f;
    float tx = cx + dx * h, ty = cy + dy * h;
    shape(p, tx, ty, cx - dx * h * 0.6f - dy * h, cy - dy * h * 0.6f + dx * h, w, 0, rgb, a);
    shape(p, tx, ty, cx - dx * h * 0.6f + dy * h, cy - dy * h * 0.6f - dx * h, w, 0, rgb, a);
}

int xbox_TouchShapes(XboxTouchShape *out, int max)
{
    static const float white[3] = { 1, 1, 1 }, black[3] = { 0.05f, 0.06f, 0.08f };
    static const float colour[4][3] = { { 1.0f, 0.80f, 0.20f }, { 0.95f, 0.30f, 0.28f },
                                        { 0.35f, 0.85f, 0.40f }, { 0.35f, 0.60f, 1.0f } };
    static const char *glyph[4] = { "002340|2326", "060030413303|33453606",
                                    "062046|1434", "0046|4006" };
    static const float dirx[4] = { 0, 1, 0, -1 }, diry[4] = { -1, 0, 1, 0 };
    int i, stick_mode = ask_face_stick(), lt = 0, rt = 0, back = 0, start = 0, held[4] = { 0 };
    int on;
    const Finger *stick = NULL;
    float cx, cy, kx, ky;
    Layout l;
    Pen p;

    p.out = out;
    p.n = 0;
    p.max = max;
    touch_lock(&s_lock);
    init_locked();
    on = s_mode == 2 || (s_mode == 1 && s_shown);
    p.alpha = s_alpha;
    l = layout_locked();
    for (i = 0; on && i < MAX_FINGERS; i++) {
        const Finger *f = &s_f[i];
        if (!f->used)
            continue;
        switch (f->role) {
        case ROLE_STICK: stick = f; break;
        case ROLE_FACE:  if (f->face >= 0) held[f->face] = 1; break;
        case ROLE_FACE_STICK:
            held[FACE_Y] |= f->dy > 0; held[FACE_A] |= f->dy < 0;
            held[FACE_B] |= f->dx > 0; held[FACE_X] |= f->dx < 0;
            break;
        case ROLE_LT: lt = 1; break;
        case ROLE_RT: rt = 1; break;
        case ROLE_BACK: back = 1; break;
        case ROLE_START: start = 1; break;
        }
    }
    if (on) {
        /* The stick: where the thumb has it, or at rest. */
        cx = stick ? stick->ox : l.sx;
        cy = stick ? stick->oy : l.sy;
        kx = ky = 0;
        if (stick) {
            float dx = stick->x - cx, dy = stick->y - cy, d = sqrtf(dx * dx + dy * dy);
            float k = d > l.sr ? l.sr / d : 1.0f;
            kx = dx * k;
            ky = dy * k;
        }
        shape(&p, cx, cy, cx, cy, l.sr * 1.25f, 0, black, 0.55f);
        shape(&p, cx, cy, cx, cy, l.sr * 1.25f, l.sr * 1.25f - 0.6f * l.u, white, 0.8f);
        shape(&p, cx + kx, cy + ky, cx + kx, cy + ky, l.sr * 0.55f, 0, white, stick ? 1.2f : 0.7f);
        /* A, B, X, Y; arrows while they are the right stick. */
        for (i = 0; i < 4; i++) {
            float bx = l.fx + dirx[i] * l.fd, by = l.fy + diry[i] * l.fd;
            const float *c = stick_mode ? white : colour[i];
            shape(&p, bx, by, bx, by, l.fr, 0, held[i] ? c : black, held[i] ? 1.3f : 0.55f);
            shape(&p, bx, by, bx, by, l.fr, l.fr - 0.6f * l.u, c, 1.1f);
            if (stick_mode)
                arrow(&p, bx, by, dirx[i], diry[i], l.fr, held[i] ? black : white, 1.8f);
            else
                letter(&p, glyph[i], bx, by, l.fr * 0.9f, held[i] ? black : c, 1.8f);
        }
        /* The triggers. */
        for (i = 0; i < 2; i++) {
            float tx = i ? l.trx : l.tlx;
            int h = i ? rt : lt;
            const float *ink = h ? black : white;
            shape(&p, tx - l.tw, l.ty, tx + l.tw, l.ty, l.tr, 0, h ? white : black, h ? 1.3f : 0.55f);
            shape(&p, tx - l.tw, l.ty, tx + l.tw, l.ty, l.tr, l.tr - 0.6f * l.u, white, 0.8f);
            letter(&p, i ? "060030413303|2346" : "000646", tx - 2.6f * l.u, l.ty, 4.4f * l.u, ink, 1.8f);
            letter(&p, "0040|2026", tx + 2.6f * l.u, l.ty, 4.4f * l.u, ink, 1.8f);
        }
        /* Back: an arrow to the left. Start: three lines, a menu. */
        shape(&p, l.mbx, l.my, l.mbx, l.my, l.mr, 0, back ? white : black, back ? 1.3f : 0.55f);
        shape(&p, l.mbx, l.my, l.mbx, l.my, l.mr, l.mr - 0.4f * l.u, white, 0.7f);
        arrow(&p, l.mbx, l.my, -1, 0, l.mr * 1.1f, back ? black : white, 1.6f);
        shape(&p, l.msx, l.my, l.msx, l.my, l.mr, 0, start ? white : black, start ? 1.3f : 0.55f);
        shape(&p, l.msx, l.my, l.msx, l.my, l.mr, l.mr - 0.4f * l.u, white, 0.7f);
        for (i = -1; i <= 1; i++)
            shape(&p, l.msx - l.mr * 0.4f, l.my + (float)i * l.mr * 0.35f, l.msx + l.mr * 0.4f,
                  l.my + (float)i * l.mr * 0.35f, l.mr * 0.09f, 0, start ? black : white, 1.6f);
    }
    touch_unlock(&s_lock);
    return p.n;
}
