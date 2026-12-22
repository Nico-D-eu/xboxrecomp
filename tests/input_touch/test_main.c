/* input_touch test: see CMakeLists.txt. The view is 1600x900, where a
 * hundredth of the height is 9 pixels: the face buttons sit around
 * (1384, 675), 108 from the middle, the stick rests at (216, 675). */
#include "touch_input.h"

#include <stdio.h>
#include <string.h>

static int g_fail, g_checks, s_air;

#define CHECK(cond, ...) do { \
    g_checks++; \
    if (!(cond)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); } } while (0)

enum { FX = 1384, FY = 675, SX = 216, SY = 675, D = 108 };

static int air(void) { return s_air; }

static XBOX_GAMEPAD pad(void)
{
    XBOX_GAMEPAD g;
    memset(&g, 0, sizeof g);
    xbox_TouchMerge(&g);
    return g;
}

static void down(int id, float x, float y) { xbox_TouchFinger(id, XBOX_TOUCH_DOWN, x, y); }
static void move(int id, float x, float y) { xbox_TouchFinger(id, XBOX_TOUCH_MOVE, x, y); }
static void up(int id) { xbox_TouchFinger(id, XBOX_TOUCH_UP, 0, 0); }

static int only(const XBOX_GAMEPAD *g, int index)
{
    int i;
    for (i = 0; i < 8; i++)
        if ((g->bAnalogButtons[i] != 0) != (i == index))
            return 0;
    return 1;
}

int main(void)
{
    static const struct { int dx, dy, button, rx, ry; } dir[4] = {
        { 0, -1, XBOX_BUTTON_Y, 0, 1 }, { 1, 0, XBOX_BUTTON_B, 1, 0 },
        { 0, 1, XBOX_BUTTON_A, 0, -1 }, { -1, 0, XBOX_BUTTON_X, -1, 0 },
    };
    XboxTouchShape shapes[XBOX_TOUCH_MAX_SHAPES];
    XBOX_GAMEPAD g;
    int i, n;

    xbox_TouchSetView(1600, 900);
    xbox_TouchSetFaceStick(air);

    /* Hidden until touched, and that touch presses nothing. */
    CHECK(!xbox_TouchActive(), "active before any touch");
    CHECK(xbox_TouchShapes(shapes, XBOX_TOUCH_MAX_SHAPES) == 0, "drawn before any touch");
    down(1, FX, FY + D);
    g = pad();
    CHECK(only(&g, -1), "the first touch pressed a button");
    up(1);
    CHECK(xbox_TouchActive(), "not active after a touch");
    n = xbox_TouchShapes(shapes, XBOX_TOUCH_MAX_SHAPES);
    CHECK(n > 20 && n < XBOX_TOUCH_MAX_SHAPES, "%d shapes", n);
    for (i = 0; i < n; i++)
        CHECK(shapes[i].x0 - shapes[i].radius >= 0 && shapes[i].x1 + shapes[i].radius <= 1600
              && shapes[i].y0 - shapes[i].radius >= 0 && shapes[i].y1 + shapes[i].radius <= 900,
              "shape %d is off the screen", i);

    /* On the ground: the buttons, no right stick. In the air: the stick. */
    for (i = 0; i < 4; i++) {
        float x = (float)(FX + dir[i].dx * D), y = (float)(FY + dir[i].dy * D);
        s_air = 0;
        down(1, x, y);
        g = pad();
        CHECK(only(&g, dir[i].button) && !g.sThumbRX && !g.sThumbRY, "ground, button %d", i);
        up(1);
        s_air = 1;
        down(1, x, y);
        g = pad();
        CHECK(only(&g, -1) && g.sThumbRX == dir[i].rx * 32767 && g.sThumbRY == dir[i].ry * 32767,
              "air, direction %d: %d %d", i, g.sThumbRX, g.sThumbRY);
        up(1);
        g = pad();
        CHECK(only(&g, -1) && !g.sThumbRX && !g.sThumbRY, "still held after lifting");
    }
    /* A diagonal: one finger between two buttons, or one on each. */
    down(1, FX + 60, FY - 60);
    g = pad();
    CHECK(g.sThumbRX > 23000 && g.sThumbRY > 23000 && g.sThumbRX < 23400, "one-finger diagonal");
    up(1);
    down(1, FX - D, FY);
    down(2, FX, FY + D);
    g = pad();
    CHECK(g.sThumbRX < -23000 && g.sThumbRY < -23000, "two-finger diagonal");
    up(1);
    up(2);

    /* Decided when the finger comes down: a rail button held through the
     * take-off stays B, a grab held through the landing stays the stick. */
    s_air = 0;
    down(1, FX + D, FY);
    s_air = 1;
    g = pad();
    CHECK(only(&g, XBOX_BUTTON_B) && !g.sThumbRX, "B held into the air");
    down(2, FX, FY - D);
    g = pad();
    CHECK(only(&g, XBOX_BUTTON_B) && g.sThumbRY == 32767, "B held and a grab");
    s_air = 0;
    up(1);
    g = pad();
    CHECK(only(&g, -1) && g.sThumbRY == 32767, "a grab held into the landing");
    up(2);

    /* A thumb sliding from A to B. */
    down(1, FX, FY + D);
    move(1, FX + D, FY);
    g = pad();
    CHECK(only(&g, XBOX_BUTTON_B), "slide from A to B");
    up(1);

    /* The stick: full throw is 126 pixels; the centre is the drawn one when
     * the thumb lands on it, else where it lands. */
    down(1, SX, SY);
    g = pad();
    CHECK(!g.sThumbLX && !g.sThumbLY, "stick at rest");
    move(1, SX + 126, SY);
    g = pad();
    CHECK(g.sThumbLX == 32767 && !g.sThumbLY, "stick right %d %d", g.sThumbLX, g.sThumbLY);
    move(1, SX, SY - 70);
    g = pad();
    CHECK(!g.sThumbLX && g.sThumbLY > 14000 && g.sThumbLY < 20000, "stick half up %d", g.sThumbLY);
    down(2, FX, FY + D);
    g = pad();
    CHECK(only(&g, XBOX_BUTTON_A) && g.sThumbLY > 14000, "stick and A together");
    up(1);
    up(2);
    down(1, SX + 200, SY - 100);
    g = pad();
    CHECK(!g.sThumbLX && !g.sThumbLY, "a thumb off the stick is its centre");
    move(1, SX + 200, SY + 100);
    g = pad();
    CHECK(g.sThumbLY < -32700 && !g.sThumbLX, "... and down is down");
    up(1);

    /* Triggers, Back, Start. */
    down(1, SX, 900 - 55 * 9);
    down(2, FX, 900 - 55 * 9);
    g = pad();
    CHECK(g.bAnalogButtons[XBOX_BUTTON_LTRIGGER] == 255 && g.bAnalogButtons[XBOX_BUTTON_RTRIGGER] == 255,
          "both triggers");
    up(1);
    up(2);
    down(1, 800 + 63, 54);
    g = pad();
    CHECK(g.wButtons == XBOX_GAMEPAD_START, "start");
    up(1);
    down(1, 800 - 63, 54);
    g = pad();
    CHECK(g.wButtons == XBOX_GAMEPAD_BACK, "back");
    up(1);
    down(1, 800, 450);
    g = pad();
    CHECK(only(&g, -1) && !g.wButtons && !g.sThumbLX, "the middle of the screen does nothing");
    up(1);

    /* A pad hides them, a touch brings them back; losing the window lifts. */
    down(1, FX, FY + D);
    xbox_TouchPadUsed();
    CHECK(!xbox_TouchActive(), "active after a pad was used");
    g = pad();
    CHECK(only(&g, -1), "held after a pad was used");
    down(2, 800, 450);
    up(2);
    CHECK(xbox_TouchActive(), "not back after a touch");
    down(3, FX, FY + D);
    xbox_TouchClear();
    g = pad();
    CHECK(only(&g, -1), "held after the window lost focus");

    /* A tablet held upright: the two sides stay apart and on the screen. */
    xbox_TouchSetView(900, 1600);
    n = xbox_TouchShapes(shapes, XBOX_TOUCH_MAX_SHAPES);
    for (i = 0; i < n; i++)
        CHECK(shapes[i].x0 - shapes[i].radius >= 0 && shapes[i].x1 + shapes[i].radius <= 900,
              "upright: shape %d is off the screen", i);

    /* Nothing to draw them: off for good. */
    xbox_TouchSetPresent(-1);
    down(1, 100, 100);
    CHECK(!xbox_TouchActive(), "active with nothing to draw them");

    printf("input_touch: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
}
