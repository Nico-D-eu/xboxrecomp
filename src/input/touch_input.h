/**
 * xbox_input touch -- on-screen controls as a port-0 pad.
 *
 * A stick on the left, A/B/X/Y on the right in the pad's own layout, the two
 * triggers above them, and small Back and Start buttons at the top. Fingers
 * come from the SDL main loop (keyboard_sdl.c), the pad state goes out
 * through xbox_InputGetState() for port 0, and the shapes to draw go to the
 * renderer (nv2a_gl.c in one-window mode).
 *
 * A title may let the four face buttons stand in for the right stick (up Y,
 * down A, left X, right B, two neighbours for a diagonal), so a phone needs
 * no second stick: xbox_TouchSetFaceStick() gives the function that says when.
 * What a finger means is settled when it comes down and stays until it lifts:
 * a button held through a jump stays that button.
 *
 * No SDL or window header here, so tests/input_touch checks it on every host.
 *
 *   RECOMP_TOUCH          auto (default: shown when the screen is touched, or
 *                         from the start on a touch device without a pad;
 *                         hidden when a pad is used), on, off
 *   RECOMP_TOUCH_SIZE     percent of the normal size, 60 to 160
 *   RECOMP_TOUCH_OPACITY  percent, 10 to 100 (default 45)
 *   RECOMP_TOUCH_SCRIPT   test fingers: "ms:x,y,len[,x2,y2];..." in percent
 *                         of the screen, from the first poll
 *   RECOMP_TOUCH_TRACE    log what each finger landed on
 */
#ifndef XBOX_INPUT_TOUCH_H
#define XBOX_INPUT_TOUCH_H

#include <stdint.h>
#include "xinput_xbox.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { XBOX_TOUCH_DOWN, XBOX_TOUCH_MOVE, XBOX_TOUCH_UP };

/* One thing to draw, in pixels from the top left. A line has a rounded end
 * at each point; a disc is a line of no length. inner > 0 leaves a hole of
 * that radius (a ring). */
typedef struct {
    float x0, y0, x1, y1;
    float radius, inner;
    float r, g, b, a;
} XboxTouchShape;

#define XBOX_TOUCH_MAX_SHAPES 96

/* The window's size in pixels; every coordinate below is in the same. */
void xbox_TouchSetView(int w, int h);
/* 1: a touch screen and nothing else to play with, so show from the start;
 * 0: wait for a touch; -1: nothing draws them here, so they stay off. */
void xbox_TouchSetPresent(int present);
void xbox_TouchFinger(int64_t id, int what, float x, float y);
/* Lift every finger (the window lost focus). */
void xbox_TouchClear(void);
/* The title's say on what the face buttons are right now: nonzero = the
 * right stick. Called from the event thread and the render thread. */
void xbox_TouchSetFaceStick(int (*query)(void));
/* A real pad was used: hide until the next touch (auto only). */
void xbox_TouchPadUsed(void);
/* Nonzero when the controls stand in for a pad (shown or on). */
int  xbox_TouchActive(void);
/* Add what is held to a pad state. Returns xbox_TouchActive(). */
int  xbox_TouchMerge(XBOX_GAMEPAD *pad);
/* What to draw now; the count, 0 when hidden. */
int  xbox_TouchShapes(XboxTouchShape *out, int max);

#ifdef __cplusplus
}
#endif
#endif
