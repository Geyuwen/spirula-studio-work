#pragma once
// What every run masks unless it says otherwise: the rig's shell, its operator
// and the sky. Measured on the testcenterF2 capture (2912 square fisheyes): a
// fitted border keeps 86.2% and leaves the chromatic fringe in, 0.45 keeps
// 63.6% and takes the barrel's grey ramp with it -- that ramp is what the
// detector reads as clothing, so the shell is also the false-positive cut;
// "sky" is a phrase Grounding DINO answers with a white ceiling indoors, so
// the sky comes from MoGe's validity head (app/SkyMask.h) with IoU 0.958
// against the DA3 head this replaces; the operator's clothes are cut by the
// frame edge, which no detector boxes, so the garment terms are spelled out.
// See docs/notes/mask-defaults.md for the sweep that produced these numbers.

#include "app/FrameMask.h"

namespace app {

// Fractions of the frame, as app/FrameMask.h spells a shape.
inline constexpr float kShellRadius = 0.45f;
inline constexpr float kShellCenter = 0.5f;

// The shell as one stencil spec: an ellipse that keeps what is inside it.
inline constexpr const char* kShellShape = "ellipse 0.5,0.5,0.45,0.45";

// People, what they wear, and what they hold up. Five terms are absent because
// each rings the whole frame off the barrel's grey ramp, which the shell
// already covers (docs/notes/mask-defaults.md).
inline constexpr const char* kMaskPrompt =
    "person; people; pedestrian; worker; "
    "shirt; sleeve; pants; trousers; shoes; "
    "phone held up; selfie stick; tripod; "
    "backpack; shadow of person";

// Pictures of people are not people, and painting them out costs the wall.
inline constexpr const char* kMaskNegativePrompt =
    "painting; poster; statue; mannequin; screen; reflection";

// The sky is a feature mask: it leaves SfM's feature set and stays in
// training, which is what keeps it from becoming a hole in the background.
inline constexpr bool kMaskSky = true;

// The shell, for a stencil that drew and fitted none of its own.
void apply_default_shell(FrameStencil& stencil);

}  // namespace app