#include "app/MaskDefaults.h"

namespace app {

void apply_default_shell(FrameStencil& stencil) {
    // Anything the run already has is a better answer than ours: a drawn set
    // was drawn looking at these frames, and a fitted border measured this
    // lens. Only an untouched stencil gets the shell.
    if (!stencil.empty()) return;
    MaskShape shell;
    shell.kind = MaskShape::Kind::Ellipse;
    shell.remove = false;
    shell.cx = kShellCenter;
    shell.cy = kShellCenter;
    shell.rx = kShellRadius;
    shell.ry = kShellRadius;
    stencil.mask.shapes.push_back(shell);
}

}  // namespace app