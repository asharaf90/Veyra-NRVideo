// SPDX-License-Identifier: GPL-3.0-only
#pragma once

namespace veyra::ngx {
// Camera constants for DLSS FG. The product passes a stationary synthetic camera
// (all motion in the vectors, cameraMotionIncluded = 1); J0 (2026-10-12) found DLSS FG then
// ignores the vectors entirely. This struct lets a caller pass a real, moving camera instead:
// games give DLSS FG consistent camera matrices, depth and vectors. Row-major, row-vector
// convention (clip = view * viewToClip), like the product's projection.
struct DlssFgCamera {
    float viewToClip[4][4]{};
    float clipToView[4][4]{};
    float clipToPrevClip[4][4]{};
    float prevClipToClip[4][4]{};
    float position[3]{};
    float up[3]{0, 1, 0};
    float right[3]{1, 0, 0};
    float forward[3]{0, 0, 1};
    float nearPlane = 0.1f;
    float farPlane = 1000.0f;
    float fovY = 1.5707963f;
    bool motionIncluded = true;   // vectors include camera motion (else: object motion only)
    // DLSS FG depth processing (nvsdk_ngx_defs_dlssg.h): it works on lin = 1 / (1 - depth),
    // splits near from far at NearFarPartition (default 600) so far motion does not scatter into
    // near objects, and treats surfaces closer than MinRelativeLinearDepthObjectSeparation
    // (default 40) as one. The product's zero-filled params sent 0 for the separation.
    float minObjectSeparation = 40.0f;
    float linearDepthScale = 1.0f;
    float nearFarPartition = 600.0f;
};
}
