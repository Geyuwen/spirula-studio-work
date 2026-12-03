struct GroundFreezeParams {
    float* grid;
    uint nx, ny;
    float half_band, x0, y0, dx, dy;
};

// The edge tables give the exact fp32 coordinate at each cell boundary.
[ForceInline]
uint ground_cell(float x, float origin, float step, uint n, float* edges) {
    if (!(x >= edges[0] && x < edges[n])) return n;
    uint i = min(uint(clamp((x - origin) / step, 0.f, float(n))), n - 1);
    while (i > 0 && x < edges[i]) --i;
    while (i + 1 < n && x >= edges[i+1]) ++i;
    return i;
}

[ForceInline]
bool ground_freeze_contains(float3 mean, GroundFreezeParams g) {
    if (g.nx == 0) return false;
    uint i = ground_cell(mean.x, g.x0, g.dx, g.nx, g.grid);
    uint j = ground_cell(mean.y, g.y0, g.dy, g.ny, g.grid + g.nx + 1);
    if (i >= g.nx || j >= g.ny) return false;
    float h = g.grid[g.nx + g.ny + 2 + i * g.ny + j];
    return (asuint(h) & 0x7f800000u) != 0x7f800000u && abs(mean.z - h) <= g.half_band;
}
