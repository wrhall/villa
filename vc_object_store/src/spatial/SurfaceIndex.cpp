#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>
#include "vc_object_store/geometry/Geometry.hpp"
#include <limits>
#include <map>
namespace vc::object_links {
void SurfaceIndex::rebuild(const std::vector<SurfacePtr>& surfaces)
{
    surfaces_ = surfaces;
    tiles_.clear();
    std::vector<objects::detail::BoundsIndex::Box> boxes;
    for (size_t i = 0; i < surfaces.size(); ++i) {
        const auto& points = surfaces[i]->rawPoints();
        for (int row = 0; row + 1 < points.rows; row += 8) {
            for (int col = 0; col + 1 < points.cols; col += 8) {
                objects::detail::BoundsIndex::Box box{INFINITY, INFINITY, INFINITY,
                                                     -INFINITY, -INFINITY, -INFINITY};
                for (int r = row; r < std::min(row + 9, points.rows); ++r) {
                    for (int c = col; c < std::min(col + 9, points.cols); ++c) {
                        const auto point = points(r, c);
                        if (!surfaces[i]->valid(r,c)) continue;
                        for (int axis = 0; axis < 3; ++axis) {
                            box[axis] = std::min(box[axis], double(point[axis]));
                            box[axis + 3] = std::max(box[axis + 3], double(point[axis]));
                        }
                    }
                }
                if (!std::isfinite(box[0])) continue;
                boxes.push_back(box);
                tiles_.push_back({i, row, col});
            }
        }
    }
    bounds_.build(std::move(boxes));
}

std::vector<SurfaceIndex::LookupResult> SurfaceIndex::locateAll(const PointQuery& query) const
{
    if (!(query.tolerance >= 0) || !std::isfinite(query.tolerance)) return {};
    objects::detail::BoundsIndex::Box box;
    cv::Vec3f low, high;
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(query.worldPoint[axis])) return {};
        // Round outwards to allow float triangle arithmetic at large world coordinates.
        const float slack = 8 * std::numeric_limits<float>::epsilon() *
                            (std::abs(query.worldPoint[axis]) + query.tolerance + 1.f);
        box[axis] = double(query.worldPoint[axis]) - query.tolerance - slack;
        box[axis + 3] = double(query.worldPoint[axis]) + query.tolerance + slack;
        low[axis] = query.worldPoint[axis] - query.tolerance - slack;
        high[axis] = query.worldPoint[axis] + query.tolerance + slack;
    }
    std::vector<size_t> candidates;
    bounds_.query(box, [&](size_t i) { candidates.push_back(i); });
    std::sort(candidates.begin(), candidates.end());
    struct Best {
        LookupResult hit;
        float distanceSquared = INFINITY;
    };
    std::map<size_t, Best> best;
    for (size_t index : candidates) {
        const auto& tile = tiles_[index];
        const auto& surface = surfaces_[tile.surface];
        if (query.surfaces.only && query.surfaces.only!=surface.get()) continue;
        if (query.surfaces.excludeRaw && query.surfaces.excludeRaw->contains(surface.get())) continue;
        if (query.surfaces.includeRaw && !query.surfaces.includeRaw->contains(surface.get())) continue;
        const auto& points = surface->rawPoints();
        for (int r = tile.row; r < std::min(tile.row + 8, points.rows - 1); ++r) {
            for (int c = tile.col; c < std::min(tile.col + 8, points.cols - 1); ++c) {
                const auto a = points(r, c), b = points(r, c + 1);
                const auto d = points(r + 1, c), e = points(r + 1, c + 1);
                bool outside = false;
                for (int axis = 0; axis < 3; ++axis) {
                    outside |= (a[axis] < low[axis] && b[axis] < low[axis] &&
                                d[axis] < low[axis] && e[axis] < low[axis]) ||
                               (a[axis] > high[axis] && b[axis] > high[axis] &&
                                d[axis] > high[axis] && e[axis] > high[axis]);
                }
                if (outside || !surface->valid(r,c) || !surface->valid(r,c+1) || !surface->valid(r+1,c) || !surface->valid(r+1,c+1)) continue;
                for (int t = 0; t < 2; ++t) {
                    const auto hit = t ? objects::detail::closestPointOnTriangle(query.worldPoint, b, e, d)
                                       : objects::detail::closestPointOnTriangle(query.worldPoint, a, b, d);
                    if (!std::isfinite(hit.distSq) || hit.distSq > query.tolerance * query.tolerance) continue;
                    auto& current = best[tile.surface];
                    if (hit.distSq >= current.distanceSquared) continue;
                    const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                    const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                    current = {LookupResult{surface, {c + u, r + v}, std::sqrt(hit.distSq), {c, r}}, hit.distSq};
                }
            }
        }
    }
    std::vector<LookupResult> result;
    for (const auto& [id, hit] : best) result.push_back(hit.hit);
    return result;
}

std::optional<SurfaceIndex::LookupResult> SurfaceIndex::locate(const PointQuery& query) const
{
    if (!(query.tolerance >= 0) || !std::isfinite(query.tolerance)) return {};
    std::array<double, 3> point;
    float maxSlack = 0.f;
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(query.worldPoint[axis])) return {};
        point[axis] = double(query.worldPoint[axis]);
        const float slack = 8 * std::numeric_limits<float>::epsilon() *
                            (std::abs(query.worldPoint[axis]) + query.tolerance + 1.f);
        if (slack > maxSlack) maxSlack = slack;
    }

    const float tolSq = query.tolerance * query.tolerance;
    const double initRadius = double(query.tolerance) + double(maxSlack);
    double searchSq = initRadius * initRadius;

    std::optional<LookupResult> bestHit;
    float bestDist = INFINITY;
    float bestDistSq = INFINITY;
    float bestDistUpperSq = INFINITY;
    size_t bestSurface = 0;
    size_t bestTileIndex = 0;

    cv::Vec3f low, high;
    auto updateBounds = [&](float radius) {
        const float bound = std::nextafter(radius, INFINITY) + maxSlack;
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = query.worldPoint[axis] - bound;
            high[axis] = query.worldPoint[axis] + bound;
        }
    };
    updateBounds(query.tolerance);

    bounds_.nearest(point, searchSq, [&](size_t index) {
        const auto& tile = tiles_[index];
        const auto& surface = surfaces_[tile.surface];
        if (query.surfaces.only && query.surfaces.only != surface.get()) return;
        if (query.surfaces.excludeRaw && query.surfaces.excludeRaw->contains(surface.get())) return;
        if (query.surfaces.includeRaw && !query.surfaces.includeRaw->contains(surface.get())) return;
        const auto& points = surface->rawPoints();
        for (int r = tile.row; r < std::min(tile.row + 8, points.rows - 1); ++r) {
            for (int c = tile.col; c < std::min(tile.col + 8, points.cols - 1); ++c) {
                const auto a = points(r, c), b = points(r, c + 1);
                const auto d = points(r + 1, c), e = points(r + 1, c + 1);
                bool outside = false;
                for (int axis = 0; axis < 3; ++axis) {
                    outside |= (a[axis] < low[axis] && b[axis] < low[axis] &&
                                d[axis] < low[axis] && e[axis] < low[axis]) ||
                               (a[axis] > high[axis] && b[axis] > high[axis] &&
                                d[axis] > high[axis] && e[axis] > high[axis]);
                }
                if (outside || !surface->valid(r, c) || !surface->valid(r, c + 1) ||
                    !surface->valid(r + 1, c) || !surface->valid(r + 1, c + 1)) {
                    continue;
                }
                for (int t = 0; t < 2; ++t) {
                    const auto hit = t ? objects::detail::closestPointOnTriangle(query.worldPoint, b, e, d)
                                       : objects::detail::closestPointOnTriangle(query.worldPoint, a, b, d);
                    if (!std::isfinite(hit.distSq) || hit.distSq > tolSq) continue;
                    float dist = 0.f;
                    if (bestHit.has_value()) {
                        if (tile.surface == bestSurface) {
                            // Within one surface, locateAll() minimizes distSq and breaks ties by
                            // sorted tile index, then (r, c, t). Because each tile is visited once
                            // in ascending (r, c, t), index >= bestTileIndex is always strictly later.
                            if (hit.distSq > bestDistSq) continue;
                            if (hit.distSq == bestDistSq && index >= bestTileIndex) continue;
                            dist = std::sqrt(hit.distSq);
                        } else if (tile.surface > bestSurface) {
                            // Across surfaces, min_element compares float sqrt(distSq) and keeps the
                            // smaller surface id on ties, so a higher surface must strictly reduce dist.
                            if (hit.distSq >= bestDistSq) continue;
                            dist = std::sqrt(hit.distSq);
                            if (dist >= bestDist) continue;
                        } else {
                            // Smaller surface id wins if float sqrt(distSq) <= bestDist (even when
                            // slightly larger distSq rounds to the same float distance).
                            if (hit.distSq > bestDistUpperSq) continue;
                            dist = std::sqrt(hit.distSq);
                            if (dist > bestDist) continue;
                        }
                    } else {
                        dist = std::sqrt(hit.distSq);
                    }
                    const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                    const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                    bestDist = dist;
                    bestDistSq = hit.distSq;
                    const float nextD = std::nextafter(dist, INFINITY);
                    bestDistUpperSq = std::nextafter(nextD * nextD, INFINITY);
                    bestSurface = tile.surface;
                    bestTileIndex = index;
                    bestHit = LookupResult{surface, {c + u, r + v}, dist, {c, r}};
                    const double tighter = double(nextD) + double(maxSlack);
                    const double tighterSq = tighter * tighter;
                    if (tighterSq < searchSq) searchSq = tighterSq;
                    updateBounds(dist);
                }
            }
        }
    });
    return bestHit;
}
} // namespace vc::object_links
