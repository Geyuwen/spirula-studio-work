// The quality tier a dataset lands in decides both the splat budget and the run
// length, so the mapping from frame count to tier is worth pinning: a silent
// shift here retimes every cloud job. docs/notes/quality-from-frames.md.

#include "config/BudgetTier.h"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

static int failures = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

static ParsedDataset make_dataset(int64_t frames,
                                           const std::vector<int32_t>& camera_ids) {
    auto ds = ParsedDataset{};
    for (int64_t i = 0; i < frames; i++) ds.image_filenames.push_back("left/" + std::to_string(i) + ".jpg");
    ds.camera_ids = camera_ids;
    return ds;
}

static void tier_boundaries() {
    // The boundaries themselves, because a dataset sitting on one is the case a
    // queue hits eventually and an off-by-one there retimes the whole run.
    check(std::string(spirula::budget_tier_for_frames(1)) == "low", "1 frame is low");
    check(std::string(spirula::budget_tier_for_frames(499)) == "low", "499 is low");
    check(std::string(spirula::budget_tier_for_frames(500)) == "medium", "500 is medium");
    check(std::string(spirula::budget_tier_for_frames(999)) == "medium", "999 is medium");
    check(std::string(spirula::budget_tier_for_frames(1000)) == "high", "1000 is high");
    check(std::string(spirula::budget_tier_for_frames(2500)) == "high", "2500 is high");
    check(std::string(spirula::budget_tier_for_frames(2501)) == "ultra", "2501 is ultra");
}

static void frames_per_camera_counts_the_busiest() {
    // A rig of two sensors: two camera records over 2N frames. Counting frames
    // rather than images is the whole point -- 2N images of a 2-camera rig is
    // an N-frame capture.
    auto ds = make_dataset(10, std::vector<int32_t>(10, 0));
    ds.camera_ids.resize(20, 1);
    for (int i = 10; i < 20; i++) ds.image_filenames.push_back("right/" + std::to_string(i) + ".jpg");
    check(spirula::frames_per_camera(ds, {}) == 10, "two cameras of ten frames each is ten");

    // One camera busier than the other: the busiest decides, since it is the
    // one whose budget would otherwise be too small.
    auto uneven = make_dataset(10, std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 1, 1, 1});
    check(spirula::frames_per_camera(uneven, {}) == 7, "the busiest camera decides");
}

static void frames_per_camera_falls_back_to_image_count() {
    // nerfstudio and Metashape record no camera: every image may be its own.
    auto ds = make_dataset(300, std::vector<int32_t>(300, -1));
    check(spirula::frames_per_camera(ds, {}) == 300, "unknown cameras count as one");

    auto none = make_dataset(42, {});
    check(spirula::frames_per_camera(none, {}) == 42, "no camera records counts images");
    check(spirula::frames_per_camera(ParsedDataset{}, {}) == 0, "empty dataset is zero");
}

static void manifest_wins_over_parsed_records() {
    // The manifest counts what was captured; the reconstruction may have kept
    // only half of it, and sizing by the kept half would under-budget the run.
    auto ds = make_dataset(4, std::vector<int32_t>(4, 0));
    const std::map<std::string, int64_t> manifest{{"left", 1355}, {"right", 1355}};
    check(spirula::frames_per_camera(ds, manifest) == 1355, "manifest count wins");
}

static void budget_tier_sets_both_numbers() {
    TrainConfig cfg;
    auto ds = make_dataset(1355, std::vector<int32_t>(1355, 0));
    check(spirula::train_apply_budget_tier(cfg, ds, {}), "1355 frames picks a tier");
    check(cfg.quality == "high", "1355 frames is high");
    check(cfg.cap_max == 3000000 && cfg.num_iterations == 50000, "high is 3M over 50000");

    // A hand-set level is the user's call, not ours.
    TrainConfig named;
    named.quality = "medium";
    std::set<std::string> flags{"quality"};
    check(!spirula::train_apply_budget_tier(named, ds, flags), "--quality wins over the derivation");
    check(named.quality == "medium", "the named tier stands");

    // So is a field the user set by hand inside the tier it expands to.
    TrainConfig partial;
    std::set<std::string> cap_only{"cap_max"};
    check(spirula::train_apply_budget_tier(partial, ds, cap_only), "tier still chosen");
    check(partial.cap_max == 1000000, "a hand-set cap_max is left alone");
    check(partial.num_iterations == 50000, "the rest of the tier still applies");

    // A resumed run keeps the budget its checkpoint was trained under: the
    // checkpoint's config.json is the base, and re-deriving would change what
    // the stored engine state was built for.
    TrainConfig resumed;
    resumed.resume = "/some/checkpoint";
    check(!spirula::train_apply_budget_tier(resumed, ds, {}), "a resumed run keeps its tier");

    // A tier named on the command line, rather than derived.
    TrainConfig forced;
    forced.camera_budget = "ultra";
    check(spirula::train_apply_budget_tier(forced, ds, {}), "--camera-budget ultra is applied");
    check(forced.cap_max == 10000000 && forced.num_iterations == 80000, "ultra is 10M over 80000");
}

int main() {
    tier_boundaries();
    frames_per_camera_counts_the_busiest();
    frames_per_camera_falls_back_to_image_count();
    manifest_wins_over_parsed_records();
    budget_tier_sets_both_numbers();
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("budget_tier_test: all checks passed\n");
    return 0;
}
