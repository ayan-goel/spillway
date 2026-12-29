#include "profile.hpp"
#include <stdexcept>

using namespace spillway;

int main() {
    StepProfile profile;
    profile.record(Stage::attention, 15);
    profile.record(Stage::reads, 7);
    profile.record(Stage::attention, 8);
    if (profile.time(Stage::attention) != 23 || profile.time(Stage::reads) != 7) return 1;
    if (profile.total() != 30) return 1;
    profile.clear();
    if (profile.total()) return 1;
    StageClock disabled(nullptr);
    disabled.mark(Stage::output);
    if (profile.total()) return 1;
}
