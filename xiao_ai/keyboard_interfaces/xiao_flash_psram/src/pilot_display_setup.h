#pragma once
#include "User_Setups/Setup66_Seeed_XIAO_Round.h"
// Every screen entry uses the original font 1. Exclude the unused larger faces to
// retain the app/model flash boundary for the extra on-device instrumentation.
#undef LOAD_FONT2
#undef LOAD_FONT4
#undef LOAD_FONT6
#undef LOAD_FONT7
#undef LOAD_FONT8
#undef LOAD_GFXFF
#undef SMOOTH_FONT
