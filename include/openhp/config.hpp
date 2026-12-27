#pragma once

#if defined(_MSC_VER)
#define OPENHP_RESTRICT __restrict
#else
#define OPENHP_RESTRICT __restrict__
#endif