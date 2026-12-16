#ifndef MPI_LAYOUT_H
#define MPI_LAYOUT_H

#include <algorithm>
#include <array>
#include <cstdint>

struct Layout {
    static const std::size_t period = 65536;
    static const std::size_t extra = period/sizeof(double) + 48;
    int step;
    double direction;
    std::array<unsigned,8> offsets;

    double *start(double *base, const double *b, int index) const {
        std::uintptr_t delta = reinterpret_cast<std::uintptr_t>(b)
                             - reinterpret_cast<std::uintptr_t>(base);
        return base + (delta % period)/sizeof(double) + index*step;
    }

    void record(std::array<const double*,8> arrays) {
        direction = 0;
        for (std::size_t i = 0; i < arrays.size(); ++i)
            offsets[i] = reinterpret_cast<std::uintptr_t>(arrays[i]) % period;
    }
};

inline Layout &work_layout() {
    static Layout layout = {};
    return layout;
}

#endif
