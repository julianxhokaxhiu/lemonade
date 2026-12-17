#pragma once

#include "lemon/models/download_progress.h"

#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

namespace lemon::backends::keyhole {

inline bool parse_pull_progress(const std::string& line, DownloadProgress& progress) {
    if (line.rfind("checking ", 0) == 0 || line.rfind("making ", 0) == 0) {
        progress.bytes_total = 0;
        progress.percent = 0;
        return true;
    }

    const auto separator = line.rfind(": ");
    if (separator == std::string::npos || separator == 0) return false;

    std::istringstream input(line.substr(separator + 2));
    input.imbue(std::locale::classic());
    double downloaded = 0;
    double total = 0;
    std::string downloaded_unit, of, total_unit;
    if (!(input >> downloaded >> downloaded_unit >> of >> total >> total_unit) ||
        downloaded_unit != "GB" || of != "of" || (total_unit != "GB" && total_unit != "GB,") ||
        !std::isfinite(downloaded) || !std::isfinite(total) ||
        downloaded < 0 || total < 0 || downloaded > total ||
        total >= static_cast<double>(std::numeric_limits<size_t>::max()) / 1e9) {
        return false;
    }

    const std::string file = line.substr(0, separator);
    if (progress.file_index == 0 || progress.file != file) {
        progress.file = file;
        ++progress.file_index;
        progress.bytes_previously_downloaded = 0;
    }
    progress.bytes_downloaded = static_cast<size_t>(std::round(downloaded * 1e9));
    progress.bytes_total = static_cast<size_t>(std::round(total * 1e9));
    progress.percent = total > 0 ? static_cast<int>(downloaded * 100 / total) : 0;
    return true;
}

}  // namespace lemon::backends::keyhole
