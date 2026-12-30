#pragma once

#include "lemon/models/download_progress.h"

#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

namespace lemon::backends::hipfire {

inline bool parse_pull_progress(const std::string& line, DownloadProgress& progress) {
    const auto fetching = line.find("Fetching ");
    const auto sidecar = line.find(" sidecar: ", fetching);
    const auto head = line.find("Fetching head ");
    const auto head_separator = line.find(": ", head);
    if (fetching != std::string::npos &&
        (sidecar != std::string::npos || (head != std::string::npos && head_separator != std::string::npos))) {
        std::string file = line.substr(sidecar != std::string::npos ? sidecar + 10 : head_separator + 2);
        const auto size = file.find(" (");
        if (size != std::string::npos) file.erase(size);
        if (file.empty()) return false;
        progress.file = file;
        ++progress.file_index;
        progress.bytes_downloaded = 0;
        progress.bytes_total = 0;
        progress.percent = 0;
        return true;
    }

    std::istringstream input(line);
    input.imbue(std::locale::classic());

    double percent = 0;
    double downloaded_gb = 0;
    double total_gb = 0;
    char percent_sign = 0;
    char slash = 0;
    std::string unit;
    if (!(input >> percent >> percent_sign >> downloaded_gb >> slash >> total_gb >> unit)) {
        std::istringstream unknown_total(line);
        unknown_total.imbue(std::locale::classic());
        std::string speed_unit;
        double speed = 0;
        if (!(unknown_total >> downloaded_gb >> unit >> speed >> speed_unit) ||
            unit != "GB" || speed_unit != "MB/s" ||
            !std::isfinite(downloaded_gb) || downloaded_gb < 0 ||
            downloaded_gb >= static_cast<double>(std::numeric_limits<size_t>::max()) / 1e9) {
            return false;
        }
        progress.bytes_downloaded = static_cast<size_t>(std::round(downloaded_gb * 1e9));
        progress.bytes_total = 0;
        progress.percent = 0;
        return true;
    }
    if (
        percent_sign != '%' || slash != '/' || unit != "GB" ||
        !std::isfinite(percent) || !std::isfinite(downloaded_gb) || !std::isfinite(total_gb) ||
        percent < 0 || percent > 100 || downloaded_gb < 0 || total_gb < 0 ||
        downloaded_gb > total_gb ||
        total_gb >= static_cast<double>(std::numeric_limits<size_t>::max()) / 1e9) {
        return false;
    }

    progress.percent = static_cast<int>(percent);
    progress.bytes_downloaded = static_cast<size_t>(std::round(downloaded_gb * 1e9));
    progress.bytes_total = static_cast<size_t>(std::round(total_gb * 1e9));
    return true;
}

}  // namespace lemon::backends::hipfire
