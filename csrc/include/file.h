#pragma once

#include <filesystem>
#include <string>

class FileHandler {
public:
    static std::string readFile(const std::filesystem::path& path);
};